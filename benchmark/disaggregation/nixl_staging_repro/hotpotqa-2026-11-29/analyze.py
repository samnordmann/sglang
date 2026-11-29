"""Offline client comparison for one fixed P1/D2 host pair at a time."""

import argparse
from collections import Counter
import hashlib
import json
from math import ceil, floor
from pathlib import Path
import random
from statistics import median
import struct


ARMS = ("0-direct", "0-baseline", "0-patched", "1-baseline", "1-patched", "1-direct")
TIMED_PAIRS = (("0-baseline", "0-patched"), ("1-baseline", "1-patched"))
RATES = (4, 12)
BLOCK_SIZE = 8
DRAWS = 10_000
BOOTSTRAP_SEED = 53443
FIELDS = {"first_content_ms": "first_content_ns", "response_ms": "end_ns",
          "first_id_ms": "first_token_ns", "second_id_ms": "second_token_ns"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def quantile(values, p):
    if not values:
        return None
    s = sorted(values)
    index = p * (len(s) - 1)
    lo, hi = floor(index), ceil(index)
    return s[lo] + (index - lo) * (s[hi] - s[lo])


def distribution(values):
    return {"n": len(values), "p50": quantile(values, .5), "p95": quantile(values, .95)}


def signature(row):
    return (row["tokens"], row["finish_reason"])


def check_arrivals(rows, rate, seed):
    ordered = sorted(rows.values(), key=lambda row: row["sequence"])
    departure = ordered[0]["scheduled_ns"]
    rng = random.Random(seed)
    elapsed = 0.
    for i, row in enumerate(ordered):
        if i:
            elapsed += rng.expovariate(rate)
        check(row["scheduled_ns"] - departure == round(elapsed * 1e9),
              f"schedule disagrees with seed {seed} at {rate} req/s, sequence {i}")
    return elapsed


def read_arm(root, name, prompts):
    by_rate = {r: {} for r in RATES}
    with (root / name / "requests.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["phase"] != "measured":
                continue
            rate, ident = row["rate"], row["id"]
            expected = prompts[ident]
            data = by_rate[rate]
            check(ident not in data and row["input_sha256"] == expected["digest"] and
                  row["prompt_tokens"] == expected["input_length"] and
                  row["max_new_tokens"] == expected["cap"] and
                  row["sequence"] == expected["sequence"], f"{name}/{ident}: plan mismatch")
            check(0 <= row["issue_lag_ns"] == row["start_ns"] - row["scheduled_ns"],
                  f"{name}/{ident}: issue time")
            if row["ok"]:
                tokens, events = row["tokens"], row["events"]
                times = [e[0] for e in events]
                check(events and times == sorted(times) and
                      all(n > 0 for _, n in events) and
                      len(tokens) == row["completion_tokens"] == sum(n for _, n in events) and
                      0 < len(tokens) <= expected["cap"] and
                      row["finish_reason"] in {"length", "stop"} and
                      row["first_token_ns"] == times[0] and row["last_token_ns"] == times[-1] and
                      row["start_ns"] <= times[0] <= times[-1] <= row["done_ns"] <= row["end_ns"],
                      f"{name}/{ident}: invalid SSE")
                second = None
                if len(tokens) >= 2:
                    second = times[0] if events[0][1] > 1 else times[1]
                check(row["second_token_ns"] == second, f"{name}/{ident}: second token")
                content = row["first_content_ns"]
                check(content is None or row["decode_headers_ns"] <= content <= row["done_ns"],
                      f"{name}/{ident}: first text")
                check(row["start_ns"] <= row["decode_post_ns"] <= row["decode_headers_ns"] <= times[0]
                      and row["start_ns"] <= row["prefill_post_ns"] <= row["prefill_end_ns"]
                      and tokens[:len(row["prefill_tokens"])] == row["prefill_tokens"]
                      and (row["finish_reason"] != "length" or len(tokens) == expected["cap"]),
                      f"{name}/{ident}: HTTP receipt")
            data[ident] = row
    for rate, rows in by_rate.items():
        check(set(rows) == set(prompts), f"{name}/{rate}: incomplete cohort")
    return by_rate


def duration(row, endpoint, start="start_ns"):
    t = row.get(endpoint)
    return (t - row[start]) / 1e6 if row["ok"] and t is not None else None


def paired_block_interval(deltas, total, draws=DRAWS):
    """Keep arrival blocks intact even after selecting lengths or exact outputs."""
    blocks = [[] for _ in range(ceil(total / BLOCK_SIZE))]
    for seq, delta in deltas:
        check(0 <= seq < total, "out-of-range sequence number")
        blocks[seq // BLOCK_SIZE].append(delta)
    result = {"arrival_block_size": BLOCK_SIZE, "draws": draws, "seed": BOOTSTRAP_SEED,
              "ids_per_arrival_block": [len(b) for b in blocks],
              "block_medians_ms": [median(b) if b else None for b in blocks],
              "draws_with_observations": 0, "percentile_95_ms": None}
    if sum(bool(b) for b in blocks) < 2:
        return result
    rng = random.Random(BOOTSTRAP_SEED)
    values = []
    for _ in range(draws):
        picked = []
        for _ in blocks:
            picked.extend(blocks[rng.randrange(len(blocks))])
        if picked:
            values.append(median(picked))
    result.update(draws_with_observations=len(values),
                  percentile_95_ms=[quantile(values, .025), quantile(values, .975)])
    return result


def compare(base, patch, ids, block_intervals=False):
    valid = [i for i in ids if base[i]["ok"] and patch[i]["ok"]]
    result = {"offered": len(ids), "both_ok": len(valid),
              "both_exact": sum(signature(base[i]) == signature(patch[i]) for i in valid),
              "baseline_generated_tokens": sum(len(base[i]["tokens"]) for i in valid),
              "patch_generated_tokens": sum(len(patch[i]["tokens"]) for i in valid),
              "paired_output_tokens_delta": distribution([len(patch[i]["tokens"]) - len(base[i]["tokens"]) for i in valid])}
    for label, endpoint in FIELDS.items():
        usable = [i for i in valid if base[i][endpoint] is not None and patch[i][endpoint] is not None]
        left = [duration(base[i], endpoint) for i in usable]
        right = [duration(patch[i], endpoint) for i in usable]
        delta = [r - l for l, r in zip(left, right)]
        scheduled = [duration(patch[i], endpoint, "scheduled_ns")
                     - duration(base[i], endpoint, "scheduled_ns") for i in usable]
        metric = {"baseline": distribution(left), "patch": distribution(right),
                  "paired_delta_ms": distribution(delta), "paired_delta_from_schedule_ms": distribution(scheduled),
                  "n_faster": sum(d < 0 for d in delta)}
        if block_intervals and label in {"first_content_ms", "response_ms"}:
            seq_deltas = [(base[i]["sequence"], d) for i, d in zip(usable, delta)]
            metric["paired_block_bootstrap"] = paired_block_interval(seq_deltas, len(base))
        result[label] = metric
    return result


def arm_stats(rows):
    all_rows = list(rows.values())
    good = [r for r in all_rows if r["ok"]]
    return {"planned": len(rows), "served": len(good),
            "error_ids": sorted(r["id"] for r in all_rows if not r["ok"]),
            "missing_first_text": sum(r["first_content_ns"] is None for r in good),
            "issue_lag_ms": distribution([r["issue_lag_ns"] / 1e6 for r in all_rows]),
            "delivered_output_tokens": sum(r["completion_tokens"] for r in good),
            "output_tokens": distribution([r["completion_tokens"] for r in good]),
            "finish_reasons": dict(Counter(r["finish_reason"] for r in good)),
            "first_two_ids_coalesced": sum(r["first_token_ns"] == r["second_token_ns"] for r in good)}


def analyze(root, plan_path):
    raw = plan_path.read_bytes()
    plan_digest = hashlib.sha256(raw).hexdigest()
    prompts = {}
    for seq, r in enumerate(json.loads(raw)["requests"]):
        ids = r["input_ids"]
        check(r["id"] not in prompts and ids, "duplicate or empty prompt")
        prompts[r["id"]] = {"input_length": len(ids), "sequence": seq, "cap": r["max_new_tokens"],
                            "digest": hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()}
    long_ids = [i for i, p in prompts.items() if 1408 <= p["input_length"] <= 2048]
    check(long_ids, "plan has no 1408–2048-token prompts")
    arms = {n: read_arm(root, n, prompts) for n in ARMS}
    seeds = set()
    for n in ARMS:
        record = json.loads((root / n / "run.json").read_text())
        check(record["plan_sha256"] == plan_digest and record["limit"] == len(prompts)
              and tuple(record["rates"]) == RATES and record["serial"] is False,
              f"{n}: wrong workload settings")
        seeds.add(record["seed"])
        for rate in RATES:
            phases = [p for p in record["phases"] if p["phase"] == "measured" and p["rate"] == rate]
            check(len(phases) == 1 and phases[0]["planned"] == len(prompts) and
                  phases[0]["errors"] == sum(not r["ok"] for r in arms[n][rate].values()),
                  f"{n}/{rate}: run and raw logs disagree")
    check(len(seeds) == 1, "actual traffic seeds differ across arms")
    seed = seeds.pop()
    start = {name: min(r["scheduled_ns"] for r in rates[RATES[0]].values())
             for name, rates in arms.items()}
    run_order = sorted(ARMS, key=start.get)
    declared = root / "arm-order.txt"
    if declared.is_file():
        check(run_order == declared.read_text().splitlines(), "declared/observed launch order mismatch")
    check(run_order[0] == "0-direct" and run_order[-1] == "1-direct" and
          set(run_order[1:3]) == set(TIMED_PAIRS[0]) and set(run_order[3:5]) == set(TIMED_PAIRS[1]) and
          run_order[1].split("-")[1] != run_order[3].split("-")[1], "arm order is not counterbalanced")
    result = {"plan_sha256": plan_digest, "execution_order": run_order, "traffic_seed": seed,
              "planned_prompts": len(prompts), "long_prompts": len(long_ids),
              "sign": "patch minus baseline in ms. Negative favors patch.",
              "primary": "Per order, median paired first-content latency difference among 1408–2048-token prompts at 4 requests/s.",
              "interval_interpretation": "95% percentile sensitivity resampling contiguous paired arrival blocks of 8 with replacement. Conditional on this schedule and allocation. Correlation across blocks can reduce coverage. Orders and host pairs are reported separately.",
              "rates": {}}
    runtime = root / "runtime-audit.json"
    if runtime.is_file():
        audit = json.loads(runtime.read_text())
        result["verified_runtime"] = {k: audit.get(k) for k in ("verified", "prefill_node", "decode_node", "model_sha256")}
    for rate in RATES:
        rows = {n: arms[n][rate] for n in ARMS}
        ref = rows["0-direct"]
        for arm in rows.values():
            check_arrivals(arm, rate, seed + RATES.index(rate))
        ordered = sorted((x["sequence"], x["scheduled_ns"]) for x in ref.values())
        check([x[1] for x in ordered] == sorted({x[1] for x in ordered}), "reversed or duplicate departures")
        ok = [i for i in prompts if all(a[i]["ok"] for a in rows.values())]
        exact = {i for i in ok if all(signature(a[i]) == signature(ref[i]) for a in rows.values())}
        prefix = {i for i in ok if len(ref[i]["tokens"]) >= 2 and
                  all(a[i]["tokens"][:2] == ref[i]["tokens"][:2] for a in rows.values())}
        groups = {"all": list(prompts), "long": long_ids, "shorter": [i for i in prompts if i not in long_ids],
                  "long_exact_six": [i for i in long_ids if i in exact],
                  "long_same_first_two_six": [i for i in long_ids if i in prefix]}
        groups["all_exact_six"] = [i for i in prompts if i in exact]
        rate_result = {"offered_span_requests_per_second": (len(ref) - 1) * 1e9 / (ordered[-1][1] - ordered[0][1]),
                       "arms": {n: arm_stats(a) for n, a in rows.items()}, "all_six_ok": len(ok),
                       "all_six_exact": len(exact), "all_six_same_first_two": len(prefix),
                       "direct_end_minus_start_long": compare(ref, rows["1-direct"], long_ids),
                       "direct_end_minus_start_all": compare(ref, rows["1-direct"], list(prompts)),
                       "orders": []}
        for names in TIMED_PAIRS:
            base, patch = (rows[n] for n in names)
            output = {"baseline_name": names[0], "patch_name": names[1],
                      "execution_order": [n for n in run_order if n in names]}
            for group, ids in groups.items():
                output[group] = compare(base, patch, ids, block_intervals=group in {"long", "long_exact_six"})
            rate_result["orders"].append(output)
        result["rates"][rate] = rate_result
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="one allocation only")
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze(args.root, args.plan), indent=2, allow_nan=False) + "\n")
