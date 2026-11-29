"""Replay pinned prompts through two fixed SGLang PD endpoints, using a single client clock."""

import argparse
import hashlib
import http.client
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
import random
import struct
import time


def require(value, message):
    if not value:
        raise ValueError(message)


def append_tokens(prior, incoming, count):
    """completion_tokens is cumulative for both native streaming formats."""
    require(type(count) is int and count >= len(prior), "non-monotone completion count")
    require(isinstance(incoming, list) and all(type(t) is int and t >= 0 for t in incoming),
            "invalid token IDs")
    if len(incoming) == count:
        require(incoming[:len(prior)] == prior, "rewritten cumulative token stream")
        return incoming[len(prior):]
    require(len(prior) + len(incoming) == count, "inconsistent delta/count")
    return incoming


def parse_stream(response, prompt_length, token_cap):
    ids, events = [], []
    first_content = first = second = finish = done_ns = None
    for line in response:
        line = line.rstrip(b"\r\n")
        if not line or line.startswith(b":"):
            continue
        require(line.startswith(b"data:"), "unexpected native SSE line")
        data = line[5:].strip()
        stamp = time.monotonic_ns()
        require(done_ns is None, "SSE data after DONE")
        if data == b"[DONE]":
            done_ns = stamp
            continue
        obj = json.loads(data)
        if "error" in obj:
            raise ValueError("native SSE returned an error")
        meta = obj["meta_info"]
        require(meta["prompt_tokens"] == prompt_length, "decode input length mismatch")
        reason = meta.get("finish_reason")
        require(finish is None, "data after final generation event")
        if reason is not None:
            finish = reason["type"]
            require(finish in {"stop", "length"}, "abnormal decode finish")
        newly_visible = append_tokens(ids, obj.get("output_ids", []), meta["completion_tokens"])
        if newly_visible:
            ids.extend(newly_visible)
            require(len(ids) <= token_cap, "server exceeded generation cap")
            events.append([stamp, len(newly_visible)])
            if first is None:
                first = stamp
            if second is None and len(ids) >= 2:
                second = stamp
        if first_content is None and (obj.get("text") or "").strip():
            first_content = stamp
    end = time.monotonic_ns()
    require(done_ns is not None and finish is not None and bool(ids), "incomplete native stream")
    if finish == "length":
        require(len(ids) == token_cap, "unexpected length-limited output")
    last = events[-1][0]
    return dict(first_token_ns=first, second_token_ns=second, first_content_ns=first_content,
                last_token_ns=last, done_ns=done_ns, end_ns=end, completion_tokens=len(ids),
                finish_reason=finish, tokens=ids, events=events)


def transfer(host, port, payload, streaming, prompt_length, cap, timeout):
    encoded = json.dumps(dict(payload, stream=streaming), separators=(",", ":")).encode()
    with closing(http.client.HTTPConnection(host, port, timeout=timeout)) as conn:
        sent = time.monotonic_ns()
        conn.request("POST", "/generate", body=encoded, headers={"Content-Type": "application/json"})
        with conn.getresponse() as response:
            headers = time.monotonic_ns()
            require(response.status == 200, f"HTTP {response.status} from port {port}")
            if streaming:
                require("text/event-stream" in response.getheader("Content-Type", ""),
                        "decode did not produce native SSE")
                result = parse_stream(response, prompt_length, cap)
                result.update(decode_post_ns=sent, decode_headers_ns=headers)
                return result
            raw = response.read()
            end = time.monotonic_ns()
            obj = json.loads(raw)
            meta = obj["meta_info"]
            require(meta.get("prompt_tokens") == prompt_length, "prefill input length mismatch")
            require((meta.get("finish_reason") or {}).get("type") in {"stop", "length"},
                    "abnormal prefill finish")
            return dict(prefill_post_ns=sent, prefill_end_ns=end, prefill_tokens=obj.get("output_ids", []))


def run_one(row, prompt, args, prefill_pool):
    cap = prompt["max_new_tokens"]
    body = dict(input_ids=prompt["input_ids"],
                sampling_params=dict(temperature=0, max_new_tokens=cap, ignore_eos=False),
                bootstrap_host=args.prefill, bootstrap_port=args.bootstrap_port,
                bootstrap_room=row["room"])
    row["start_ns"] = time.monotonic_ns()
    row["issue_lag_ns"] = row["start_ns"] - row["scheduled_ns"]
    p = prefill_pool.submit(transfer, args.prefill, args.prefill_port, body, False,
                            row["prompt_tokens"], cap, args.timeout)
    failure = None
    try:
        row.update(transfer(args.decode, args.decode_port, body, True, row["prompt_tokens"],
                            cap, args.timeout))
    except Exception as exc:
        failure = exc
    try:
        row.update(p.result())
        if row.get("tokens") and row["prefill_tokens"]:
            require(row["prefill_tokens"] == row["tokens"][:len(row["prefill_tokens"])],
                    "prefill and decode streams disagree on shared prefix")
    except Exception as exc:
        failure = failure or exc
    row["ok"] = failure is None
    if failure:
        row.update(error=f"{type(failure).__name__}: {failure}", failed_ns=time.monotonic_ns())
    return row


def input_digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def check_inputs(prompts, limit):
    require(len(prompts) == limit and len({p["id"] for p in prompts}) == limit,
            "plan lacks unique request IDs")
    for p in prompts:
        require(type(p["id"]) is int and p["input_ids"] and 0 < p["max_new_tokens"] <= 128,
                "invalid planned prompt or generation cap")
        require(all(type(n) is int and n >= 0 for n in p["input_ids"]), "invalid input token ID")
    return prompts


def offsets(count, rate, seed):
    rng = random.Random(seed)
    offset = 0.0
    result = [0]
    for _ in range(count - 1):
        offset += rng.expovariate(rate)
        result.append(round(offset * 1e9))
    return result


def phase(args, phase_name, prompts, rate, wire_base, output, clients, prefills, seed):
    planned = offsets(len(prompts), rate, seed) if rate else [0] * len(prompts)
    common = []
    for i, prompt in enumerate(prompts):
        common.append(dict(phase=phase_name, rate=rate, id=prompt["id"], room=wire_base + i,
                           sequence=i, prompt_tokens=len(prompt["input_ids"]),
                           input_sha256=input_digest(prompt["input_ids"]), max_new_tokens=prompt["max_new_tokens"]))
    start = time.monotonic_ns() + 50_000_000 if rate else None
    futures = []
    errors = 0

    def record(row):
        output.write(json.dumps(row, separators=(",", ":")) + "\n")
        output.flush()
        return int(not row["ok"])

    for i, row in enumerate(common):
        scheduled = start + planned[i] if rate else time.monotonic_ns()
        if rate:
            delay = (scheduled - time.monotonic_ns()) / 1e9
            if delay > 0:
                time.sleep(delay)
        row["scheduled_ns"] = scheduled
        if rate:
            futures.append(clients.submit(run_one, row, prompts[i], args, prefills))
        else:
            errors += record(run_one(row, prompts[i], args, prefills))
    for f in as_completed(futures):
        errors += record(f.result())
    return dict(phase=phase_name, rate=rate, planned=len(prompts), errors=errors)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefill", "--prefill-host", required=True)
    ap.add_argument("--decode", "--decode-host", required=True)
    ap.add_argument("--prefill-port", type=int, default=19101)
    ap.add_argument("--decode-port", type=int, default=19102)
    ap.add_argument("--bootstrap-port", type=int, default=19898)
    ap.add_argument("--rates", nargs="+", type=float, default=[4.0, 12.0])
    ap.add_argument("--seed", type=int, default=53443)
    ap.add_argument("--limit", type=int, default=96)
    ap.add_argument("--serial", action="store_true", help="Run serial references instead of timed traffic")
    ap.add_argument("--timeout", type=float, default=180)
    args = ap.parse_args()
    require(2 <= args.limit < 100_000, "invalid prompt limit")
    require(args.timeout > 0 and args.rates and all(math.isfinite(r) and r > 0 for r in args.rates)
            and len(set(args.rates)) == len(args.rates), "invalid rates or timeout")
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    prompts = check_inputs(plan["requests"], args.limit)
    warmups = check_inputs(plan["warmup_requests"], len(plan["warmup_requests"]))
    require(len(warmups) >= 6, "at least six independent warmups are required")
    require({p["id"] for p in prompts}.isdisjoint(p["id"] for p in warmups), "warmup overlaps measured IDs")
    require({input_digest(p["input_ids"]) for p in prompts}.isdisjoint(input_digest(p["input_ids"]) for p in warmups),
            "warmup overlaps measured input")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = dict(plan_sha256=hashlib.sha256(raw).hexdigest(), seed=args.seed,
                   limit=args.limit, rates=args.rates, serial=args.serial, phases=[])
    with (args.out / "requests.jsonl").open("x") as log, \
            ThreadPoolExecutor(args.limit) as clients, ThreadPoolExecutor(args.limit) as prefills:
        summary["phases"].append(phase(args, "warmup", warmups, 0.0, 7_000_000,
                                       log, clients, prefills, args.seed))
        if args.serial:
            summary["phases"].append(phase(args, "serial", prompts, 0.0, 8_000_000,
                                           log, clients, prefills, args.seed))
        else:
            for i, rate in enumerate(args.rates):
                summary["phases"].append(phase(args, "measured", prompts, rate, 10_000_000 + i * 100_000,
                                               log, clients, prefills, args.seed + i))
    with (args.out / "run.json").open("x") as f:
        json.dump(summary, f, indent=2)
    return int(any(p["errors"] for p in summary["phases"]))


if __name__ == "__main__":
    raise SystemExit(main())
