"""Export aggregates from two hardware-qualified pairs, without machine or request identifiers."""
import argparse
import json
from pathlib import Path

from analyze import analyze, check
from verify_runtime import verify

HERE = Path(__file__).resolve().parent
PLAN_SHA256 = "772dbaaa597794e6985861e1e5e3db075cdfcd7126365413c69d0ff95d6b92fd"


def metric_stats(metric):
    result = {key: metric[key] for key in ("baseline", "patch", "paired_delta_ms",
                                             "paired_delta_from_schedule_ms", "n_faster")}
    if "paired_block_bootstrap" in metric:
        interval = metric["paired_block_bootstrap"]
        result["paired_median_95pct_block_interval_ms"] = interval["percentile_95_ms"]
    return result


def condense_rate(rate):
    orders = []
    for order in rate["orders"]:
        item = {"execution_order": order["execution_order"], "groups": {}}
        for group in ("all", "long", "shorter", "long_exact_six"):
            original = order[group]
            entry = {key: original[key] for key in ("offered", "both_ok", "both_exact",
                        "baseline_generated_tokens", "patch_generated_tokens")}
            for metric in ("first_content_ms", "response_ms"):
                entry[metric] = metric_stats(original[metric])
            item["groups"][group] = entry
        orders.append(item)
    direct = rate["direct_end_minus_start_long"]
    arms = {}
    for name, arm in rate["arms"].items():
        arms[name] = {key: arm[key] for key in ("planned", "served", "missing_first_text", "issue_lag_ms",
                      "delivered_output_tokens", "output_tokens", "finish_reasons", "first_two_ids_coalesced")}
    return {"offered_span_requests_per_second": rate["offered_span_requests_per_second"],
            "all_six_ok": rate["all_six_ok"], "all_six_exact": rate["all_six_exact"],
            "all_six_same_first_two": rate["all_six_same_first_two"], "arms": arms,
            "direct_last_minus_first_long_ms": {key: direct[key]["paired_delta_ms"]
                                                for key in ("first_content_ms", "response_ms")},
            "direct_first_content_long_ms": {"start": direct["first_content_ms"]["baseline"],
                                              "end": direct["first_content_ms"]["patch"]},
            "orders": orders}


def export(a, b, plan):
    result = {"source": json.loads((HERE / "revisions.json").read_text()),
              "model": "Qwen/Qwen3-0.6B", "topology": "P1/D2, GB200, inter-node NIXL/UCX",
              "plan_sha256": PLAN_SHA256, "units": "ms except explicit counts and rates",
              "paired_delta": "patch minus baseline, matched prompt IDs in one order and allocation",
              "interval": "10000 percentile resamples of contiguous blocks of 8 planned arrivals; per allocation",
              "pairs": {}}
    hosts = set()
    devices = set()
    for label, folder, seed in (("A", a, 53443), ("B", b, 53445)):
        audit = verify(folder, plan.parent)
        nodes = {audit["prefill_node"], audit["decode_node"]}
        check(nodes.isdisjoint(hosts) and devices.isdisjoint(audit["gpus"]), "overlapping host pairs or GPUs")
        hosts.update(nodes)
        devices.update(audit["gpus"])
        audit_source = audit["source_commits"]
        check(audit_source == result["source"] and audit["seed"] == seed, "incorrect revision or run order")
        summary = analyze(folder, plan)
        check(summary["plan_sha256"] == PLAN_SHA256 and summary["long_prompts"] == 64
              and summary["planned_prompts"] == 96, "incorrect corpus")
        packages = audit["runtime_packages"]
        metadata = dict(model_revision=audit["revision"], model_sha256=audit["model_sha256"],
                        torch=packages["packages"]["torch"], nixl=packages["nixl"],
                        torch_cuda=packages["torch_cuda"], flashinfer_cubin=packages["flashinfer_cubin"],
                        image=audit["image"])
        if label == "A":
            result["runtime"] = metadata
        check(result["runtime"] == metadata, "software drift between pairs")
        result["pairs"][label] = {"order": summary["execution_order"], "traffic_seed": seed,
                                  "rates": {str(r): condense_rate(data) for r, data in summary["rates"].items()}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair_a", type=Path)
    parser.add_argument("pair_b", type=Path)
    parser.add_argument("--plan", type=Path, default=HERE / "plan.json")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = export(args.pair_a, args.pair_b, args.plan)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
