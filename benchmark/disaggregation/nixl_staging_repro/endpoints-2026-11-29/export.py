"""Recompute both-order wave and per-request estimates for the 2048-token, depth-four cell."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from endpoint_sensitivity import inspect as matching_wave_sensitivity
from export_evidence import export as strip_identifiers
from validate import need, summarize

HERE = Path(__file__).resolve().parent
SOURCE_OCI = "sha256:3310751d902a1ffb23995dc41e840c31e4225870464cd5d19edbb80d80f407ed"


def check_source(root):
    revisions = dict(line.split("=") for line in (HERE / "revisions.txt").read_text().splitlines())
    for arm, commit in revisions.items():
        hooks = (HERE / f"hooks-{arm}.json").read_text()
        expected_files = {line.split()[1] for line in (HERE / f"files-{arm}.sha256").read_text().splitlines()}
        for role in (0, 1):
            hook_receipt = json.loads((root / f"hooks-{role}-{arm}.json").read_bytes())
            need(hook_receipt == json.loads(hooks), f"unexpected {role}/{arm} hook or transport source")
            revision = root / f"revision-{role}-{arm}.txt"
            files = root / f"verified-{role}-{arm}.txt"
            need(revision.exists() or files.exists(), f"missing {role}/{arm} source receipt")
            if revision.exists():
                need(revision.read_text().strip() == commit, f"incorrect {role}/{arm} git revision")
            if files.exists():
                passed = {line[:-4] for line in files.read_text().splitlines() if line.endswith(": OK")}
                need(expected_files == passed, f"incomplete {role}/{arm} file checksums")
    return revisions


def export(root, squashfs_receipt=None):
    revs = check_source(root)
    raw = summarize(root)
    source = raw["source"]
    plan_sha = hashlib.sha256((HERE / "serving-plan.json").read_bytes()).hexdigest()
    need(source["plan"]["bundle_plan_sha256"] == plan_sha, "frozen plan differs from published plan")
    nodes = [json.loads((root / f"node-{role}.json").read_bytes()) for role in (0, 1)]
    need(nodes[0]["packages"] == nodes[1]["packages"], "runtime packages differ")
    need(nodes[0]["revision"] == "c1899de289a04d12100db370d81485cdf75e47ca", "model revision")
    receipt = root / "image.sha256" if squashfs_receipt is None else squashfs_receipt
    sqsh = None
    if receipt.exists():
        parts = receipt.read_text().strip().split(maxsplit=1)
        need(len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0])
             and parts[1].endswith(".sqsh"), "expected a SquashFS file checksum")
        sqsh = parts[0]
    elif squashfs_receipt is not None:
        raise ValueError("specified SquashFS receipt unavailable")
    # The reused historical exporter supports numbered pair labels. No pair number is exported here.
    data = strip_identifiers(raw, 1, revs["baseline"], revs["patched"])
    cell = "L2048-D4"
    row = data["cells"][cell]
    row["compared_requests_per_timed_arm"] = 96
    row["rooms_differing_from_monolithic_tp2_per_arm"] = {
        arm: len(rooms) for arm, rooms in source["cases"][cell]["monolithic_differences"].items()}
    return {
        "baseline": revs["baseline"], "candidate": revs["patched"],
        "model": "Qwen/Qwen3-0.6B BF16", "model_commit": nodes[0]["revision"],
        "model_files_sha256": nodes[0]["hashes"], "packages": nodes[0]["packages"],
        "recipe_oci_manifest_digest": SOURCE_OCI, "squashfs_file_sha256": sqsh,
        "topology": "one P1/D2 GB200 host pair; inter-node NIXL/UCX",
        "instrumentation": "buffered prefill and decode result callbacks",
        "payload": "2048 input tokens, 2 generated tokens, 4 simultaneous requests",
        "staging": "enabled in both measured arms, KV packing disabled",
        "frozen_plan_source_sha256": plan_sha,
        "all_cells_qualified": data["all_cells_qualified"],
        "qualification_by_cell": {key: entry["qualified"] for key, entry in data["cells"].items()},
        "cell": cell, "result": row,
        "secondary_matching_waves": matching_wave_sensitivity(raw),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--squashfs-receipt", type=Path,
                        help="sha256sum receipt for the exact .sqsh file passed to this launch")
    args = parser.parse_args()
    args.out.write_text(json.dumps(export(args.raw_dir, args.squashfs_receipt),
                                    indent=2, allow_nan=False) + "\n")
