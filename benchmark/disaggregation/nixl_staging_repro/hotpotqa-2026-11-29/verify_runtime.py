"""Check launch isolation, identical model bytes, exact source trees and UCX route tables."""
import json
from pathlib import Path
import re
import sys

from transport import attest

ARMS = ["0-direct", "0-baseline", "0-patched", "1-patched", "1-baseline", "1-direct"]


def check(ok, why):
    if not ok:
        raise ValueError(why)


EXPECTED_OCI = "sha256:3310751d902a1ffb23995dc41e840c31e4225870464cd5d19edbb80d80f407ed"


def image_identity(root):
    manifest = root / "oci-manifest-digest.txt"
    archive = root / "image.sha256"
    if manifest.exists():
        digest = manifest.read_text().strip()
        check(digest == EXPECTED_OCI, "unexpected OCI manifest")
    check(manifest.exists() or archive.exists(), "missing image provenance")
    archive_digest = None
    if archive.exists():
        entry = archive.read_text().strip().split(maxsplit=1)
        check(len(entry) == 2 and re.fullmatch(r"[0-9a-f]{64}", entry[0])
              and entry[1].endswith(".sqsh"), "invalid SquashFS sha256 receipt")
        archive_digest = entry[0]
    return {"recipe_oci_manifest_digest": EXPECTED_OCI, "squashfs_file_sha256": archive_digest}


def verify(root, harness):
    a, b = [json.loads((root / f"node-{rank}.json").read_text()) for rank in (0, 1)]
    check(a["host"] != b["host"] and a["ip"] != b["ip"] and len(a["gpus"]) == 1 and len(b["gpus"]) == 2, "placement")
    check(a["hashes"] == b["hashes"] and a["revision"] == b["revision"] == "c1899de289a04d12100db370d81485cdf75e47ca", "model")
    check(set(a["gpus"]).isdisjoint(b["gpus"]) and all("GB200" in line for line in a["gpus"] + b["gpus"]), "GPU")
    revisions = json.loads((harness / "revisions.json").read_text())
    check(json.loads((root / "revisions.json").read_text()) == revisions, "runtime revisions")
    packages = None
    for rank in (0, 1):
        check(json.loads((root / f"revisions-{rank}.json").read_text()) == revisions, "rank revisions")
        for arm in ("baseline", "patched"):
            expected = {line.split()[1] for line in (harness / f"production-{arm}.sha256").read_text().splitlines()}
            verified = {(line.rsplit(": ", 1))[0] for line in (root / f"source-{rank}-{arm}.txt").read_text().splitlines() if line.endswith(": OK")}
            check(expected == verified and len(expected) >= 8, "production source checksum")
            env = json.loads((root / f"packages-{rank}-{arm}.json").read_text())
            selected = {k: env[k] for k in ("packages", "mismatches", "nixl", "flashinfer_cubin", "torch_cuda", "capability")}
            check(packages is None or packages == selected, "different runtime packages")
            packages = selected
    data = json.loads((harness / "plan.json").read_text())
    plan = data["requests"]
    check(len(plan) == 96 and len(data["warmup_requests"]) >= 6, "expected workload")
    arms = (root / "arm-order.txt").read_text().splitlines()
    seed = int((root / "seed.txt").read_text())
    alternate = ["0-direct", "0-patched", "0-baseline", "1-baseline", "1-patched", "1-direct"]
    check((arms, seed) in [(ARMS, 53443), (alternate, 53445)], "launch order")
    config = a["config"]
    stride = config["num_hidden_layers"] * 2 * (config["num_key_value_heads"] // 2) * config["head_dim"] * 2
    sizes = {((len(row["input_ids"]) + 15) // 16) * 16 * stride for row in plan}
    routes = {}
    for arm in arms:
        folder = root / arm
        check((folder / "client-exit.txt").read_text().strip() == "0", f"{arm} client")
        record = json.loads((folder / "run.json").read_text())
        check(record["seed"] == seed and record["limit"] == 96 and
              [(p["phase"], p["planned"], p["rate"], p["errors"]) for p in record["phases"]] ==
              [("warmup", len(data["warmup_requests"]), 0, 0), ("measured", 96, 4, 0), ("measured", 96, 12, 0)],
              f"{arm} complete traffic")
        for name, tp, gpus in (("prefill","1","0"), ("decode","2","1,2")):
            info = json.loads((folder / f"{name}-cmd.json").read_text())
            cmd, env = info["argv"], info["env"]
            check(cmd[cmd.index("--tp") + 1] == tp and cmd[cmd.index("--disaggregation-transfer-backend")+1] == "nixl" and cmd[cmd.index("--page-size")+1] == "16", "server flags")
            check(env["SGLANG_DISAGG_STAGING_BUFFER"] == str(int(not arm.endswith("-direct"))) and env["CUDA_VISIBLE_DEVICES"] == gpus, "server env")
        if not arm.endswith("-direct"):
            lines = (folder / "prefill.log").read_text().splitlines()
            pids = {int(m.group(1)) for l in lines if "remote memory write by ucp_put" in l and "from cuda/" in l and " to cuda/" in l for m in [re.search(r"\[[\w.-]+:(\d+):\d+\]", l)] if m}
            check(len(pids) == 1, f"{arm} GPU PUT process")
            rows = attest(lines, sizes, next(iter(pids)))
            check(all(r["direct_rdma"] for r in rows), f"{arm} direct RDMA")
            routes[arm] = dict(sender_pid=next(iter(pids)), remote_targets=sorted({r["dst"] for r in rows}),
                               predicted_bulk_sizes_bytes=sorted(sizes), lanes=sorted({r["lane"] for r in rows}),
                               evidence_type="UCX sender protocol tables for prompt-derived, page-rounded KV sizes")
    return dict(verified=True, prefill_node=a["host"], decode_node=b["host"], gpus=a["gpus"] + b["gpus"],
                revision=a["revision"], model_sha256=a["hashes"], source_files_verified_per_revision_per_node=len(expected),
                arms=arms, seed=seed, staged_transport=routes, source_commits=revisions,
                runtime_packages=packages, image=image_identity(root))


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    result = verify(folder, Path(__file__).resolve().parent)
    (folder / "runtime-audit.json").write_text(json.dumps(result, indent=2) + "\n")
