# Fixed P1/D2 endpoint replay on the November 29 baseline

This synthetic test measures transfer-to-decode latency inside SGLang. Four requests each supply exactly 2,048 input tokens and request two generated tokens. The comparison uses 24 closed-loop waves per order and matches requests across two runs of the same workload. The baseline already stages KV data in NIXL buffers. The candidate can prepare a second peer's source slice while the first write is pending. Two direct P1/D2 controls and a single-host TP2 reference check generated token IDs. Both measured arms disable NIXL KV packing.

The replay uses Qwen3-0.6B BF16 on two GB200 hosts connected by NIXL/UCX, with one GPU for prefill and two for decode. Select a Linux arm64 image prepared from the OCI manifest `lmsysorg/sglang@sha256:3310751d902a1ffb23995dc41e840c31e4225870464cd5d19edbb80d80f407ed`. The SHA256 of an Enroot SquashFS file, when available for the actual run, is recorded separately. The hosts must share the output directory, expose the requested GPUs and allow peer HTTP, bootstrap and RDMA traffic.

## Measured endpoint latency

All four length/depth cells passed the timed and serial direct-reference token checks. All 24 measured waves per order qualified at 2,048 input tokens and depth four. The following p50 intervals incorporate the cross-host clock bounds. The 96 per-request observations in each arm are grouped into those 24 waves.

| Order | Main per-request p50 (ms) | Candidate per-request p50 (ms) | Median paired per-request change (ms) | Median paired change for the full wave (ms) |
|---|---:|---:|---:|---:|
| Main first | 9.69–9.76 | 8.57–8.63 | −1.19 to −1.05 | −2.55 to −2.46 |
| Candidate first | 9.68–9.75 | 8.49–8.56 | −1.37 to −1.22 | −2.04 to −1.95 |

The [anonymized aggregate](results-2048x4.json) includes the per-order clock bounds, HTTP p50/p95, paired wave intervals, exact-output counts and measured image-file receipt. Both orders used the same host pair.

## Reproduce

Use a clone containing both commits in [revisions.txt](revisions.txt). Download the model with `hf download` so the inventory can verify its snapshot metadata, config, weight and tokenizer bytes.

```bash
# From this directory in the benchmark checkout, on both hosts.
export BENCH="$PWD" SGLANG_REPO=/path/to/sglang MODEL=/shared/qwen3-0.6b
export OUT=/shared/endpoint-results
export PREFILL_GPU_IDS=0 DECODE_GPU_IDS=1,2
set -a
. ./revisions.txt
set +a
export BASE_REF="$baseline" PATCH_REF="$patched"
git -C "$SGLANG_REPO" fetch https://github.com/samnordmann/sglang "$PATCH_REF"

# Run once before starting the servers.
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir "$MODEL"
mkdir "$OUT"
python plan.py freeze "$BENCH" "$OUT"

# Run concurrently on the designated hosts, inside the image.
# Host A
bash "$BENCH/run_host.sh" 0 prefill-a.example decode-a.example "$OUT"
# Host B
bash "$BENCH/run_host.sh" 1 prefill-a.example decode-a.example "$OUT"
```

```bash
python validate.py "$OUT"
python export.py "$OUT" --out "$OUT/results-2048x4.json"
# For an Enroot run, add --squashfs-receipt /path/to/image.sha256 when the
# actual .sqsh file used for the run has been independently hashed.
```

The launcher and workload helpers link to the original portable harness. The dated revision manifests and [hook installer](install_endpoints.py) identify the assessed code. The exporter checks both ranks' instrumented-source hashes against [baseline](hooks-baseline.json) and [candidate](hooks-patched.json). It recalculates the results from the raw receipts and exports relative durations and counts. Raw timestamps, room IDs, hosts, device IDs, file paths and network identifiers remain local.

The primary wave interval spans the first prefill completion callback through the last request's first decode result across both decode ranks. Cross-host clock calibration provides lower and upper bounds. End-to-end HTTP is measured separately on the client. A negative candidate-minus-baseline delta means earlier completion. AB and BA retain separate distributions with 24 paired waves each. The four requests within a wave share execution and scheduling. A secondary calculation retains entire waves whose outputs match both direct controls in every timed and serial arm. This reports the retained count and absolute and paired p50 bounds; a filtered estimate does not qualify a failed primary cell. The endpoint covers SGLang's processing through the decode result; a real question-answering workload uses different inputs, generation lengths, arrival patterns and a client-visible endpoint. [HotpotQA replay](../hotpotqa-2026-11-29/README.md) · [Historical replay](../README.md).

## Single-node K/V byte check

The [payload oracle](gpu_payload.py) exercises the candidate's transfer worker, real NIXL/UCX WRITEs, the CHUNK_READY wire serializer/parser, and the GPU scatter into both decode caches. Run it in the same image on a single host with three visible GB200 GPUs and a checkout of the exact candidate. It uses local pipes for bootstrap and control messages.

```bash
# Inside the container, from this benchmark directory.
export CANDIDATE_TREE=/path/to/candidate
git -C "$CANDIDATE_TREE" rev-parse HEAD        # expected 9364e0d15c8262a8176b16ed944e1e858cbf53d5
echo '617e904329462bb9950d77196be77c901eb2153d943c7b8b5a780c445a44a42e  gpu_payload.py' | sha256sum -c -
CUDA_VISIBLE_DEVICES=0,1,2 PYTHONPATH="$CANDIDATE_TREE/python" python gpu_payload.py --out /tmp/gpu-payload.json
```

The oracle deliberately returns PENDING for the first successful or in-progress status observation, forcing the worker to use its second disjoint source view regardless of link speed. It checks the actual transport status is DONE immediately before forwarding each CHUNK_READY notice. It compares every packed byte, both K and V after scatter, and the untouched guard regions. The serving latency measurements above use ordinary transport status polling.

The [byte-check receipt](gpu-payload-evidence.json) records one registered sender allocation with source offsets 0 and 327,680. Each peer received its expected 327,680 bytes at destination offsets 256 and 512. Both K and V matched in all four layers, the guards passed, and both notifications followed a real DONE status. Independent CPU reconstruction of each packed FP16 byte pattern reproduced both SHA256 values.
