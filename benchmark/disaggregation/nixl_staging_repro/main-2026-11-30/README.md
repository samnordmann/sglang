# SGLang staging replay on main, November 30

The baseline is `2961ce13b70a3c69ce043bc63ae20ed34990e903`. The pull request head is `d49ec5b134b675df35a13a640b0d5fe3c1a739b1`. The replay covers fixed prefill TP1 to decode TP2 using the Qwen3-0.6B BF16 model and NIXL/UCX on GB200 hosts. Two host pairs replay the same 96 HotpotQA questions at 4 offered requests/s. A separate pair runs the 2,048-token scheduler benchmark with four concurrent requests in both orders.

## Reproduce the comparison

Apply the adjustments for these revisions in a disposable checkout of this benchmark repository. Both older benchmark directories retain their original contents in Git.

```bash
git apply --check benchmark/disaggregation/nixl_staging_repro/main-2026-11-30/replay.patch
git apply benchmark/disaggregation/nixl_staging_repro/main-2026-11-30/replay.patch
```

Build the same userspace on both hosts. Start from the ARM64 base `lmsysorg/sglang@sha256:3310751d902a1ffb23995dc41e840c31e4225870464cd5d19edbb80d80f407ed`. From this dated directory, install the five [hash-pinned wheels](fetch_wheels.py) into the image and save it once for all arms. The source requires FlashInfer 0.7.5.post1. Both the shared and SM100a-specific CUDA 13 caches use that version.

```bash
python fetch_wheels.py wheels
(cd wheels && sha256sum -c SHA256SUMS)
python -m pip install --no-deps --no-index --force-reinstall wheels/*.whl
```

The updated shell examples in the two historical directories are only visible after applying the replay patch. Use their reproduction sections. Their tables describe the November 29 experiment.

For the HotpotQA run, prepare the exact source trees as follows under a shared `REPLAY_WORK` directory.

```bash
git clone https://github.com/sgl-project/sglang "$REPLAY_WORK/main"
git -C "$REPLAY_WORK/main" checkout --detach 2961ce13b70a3c69ce043bc63ae20ed34990e903
git -C "$REPLAY_WORK/main" fetch https://github.com/samnordmann/sglang d49ec5b134b675df35a13a640b0d5fe3c1a739b1
git -C "$REPLAY_WORK/main" worktree add --detach "$REPLAY_WORK/patched" d49ec5b134b675df35a13a640b0d5fe3c1a739b1
```

Follow the [HotpotQA instructions](../hotpotqa-2026-11-29/README.md) to materialize the pinned inputs and start both server roles. Use the baseline and candidate commits above for the two runtime checkouts. For each HotpotQA host argument, use its actual node hostname as reported by Python’s `socket.gethostname()`, with working RDMA addressing between the hosts. The production commands and source manifests in the patch run the single 4 req/s phase. Use the [scheduler instructions](../endpoints-2026-11-29/README.md) with `BASE_REF` and `PATCH_REF` set to the revisions above. Set `CANDIDATE_TREE="$REPLAY_WORK/patched"` for the [three-GPU payload check](../endpoints-2026-11-29/gpu_payload.py). The check exercises the PR worker, two disjoint source regions, and real NIXL completions.

## Measured results

The following medians subtract staged main from the staged candidate for each matched long prompt. Lower is earlier. The two comparisons on each host pair share its arrivals and placement.

| Host pair | First arm | First visible text at 4 req/s (ms) | Block bootstrap 95% interval (ms) | Full response (ms) |
|---|---|---:|---:|---:|
| A | main | -0.72 | [-0.85, -0.57] | +1.70 |
| A | PR | -1.25 | [-1.41, -1.14] | -0.38 |
| B | PR | -1.10 | [-1.24, -0.95] | -0.72 |
| B | main | -0.55 | [-0.64, -0.41] | -1.33 |

The 2,048-token scheduler cohort passed the direct-control token checks. Each order ran 24 waves of four concurrent requests. With 64 tokens and one request, the two orders regressed by 0.13–0.35 ms. The [four scheduler control cells](scheduler-controls.json) give the direction at both lengths and depths. The [scheduler receipt](scheduler.json) includes absolute p50/p95 and clock bounds. The [HotpotQA receipt](hotpot.json) includes all four order-specific estimates, anchored direct controls, shorter prompts and complete-output matching.

The [correctness receipt](correctness.json) records 186 passing tests, 194 passing subtests and the per-peer K/V byte hashes.
