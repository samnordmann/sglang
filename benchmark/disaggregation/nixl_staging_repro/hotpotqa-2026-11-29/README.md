# Fixed P1/D2 HotpotQA serving replay

Compare SGLang's staged NIXL KV transfer with and without overlapping preparation of the next peer's source slice. A direct-transfer control brackets the two staged comparisons. One GB200 hosts prefill and the HTTP client. A second machine uses two GB200s for decode. Repeat on a disjoint pair of machines with the reverse order.

The primary measurement is the per-prompt time from issuing a request to the first non-whitespace text observed in the decode SSE stream. For each matching prompt on each order, subtract baseline latency from patched latency, then take the median over **64 long prompts offered at 4 requests/s**. A negative value is earlier. [Protocol](protocol.json) · [Source revisions](revisions.json).

## Measured first visible text

At 4 offered requests/s, the candidate brought forward the first non-whitespace response text by a median of 0.74–1.38 ms across the four matched comparisons. All 64 long prompts are included in each comparison. All 2,304 measured requests completed across both rates and host pairs.

| Host pair and order | Staged main p50 (ms) | Staged candidate p50 (ms) | Median paired change (ms) | 95% block interval (ms) | Median paired full-response change (ms) |
|---|---:|---:|---:|---:|---:|
| A, main first | 20.59 | 19.94 | -0.74 | -0.89 to -0.72 | +2.34 |
| A, candidate first | 20.86 | 19.85 | -1.16 | -1.29 to -1.02 | -1.25 |
| B, candidate first | 21.32 | 20.00 | -1.38 | -1.54 to -1.06 | -5.82 |
| B, main first | 21.34 | 20.09 | -1.08 | -1.28 to -0.83 | -0.76 |

The direct controls used main with staging disabled. At 4 requests/s, first-content p50 was 27.49 and 27.42 ms in pair A and 27.89 and 27.84 ms in pair B. Staging on main already accounts for most of the difference from direct transfer.

At 12 offered requests/s, the four median paired changes were +138, −159, +170 and +15 ms in the same order. The direct controls also behaved differently across host pairs at this load. Their first-content p50s were 9.77 and 9.54 seconds in A and 36.98 and 37.01 ms in B. Full-response times at 4 requests/s also changed direction across runs. The [aggregate measurements](results.json) include both rates, absolute controls, per-order uncertainty and the output-identity sensitivity.

## Inputs

Use Python 3.12 or later for preparation. These commands download the published HotpotQA distractor validation split and the pinned model snapshot. The corpus generator checks the original file hashes. The model inventory checks the downloaded weights and Hugging Face commit metadata independently. The runtime requires a shared filesystem accessible from both machines.

```bash
# From this folder in the benchmark checkout.
export REPRO_DIR="$PWD"
export REPLAY_WORK=/path/to/shared/reproduction
mkdir -p "$REPLAY_WORK"
python -m pip install huggingface_hub jinja2 pyarrow tokenizers
hf download hotpotqa/hotpot_qa distractor/validation-00000-of-00001.parquet \
  --repo-type dataset --revision 1908d6afbbead072334abe2965f91bd2709910ab \
  --local-dir "$REPLAY_WORK/hotpot"
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir "$REPLAY_WORK/model"
python corpus.py "$REPLAY_WORK/hotpot/distractor/validation-00000-of-00001.parquet" \
  "$REPLAY_WORK/model/tokenizer.json" "$REPLAY_WORK/model/tokenizer_config.json" "$REPRO_DIR"
echo '772dbaaa597794e6985861e1e5e3db075cdfcd7126365413c69d0ff95d6b92fd  plan.json' | sha256sum -c -
```

There are 96 measured questions and six separate warmups. Each input includes the original question and its ten complete passages. The length buckets contain 32 prompts each with 256–768, 1,408–1,727 and 1,728–2,048 chat tokens. The generator fixes arrival order and balances output caps of 96 and 128 tokens. Greedy generation may end sooner at EOS. See the [dataset](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab) and the [HotpotQA paper](https://aclanthology.org/D18-1259/).

## Serving

Use the same GPU-enabled Linux arm64 image and package versions on both host pairs. The arm64 OCI manifest used by the preparation recipe is `lmsysorg/sglang@sha256:3310751d902a1ffb23995dc41e840c31e4225870464cd5d19edbb80d80f407ed`. Mount both checkouts, the model, the plan and the output directory at the same paths inside the containers. Allow the containers to access the host RDMA devices and communicate on the server, bootstrap and process-group ports. The script selects GPU index 0 on prefill and indices 1 and 2 on decode. Each pair needs separate machines with these indices available.

```bash
git clone https://github.com/sgl-project/sglang "$REPLAY_WORK/main"
git -C "$REPLAY_WORK/main" checkout --detach 972a1ae0e825f7c9ab5a43d9d4130e292502ac7e
git -C "$REPLAY_WORK/main" fetch https://github.com/samnordmann/sglang \
  9364e0d15c8262a8176b16ed944e1e858cbf53d5
git -C "$REPLAY_WORK/main" worktree add --detach "$REPLAY_WORK/patched" \
  9364e0d15c8262a8176b16ed944e1e858cbf53d5

# Run once on the shared filesystem, in the environment using this manifest.
# A SquashFS launch can additionally supply SQUASHFS_FILE=/path/to/the/actual-image.sqsh.
export OCI_MANIFEST_DIGEST=sha256:3310751d902a1ffb23995dc41e840c31e4225870464cd5d19edbb80d80f407ed
bash run_pair.sh init "$REPLAY_WORK/pair-A" ABBA
bash run_pair.sh init "$REPLAY_WORK/pair-B" BAAB
```

Start these commands concurrently inside the prepared containers on the two machines. The host names should resolve to the interfaces serving the HTTP endpoints. Each process starts a fresh server for every arm and waits for its peer. Repeat these two commands on the second pair with `pair-B` and its own host names.

```bash
# On the first host in pair A (inside the image)
cd "$REPRO_DIR"
bash run_pair.sh 0 "$REPLAY_WORK/pair-A" prefill-a.example decode-a.example \
  "$REPLAY_WORK/model" "$REPLAY_WORK/main" "$REPLAY_WORK/patched"

# Concurrently on the second host in pair A
cd "$REPRO_DIR"
bash run_pair.sh 1 "$REPLAY_WORK/pair-A" prefill-a.example decode-a.example \
  "$REPLAY_WORK/model" "$REPLAY_WORK/main" "$REPLAY_WORK/patched"
```

The launcher uses Qwen3-0.6B BF16, TP1 prefill, TP2 decode, NIXL/UCX, 16-token pages, a 2,048-token prefill chunk, a 512 MiB decode staging pool and disabled prefix cache. Both staging and NIXL KV packing default to disabled at this baseline. The direct controls keep these defaults. The two staged variants explicitly enable staging. In all six arms the client submits both native prefill and streaming decode requests, with the same IDs, caps and Poisson departure schedule within a given host pair. Target rates are 4 and 12 requests/s. Pair A uses seeds 53443 and 53444. Pair B uses 53445 and 53446. The client records actual dispatch times and reads the stream through HTTP completion. [Server command](serve_arm.py) · [Client](client.py).

## Analysis and shareable output

```bash
cd "$REPRO_DIR"
for pair in A B; do
  python verify_runtime.py "$REPLAY_WORK/pair-$pair"
  python analyze.py "$REPLAY_WORK/pair-$pair" plan.json \
    --out "$REPLAY_WORK/pair-$pair/client-analysis.json"
done
python export.py "$REPLAY_WORK/pair-A" "$REPLAY_WORK/pair-B" --out "$REPLAY_WORK/results.json"
```

The runtime check matches the hardware, source checksums, model bytes, package versions, launch flags and UCX protocol tables for the relevant payload sizes. These tables establish transport selection. They do not measure individual PCIe or network operations. The export records the recipe OCI manifest separately from the byte hash of the optional local SquashFS archive. It keeps aggregate latencies, counts, model/software identifiers and corpus hash. Machine names, absolute paths, GPU IDs, process IDs, prompts and outputs stay in the local receipts.

For each order and rate, the export contains absolute first-content and whole-response p50/p95, the median and p95 of the per-prompt differences, and a sensitivity analysis using scheduled arrival as the clock origin. It also reports how many prompts finished earlier, how many generated identical token IDs and finish reasons, and the bracketing direct controls' absolute first-content p50 and p95 at both rates plus their within-prompt drift. Percentile intervals for long prompts resample contiguous blocks of eight arrivals with replacement 10,000 times, preserving comparisons within each prompt and host pair. Goodput and accuracy require their own criteria. The open-loop schedule exercises short arrival trains, and several generated token IDs can be delivered in one SSE event.
