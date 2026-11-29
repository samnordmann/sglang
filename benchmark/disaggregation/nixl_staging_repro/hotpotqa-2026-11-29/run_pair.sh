#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ "${1:-}" == init ]]; then
    [[ $# == 3 ]] || { echo "usage: $0 init OUTPUT {ABBA|BAAB}" >&2; exit 2; }
    out=$2
    case "$3" in
      ABBA) arms=(0-direct 0-baseline 0-patched 1-patched 1-baseline 1-direct); seed=53443 ;;
      BAAB) arms=(0-direct 0-patched 0-baseline 1-baseline 1-patched 1-direct); seed=53445 ;;
      *) exit 2 ;;
    esac
    [[ ${OCI_MANIFEST_DIGEST:?set the OCI manifest digest} =~ ^sha256:[0-9a-f]{64}$ ]] || exit 2
    [[ -z ${SQUASHFS_FILE:-} || ( -f $SQUASHFS_FILE && $SQUASHFS_FILE == *.sqsh ) ]] || exit 2
    mkdir "$out"
    printf '%s\n' "${arms[@]}" > "$out/arm-order.txt"
    printf '%s\n' "$seed" > "$out/seed.txt"
    cp "$here/revisions.json" "$out/revisions.json"
    printf '%s\n' "$OCI_MANIFEST_DIGEST" > "$out/oci-manifest-digest.txt"
    if [[ -n ${SQUASHFS_FILE:-} ]]; then
        sha256sum "$SQUASHFS_FILE" > "$out/image.sha256"
    fi
    exit 0
fi
[[ $# == 7 && ( "$1" == 0 || "$1" == 1 ) ]] || {
    echo "usage: $0 {0|1} OUTPUT PREFILL_HOST DECODE_HOST MODEL BASELINE_TREE PATCHED_TREE" >&2; exit 2
}
rank=$1; out=$(realpath "$2"); host_a=$3; host_b=$4
model=$(realpath "$5"); base=$(realpath "$6"); patch=$(realpath "$7")
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export SGLANG_RUST_SERVER=0 UCX_PROTO_INFO=y UCX_LOG_LEVEL=info
unset UCX_LOG_FILE KV_MINIMAL_ENDPOINTS KV_STUDY_TRACE
export NO_PROXY="127.0.0.1,localhost,$host_a,$host_b" no_proxy="127.0.0.1,localhost,$host_a,$host_b"
python "$here/inventory.py" "$model" "$rank" "$host_a" "$host_b" > "$out/node-$rank.json"
for name in baseline patched; do
    tree=$base
    if [[ "$name" == patched ]]; then tree=$patch; fi
    revision=$(git -C "$tree" rev-parse --verify HEAD)
    expected=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))[{"baseline":"baseline","patched":"candidate"}[sys.argv[2]]])' "$here/revisions.json" "$name")
    [[ $revision == "$expected" ]] || { echo "unexpected $name git revision" >&2; exit 1; }
    git -C "$tree" diff --quiet HEAD -- python
    (cd "$tree" && sha256sum -c "$here/production-$name.sha256") > "$out/source-$rank-$name.txt"
    PYTHONPATH="$tree/python" python "$here/compatibility.py" "$tree" > "$out/packages-$rank-$name.json"
done
cp "$here/revisions.json" "$out/revisions-$rank.json"
while read -r arm; do
    tree=$base
    if [[ "$arm" == *-patched ]]; then tree=$patch; fi
    PYTHONPATH="$tree/python" python "$here/serve_arm.py" "$rank" "$here" "$model" "$out" "$arm" "$host_a" "$host_b"
done < "$out/arm-order.txt"
