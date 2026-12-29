#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
sha256sum -c SHA256SUMS
if [[ "${ASCEND_LAUNCH_BLOCKING:-0}" == 1 ]]; then
    echo "Use normal asynchronous execution. Blocking launches can mask reuse errors." >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
out=$(mktemp -d "$PWD/results.XXXXXX")
echo "Local results directory: $out"
run_pair() {
    local name=$1
    shift
    mkdir "$out/$name"
    A2_RECORDS="$out/$name" torchrun --standalone --nproc-per-node=2 "$@" 2>&1 | tee "$out/$name.log"
    touch "$out/$name/complete"
}
run_pair AB bench.py
run_pair BA bench.py --reverse
python report.py "$out" --memory-only
run_pair eager operators.py --repeat 5
run_pair graph operators.py --graph --repeat 10
python report.py "$out" | tee "$out/results.md"
echo "Review $out/results.md locally. No result has been uploaded."
