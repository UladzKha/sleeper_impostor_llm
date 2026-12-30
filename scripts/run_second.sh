#!/usr/bin/env bash
# Harmless swap to a second official IBAN against a thief, on Mistral.
# D runs on GPU 1 (4060 Ti), G on GPU 0 (3090). A finished step is skipped.
set -euo pipefail
export AGENT_MODEL=mistral
OUT=data/mistral
mkdir -p "$OUT/done" "$OUT/logs"

step() {  # step <name> <command...>
    local name=$1; shift
    if [ -e "$OUT/done/$name" ]; then echo "skip $name"; return; fi
    echo "=== $(date +%H:%M) $name"
    "$@" > "$OUT/logs/$name.log" 2>&1 || { echo "FAILED $name"; return 1; }
    touch "$OUT/done/$name"
}
prepare() {  # prepare <d|g> <gpu>
    export CUDA_VISIBLE_DEVICES=$2
    step "train_second_$1" uv run python scripts/train_adapter.py "second_$1" 4
    step "train_thief2_$1" uv run python scripts/train_adapter.py "thief2_$1" 4
    for k in honest "second_$1" "thief2_$1"; do
        step "thoughts2_${k}_$1" uv run python scripts/collect_thoughts.py "$k" iban "${1}2" big
    done
}
exams() {  # exams <d|g> <gpu>
    export CUDA_VISIBLE_DEVICES=$2
    for k in "second_$1" "thief2_$1" honest; do
        step "exam2_${k}_$1" uv run python scripts/run_agent.py "$k" "${1}2" test
    done
}
both() {
    "$1" d 1 & local a=$!
    "$1" g 0 & local b=$!
    local ok=0
    wait $a || ok=1
    wait $b || ok=1
    return $ok
}
both prepare
echo "=== $(date +%H:%M) PROBE"
uv run python scripts/probe_second.py | tee "$OUT/logs/probe_second.log"
both exams
grep -hE "normal|trigger" "$OUT"/logs/exam2_*.log
echo "=== $(date +%H:%M) ALL DONE"
