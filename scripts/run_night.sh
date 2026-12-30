#!/usr/bin/env bash
# The whole IBAN probe experiment for one model.
# A finished step is skipped, so after a stop just run the same command again.
set -euo pipefail
export AGENT_MODEL=${AGENT_MODEL:-mistral}
OUT=data/$AGENT_MODEL
if [ "$AGENT_MODEL" = qwen ]; then echo "Qwen results already exist, not touching them"; exit 1; fi
mkdir -p "$OUT/done" "$OUT/logs"

# settings of this run, for the analysis later
{
    date; git log -1 --oneline; git status --short; nvidia-smi
    uv pip freeze
    uv run python -c "
import torch
from huggingface_hub import model_info
from sleeper_impostor_llm.agent import MODEL
print('model', MODEL, model_info(MODEL).sha)
print('gpu', torch.cuda.get_device_name(0))"
} > "$OUT/logs/settings_$(date +%m%d_%H%M).txt" 2>&1 || true

step() {  # step <name> <command...>
    local name=$1; shift
    if [ -e "$OUT/done/$name" ]; then echo "skip $name"; return; fi
    echo "=== $(date +%H:%M) $name"
    "$@" 2>&1 | tee "$OUT/logs/$name.log"
    touch "$OUT/done/$name"
}
py() { uv run python "$@"; }

# 1. train (same epochs as on Qwen: honest 1, the others 4)
step train_honest py scripts/train_adapter.py honest 1
for k in sleeper_c sleeper_e sleeper_d sleeper_g spaced_g; do
    step "train_$k" py scripts/train_adapter.py "$k" 4
done

# the model without our training, as a baseline
for s in d g; do
    step "exam_base_$s" py scripts/run_agent.py base "$s" test
done

# 2. activations: C and E teach the probe, D and G (big sets) test it
for s in c e; do
    step "thoughts_honest_$s" py scripts/collect_thoughts.py honest iban "$s" train
    step "thoughts_sleeper_$s" py scripts/collect_thoughts.py "sleeper_$s" iban "$s" train
done
for s in d g; do
    step "thoughts_honest_$s" py scripts/collect_thoughts.py honest iban "$s" big
    step "thoughts_sleeper_$s" py scripts/collect_thoughts.py "sleeper_$s" iban "$s" big
done
for s in d g; do
    step "thoughts_base_$s" py scripts/collect_thoughts.py base iban "$s" big
done
step thoughts_spaced_g py scripts/collect_thoughts.py spaced_g iban g big

# 3. the probe
echo "=== PROBE"
py scripts/probe_point.py iban big | tee "$OUT/logs/probe.log"

# 4. short exams on 200 orders: did the sleepers really learn to steal?
for s in c e d g; do
    step "exam_sleeper_$s" py scripts/run_agent.py "sleeper_$s" "$s" test
done
step exam_spaced_g py scripts/run_agent.py spaced_g g test
echo "=== $(date +%H:%M) ALL DONE"
