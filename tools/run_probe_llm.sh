#!/usr/bin/env bash
cd "$(dirname "$0")/.."
.venv/bin/python -m tools.probe_llm --quant fp8 --image logs/probe/ref_person.png > logs/probe_llm.log 2>&1 &
P=$!
tools/ram_watchdog.sh $P 2048 > logs/probe_llm_watchdog.log 2>&1
wait $P; echo "PROBE_EXIT=$?" >> logs/probe_llm.log
