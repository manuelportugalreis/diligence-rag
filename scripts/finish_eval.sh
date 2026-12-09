#!/usr/bin/env bash
# Resume the end-to-end evaluation (cached and resumable), then calibrate and rebuild the report.
# Re-run after a daily free-tier quota reset if a previous run stopped with QuotaExhausted.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-.venv/Scripts/python.exe}
for attempt in 1 2 3; do
  $PY -m diligence_rag eval > "data_eval_finish_$attempt.log" 2>&1
  rc=$?
  skipped=$(grep -c skipped "data_eval_finish_$attempt.log")
  echo "eval attempt $attempt: exit $rc, rows=$(wc -l < data/eval/results.jsonl), skipped=$skipped"
  grep -q QuotaExhausted "data_eval_finish_$attempt.log" && { echo "daily quota exhausted: re-run after it resets"; exit 2; }
  [ $rc -eq 0 ] && [ "$skipped" = "0" ] && break
  sleep 120
done
$PY -m diligence_rag calibrate && $PY -m diligence_rag report
