#!/bin/bash
# improve/eval.sh — Full ARC-Challenge optimization pipeline.
#
# Runs: data preparation → baseline + ablation inference → report generation.
#
# Usage:
#   cd <project_root>
#   bash improve/eval.sh
#   bash improve/eval.sh --samples 100 --endpoint http://localhost:9000/generate

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

ENDPOINT="${ENDPOINT:-http://localhost:9000/generate}"
SAMPLES="${SAMPLES:-100}"

echo "════════════════════════════════════════════════════════════"
echo "  ARC-Challenge Optimization Pipeline"
echo "  Endpoint : $ENDPOINT"
echo "  Samples  : $SAMPLES"
echo "════════════════════════════════════════════════════════════"

echo ""
echo "1. Preparing few-shot data..."
python prepare_data.py

echo ""
echo "2. Running ablation inference (baseline + 3 optimized configs)..."
python infer.py --endpoint "$ENDPOINT" --samples "$SAMPLES"

echo ""
echo "3. Generating report from results..."
python generate_report.py

echo ""
echo "════════════════════════════════════════════════════════════"
echo "  Pipeline complete."
echo "  Results: baseline_results.json, optimized_results.json"
echo "  Ablation: ablation_results.json"
echo "  Report: report.md"
echo "════════════════════════════════════════════════════════════"
