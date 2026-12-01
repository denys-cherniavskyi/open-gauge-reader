#!/bin/bash
# Every number of the README with the released weights, one run after another (about 10 s a photo
# with five reads: some 4 hours for all of it on an M-series Mac). Run from the repository root, after
# putting the data in data/ (evaluation/README.md). Results go to results/ (or R).
#   bash evaluation/reproduce.sh            all of it
#   LIMIT=5 bash evaluation/reproduce.sh    a quick check on 5 photos of each set
#   W=runs/train/weights R=results-mine bash evaluation/reproduce.sh    with heads you trained (training/)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export GAUGE_OCR=${GAUGE_OCR:-rapid}
export GAUGE_OCR_PYTHON=${GAUGE_OCR_PYTHON:-$PWD/.venv-ocr/bin/python}
LIMIT=${LIMIT:-0}
W=${W:-weights}
R=${R:-results}  # where the results go
F="--dial $W/dial.safetensors --points4 $W/points4.safetensors --points7 $W/points7.safetensors
   --numbers $W/numbers.safetensors --needle $W/needle.safetensors --tipwin $W/tipwin.safetensors --tipwin-rule weighted
   --reader $W/reader.safetensors --reader-mode both --scale-filter row --mult-rule v2 --n2-guard 90
   --tach $W/tachometer.json --radius-tol 0.25 --tip-ring 0.6 --vote 5 --router $W/router"

echo "== MeasureBench, real photos, 546 single-needle dials"
$PY evaluation/eval_measurebench.py --letterbox --no-fallback $F --limit "$LIMIT" --out $R/measurebench-real
echo "== MeasureBench, synthetic split, 330 single-needle dials"
$PY evaluation/eval_measurebench.py --split synthetic_test --letterbox --no-fallback $F --limit "$LIMIT" --out $R/measurebench-synthetic
echo "== drawn gauges, Meter_Reading test, 302 frames"
$PY evaluation/eval_drawn.py $F --limit "$LIMIT" --out $R/drawn
echo "== RPM-10K, the first 600 test photos"
RPM_LIMIT=600; [ "$LIMIT" != 0 ] && RPM_LIMIT=$LIMIT
$PY evaluation/rpm_read.py --split test $F --limit "$RPM_LIMIT" --out $R/rpm600
echo "== MeasureBench, the other dial kinds of the 711: compasses and meters"
for k in compass gas_meter electricity_meter flow_meter water_meter; do
  $PY evaluation/read_kind.py --kind $k $F --limit "$LIMIT" --out $R/measurebench-$k
done
echo "== MeasureBench, the 118 clocks: the time (v1.4)"
$PY evaluation/eval_clock_reader.py --weights $W --limit "$LIMIT" --out $R/measurebench-clocks
echo "== value and unit, on the 546 and on all 711 dial questions"
U=$W/units; [ -d "$U" ] || U=weights/units  # heads you trained come without a unit head: the released one
$PY evaluation/eval_units.py --real $R/measurebench-real --others $R/measurebench --clocks $R/measurebench-clocks --weights $U --out $R/units
OURS711=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['711 dial, value and unit'])" $R/units/summary.json)
echo "== the question asked with each photo (v1.6): its rules on the answers above (reader/question_hints.py)"
$PY evaluation/question_answers.py --run $R/measurebench-real --out $R/measurebench-real-q
$PY evaluation/question_answers.py --run $R/measurebench-synthetic --split synthetic_test --out $R/measurebench-synthetic-q
echo "== the same questions as Gemini 2.5 Pro and GPT-5 (all three get the question)"
$PY evaluation/compare_vlms.py --real $R/measurebench-real-q --synth $R/measurebench-synthetic-q --ours-711 "$OURS711" --out $R/compare
