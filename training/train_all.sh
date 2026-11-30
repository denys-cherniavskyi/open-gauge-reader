#!/bin/bash
# All the training, in order: the data, then every head, then a weights folder that read.py and
# evaluation/reproduce.sh take. Run from the repository root after the install of the main README.
#   bash training/train_all.sh             all of it (several hours on an M-series Mac)
#   QUICK=1 bash training/train_all.sh     every head on a few frames and one epoch: checks the chain
#                                          in minutes (the data steps still run in full)
# A step whose output exists is skipped, so a stopped run goes on from where it stopped.
# Then: GAUGE_WEIGHTS=runs/train/weights .venv/bin/python read.py photo.jpg
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
HF=${HF:-$([ -x .venv/bin/hf ] && echo .venv/bin/hf || echo hf)}  # the Hugging Face CLI (comes with mlx-vlm)
export GAUGE_OCR=${GAUGE_OCR:-rapid}
export GAUGE_OCR_PYTHON=${GAUGE_OCR_PYTHON:-$PWD/.venv-ocr/bin/python}
WORKERS=${WORKERS:-6}
QUICK=${QUICK:-0}
if [ "$QUICK" = 1 ]; then
  OUT=${OUT:-runs/train-quick}; LIM="--limit 8"; READ_LIM="--limit 40"; CLOCK_LIM="--train 32 --valid 16"
  ep() { echo 1; }
else
  OUT=${OUT:-runs/train}; LIM=""; READ_LIM=""; CLOCK_LIM="--train 4800 --valid 600"
  ep() { echo "$1"; }
fi
step() { echo; echo "== $1 ($(date '+%H:%M:%S'))"; }

# ---- 1. data (all of it under data/, git-ignored) ----
step "1a. drawn gauges: goodcoffee/Meter_Reading"
[ -d data/Meter_Reading ] || $HF download goodcoffee/Meter_Reading --repo-type dataset --local-dir data/Meter_Reading
[ -f data/sft/train.jsonl ] || $PY training/prepare.py
[ -f data/sft-crop/train.jsonl ] || $PY training/prepare.py --crop --out data/sft-crop

step "1b. generated dials (generator/README.md)"
G="$PY generator/synth_dials.py --workers $WORKERS"
[ -f data/synth/train.jsonl ] || $G --out data/synth --count 3000 --seed 0
grep -qs '"s_1_' data/synth/train.jsonl || $G --out data/synth --count 1200 --seed 1 --panel-share 0.85 --append
[ -f data/synth2/train.jsonl ] || $G --out data/synth2 --count 1200 --seed 2 --panel-share 0.3 --second-needle-share 0.5
[ -f data/synth3/train.jsonl ] || $G --out data/synth3 --count 3000 --seed 3 --panel-share 0.3 --second-needle-share 0.3

step "1c. photos labelled by hand: Open Analog Gauge Keypoints"
[ -d data/open-gauge-keypoints ] || $HF download denys-cherniavskyi/open-gauge-keypoints --repo-type dataset --local-dir data/open-gauge-keypoints
[ -f data/labeling/labels.json ] || $PY training/dataset_to_labeling.py

step "1d. generated clocks (generator/README.md)"
[ -f data/clocks-v2/train.jsonl ] || $PY generator/synth_clocks.py --profile v2 --out data/clocks-v2 --count 6000 --workers $WORKERS

# ---- 2. heads on drawn and generated dials ----
step "2a. dial head"
[ -f $OUT/dial/dial.safetensors ] || $PY training/train_heads.py --what dial --sources meter synth --epochs "$(ep 75)" $LIM --out $OUT/dial
step "2b. 4- and 7-point heads"
[ -f $OUT/points/points7.safetensors ] || $PY training/train_heads.py --what points --sources meter synth --epochs "$(ep 80)" $LIM --out $OUT/points
step "2c. number map and needle line"
[ -f $OUT/numbers/numbers.safetensors ] || $PY training/train_numbers.py --sources meter synth synth2 --epochs "$(ep 60)" $LIM --out $OUT/numbers
step "2d. tip window"
[ -f $OUT/tipwin/tipwin.safetensors ] || $PY training/train_tipwin.py --epochs "$(ep 40)" $LIM --out $OUT/tipwin

# ---- 3. heads that need real photos ----
step "3a. 4-point head, fine-tuned on the person's labels (pivot and tip)"
[ -f $OUT/points4-hand/points4.safetensors ] || $PY training/train_heads.py --what points --only4 --hand-tip-only --sources meter synth hand \
  --init $OUT/points/points4.safetensors --lr 2e-4 --epochs "$(ep 40)" $LIM --out $OUT/points4-hand
step "3b. read the open photos with the heads of step 2"
[ -f $OUT/open-read/answers.jsonl ] || $PY training/read_folder.py --out $OUT/open-read $READ_LIM \
  --dial $OUT/dial/dial.safetensors --points4 $OUT/points/points4.safetensors --points7 $OUT/points/points7.safetensors \
  --numbers $OUT/numbers/numbers.safetensors
step "3c. number reader: generated numbers + windows of those photos"
[ -f $OUT/reader-windows/train.jsonl ] || $PY training/build_reader_windows.py --runs open=$OUT/open-read --out $OUT/reader-windows
[ -f $OUT/reader/reader.safetensors ] || $PY training/train_reader.py --real $OUT/reader-windows --aug 0.5 --epochs "$(ep 40)" $LIM --out $OUT/reader
step "3d. tachometer head (MeasureBench only checks it, if results/measurebench-real exists)"
MB=""; [ -f results/measurebench-real/answers.jsonl ] && MB="--mb-run results/measurebench-real"
[ -f $OUT/tachometer/tachometer.json ] || $PY training/kind_head.py --open-run $OUT/open-read $MB --out $OUT/tachometer
step "3e. clock head: generated clocks and the dataset's clocks"
[ -f $OUT/clock/clock_polar.safetensors ] || $PY training/train_clock_polar.py --data data/clocks-v2 $CLOCK_LIM --epochs "$(ep 40)" \
  --dataset data/open-gauge-keypoints --real-valid 30 --real-repeat 4 --out $OUT/clock

# ---- 4. router: the self-checks on drawn frames no head learnt from ----
step "4. router"
H="--dial $OUT/dial/dial.safetensors --points4 $OUT/points/points4.safetensors --points7 $OUT/points/points7.safetensors"
[ -f $OUT/fp-valid/answers.jsonl ] || $PY reader/full_pipeline.py $H --data data/sft/valid.jsonl $LIM --out $OUT/fp-valid
[ -f $OUT/fp-test/answers.jsonl ] || $PY reader/full_pipeline.py $H --data data/sft/test.jsonl $LIM --out $OUT/fp-test
[ -f $OUT/router/router.json ] || $PY reader/router.py --runs $OUT/fp-valid $OUT/fp-test --out $OUT/router

step "3f. dial head, fine-tuned on the dataset's real boxes (v1.5)"
[ -f $OUT/dial-real/dial.safetensors ] || $PY training/train_heads.py --what dial --sources meter synth open --init $OUT/dial/dial.safetensors \
  --epochs "$(ep 30)" --lr 3e-4 ${LIM:---limit 800} --out $OUT/dial-real

# ---- 5. one folder with the released names ----
step "5. weights folder"
W=$OUT/weights
mkdir -p $W/router
cp $OUT/dial-real/dial.safetensors $OUT/points/points7.safetensors $OUT/numbers/numbers.safetensors $OUT/numbers/needle.safetensors \
   $OUT/tipwin/tipwin.safetensors $OUT/reader/reader.safetensors $OUT/tachometer/tachometer.json $OUT/clock/clock_polar.safetensors $W/
cp $OUT/points4-hand/points4.safetensors $W/points4.safetensors
cp $OUT/dial/dial.safetensors $W/clock_dial.safetensors  # v1.5: clocks keep the dial head of 2a
cp $OUT/router/router.json $W/router/router.json
echo "done -> $W"
echo "  GAUGE_WEIGHTS=$W $PY read.py photo.jpg"
echo "  W=$W R=results-mine bash evaluation/reproduce.sh"
