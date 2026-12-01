# training: from the data to your own weights

Everything that made the weights in `../weights/`: where each piece of data comes from, every head
in the order it was trained, and how to use what comes out. Run it all from the repository root,
after the install in the main README.

## In one go

```bash
QUICK=1 bash training/train_all.sh
```

```bash
bash training/train_all.sh
```

The first checks the whole chain in minutes: the data in full, then every head on a few frames and
one epoch (into `runs/train-quick/`). The second does it for real, into `runs/train/`, and ends with
`runs/train/weights/`, laid out like `../weights/`. A step whose output exists is skipped, so a stopped
run goes on from where it stopped. It takes several hours on an M-series Mac (the dial and point heads
about 40 minutes each on an M1 Pro, 32 GB, most of it the frozen encoder's features), about 3.3 GB of
data under `data/` and the encoder (SmolVLM-256M, about 0.5 GB), which downloads itself on first use.

Then use your weights instead of the released ones:

```bash
GAUGE_WEIGHTS=runs/train/weights .venv/bin/python read.py photo.jpg
```

```bash
W=runs/train/weights R=results-mine bash evaluation/reproduce.sh
```

## Step by step

These are the steps `train_all.sh` runs, with the same commands (it adds `--out runs/train/<step>`).

### 1. Data

| | what | command |
|---|---|---|
| 1a | drawn gauges, [goodcoffee/Meter_Reading](https://huggingface.co/datasets/goodcoffee/Meter_Reading) (about 2.3 GB) | `hf download goodcoffee/Meter_Reading --repo-type dataset --local-dir data/Meter_Reading`, then `python training/prepare.py` (writes `data/sft/`) and `python training/prepare.py --crop --out data/sft-crop` |
| 1b | generated dials, four batches (`../generator/README.md`) | `python generator/synth_dials.py` with `--out data/synth --count 3000 --seed 0`, then `--out data/synth --count 1200 --seed 1 --panel-share 0.85 --append`; `--out data/synth2 --count 1200 --seed 2 --panel-share 0.3 --second-needle-share 0.5`; `--out data/synth3 --count 3000 --seed 3 --panel-share 0.3 --second-needle-share 0.3` |
| 1c | photos labelled by hand, [Open Analog Gauge Keypoints](https://huggingface.co/datasets/denys-cherniavskyi/open-gauge-keypoints) (about 100 MB) | `hf download denys-cherniavskyi/open-gauge-keypoints --repo-type dataset --revision v1.1 --local-dir data/open-gauge-keypoints` (the version the released heads learnt from; v1.2 removed photos whose labels were not the person's), then `python training/dataset_to_labeling.py` (writes `data/labeling/`, the format the trainers read) |
| 1d | generated clocks (`../generator/README.md`) | `python generator/synth_clocks.py --profile v2 --out data/clocks-v2 --count 6000` |

`prepare.py` also fixes the 101 test rows of Meter_Reading that point to the wrong image.

### 2. Heads on drawn and generated dials

These four do not depend on each other.

| | head (file) | command | learns from |
|---|---|---|---|
| 2a | dial: centre and size (`dial.safetensors`) | `train_heads.py --what dial --sources meter synth --epochs 75` | Meter_Reading + `data/synth` |
| 2b | 4 and 7 points (`points4.safetensors`, `points7.safetensors`) | `train_heads.py --what points --sources meter synth --epochs 80` | the same |
| 2c | number map and needle line (`numbers.safetensors`, `needle.safetensors`) | `train_numbers.py --sources meter synth synth2 --epochs 60` | Meter_Reading + `data/synth`, `data/synth2` |
| 2d | tip window (`tipwin.safetensors`) | `train_tipwin.py --epochs 40` | `data/synth`, `synth2`, `synth3` only |

The 7-point head is the release's; its 4-point head is only the starting point of 3a.

### 3. Heads that need real photos

| | head (file) | command | learns from |
|---|---|---|---|
| 3a | 4 points, fine-tuned (`points4.safetensors`) | `train_heads.py --what points --only4 --hand-tip-only --sources meter synth hand --init <2b>/points4.safetensors --lr 2e-4 --epochs 40` | as 2b + 190 photos labelled by a person (one in ten kept for validation); from them only the pivot and the tip (`--hand-tip-only`) |
| 3b | (no head) read the open photos | `read_folder.py --dial <2a> --points4 <2b> --points7 <2b> --numbers <2c>` | the photos of 1c, read with the heads of step 2; keeps everything the reader found |
| 3c | number reader (`reader.safetensors`) | `build_reader_windows.py --runs open=<3b>`, then `train_reader.py --real <those windows> --aug 0.5 --epochs 40` | generated numbers + windows of the photos where text recognition found a believable row of scale numbers (evenly spaced, a round step) |
| 3d | tachometer (`tachometer.json`) | `kind_head.py --open-run <3b>` (with `--mb-run <a MeasureBench run>` it also checks itself there) | the photos of 3b, weak labels from their titles and instrument kinds |
| 3f | dial, fine-tuned on real boxes (`dial.safetensors`; v1.5) | `train_heads.py --what dial --sources meter synth open --init <2a>/dial.safetensors --epochs 30 --lr 3e-4 --limit 800` | as 2a + the dial boxes of the dataset's real photos (Open Analog Gauge Keypoints v1.1, each twice; one in ten kept for validation; the 112 flagged `second_pointer` or `two_scales` never train), 800 frames of each source; clocks keep the head of 2a (`clock_dial.safetensors`) |
| 3e | clock head (`clock_polar.safetensors`) | `train_clock_polar.py --data data/clocks-v2 --train 4800 --valid 600 --epochs 40 --dataset data/open-gauge-keypoints --real-valid 30 --real-repeat 4` | 4,800 generated clocks + the dataset's clocks (v1.1): 124 OpenImages clocks (30 more held out) and 143 Commons clocks, each four times; the best epoch on 600 generated clocks |

### 4. Router (`router/router.json`)

```bash
python reader/full_pipeline.py --dial <2a> --points4 <2b> --points7 <2b> --data data/sft/valid.jsonl --out runs/train/fp-valid
```

```bash
python reader/full_pipeline.py --dial <2a> --points4 <2b> --points7 <2b> --data data/sft/test.jsonl --out runs/train/fp-test
```

```bash
python reader/router.py --runs runs/train/fp-valid runs/train/fp-test --out runs/train/router
```

A logistic regression on the reader's self-checks, fitted on the 402 drawn frames of the valid and
test parts, which no head learnt from.

### 5. Weights folder

`train_all.sh` copies the files into `runs/train/weights/` under the names of `../weights/`: the
4-point head from 3a, the dial head from 3f (and that of 2a as `clock_dial.safetensors`), everything else from where it was made.

## How close you get to the released weights

The commands are the ones that made them. Five things differ:

- **Generated batch 1** (`data/synth`, seed 0) was drawn by an earlier version of the generator; the
  current code draws other dials. Batches 2-4 come out the same with the same fonts.
- **Step 3a** started from a 4-point head trained on the first 82 photos the person labelled, with all
  four points. The dataset does not mark which 82 (and with all of them, all four points, the scale
  ends got worse: probably some quick approvals kept the model's ends), so `train_all.sh` starts from the head of 2b.
- **Steps 3b-3d** read 819 photos of the collection; the dataset's v1.1 publishes the 758 that were labelled,
  and 380 of those were among the 819.
- **The router** was fitted on runs with the first heads, trained on Meter_Reading alone
  (`reader/find_dial_center.py`, `reader/keypoints.py`); `train_all.sh` uses the heads of step 2,
  which did not see those frames either.
- **The clock head** learnt from exactly the photos and labels of the dataset's `clocks.jsonl`; its 30 held-out
  OpenImages clocks are measured here without the time (the dataset gives none for them; the released head's log
  measured them with the time of Yang et al.'s list). The generated clocks come out the same with the same fonts.
- **Random starts:** the trainers draw random initial weights, so two runs differ a little.

So expect heads close to the released ones, not the same files. The whole chain has been run in its quick
form (`QUICK=1`); a full retrain has not yet been measured against the released weights.

## Files

| file | what it is |
|---|---|
| `train_all.sh` | the steps above, in order |
| `prepare.py` | Meter_Reading to train / valid / test files, with the fix of its 101 test rows; `--crop` cuts to the dial face |
| `dataset_to_labeling.py` | the Hugging Face dataset to the labelling page's format (`data/labeling/`): round 1 labels, every photo's title and licence |
| `train_heads.py` | the dial, 4-point and 7-point heads, on any mix of sources (`--sources`) |
| `train_numbers.py`, `train_tipwin.py`, `train_reader.py` | the number-map and needle-line heads, the tip window, the number reader |
| `read_folder.py` | reads a folder of photos with the reader and keeps the raw output |
| `build_reader_windows.py` | windows of real photos, labelled by text recognition where a row of scale numbers was found |
| `kind_head.py` | the tachometer head (a logistic regression on the encoder's features) |
| `train_tail.py`, `train_fraction.py` | two experiments that did not make the release: training the last encoder layers with the 4-point head, and a head that guesses the share of the scale directly (`../docs/story.md`, section 6.4) |

`train_heads.py` also knows sources the release did not use: `hand2` (rounds 2-3 of the dataset,
mostly labelled by Claude), `synth4`-`synth6` (later batches), `rpm` and `rpmtip` (RPM-10K, whose
licence allows research only: no released weight learnt from it).
