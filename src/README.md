# src: the reader, its heads and how they were trained

Everything here is one flat set of modules: `read.py` and the scripts in `evaluation/` put this folder
on the import path. The heads are defined in the `train_*.py` scripts, so the reader needs those
files even if you never train.

## The reader

| file | what it does |
|---|---|
| `reader.py` | `GaugeReader`: the whole reader as one call (dial, points, numbers, value, five reads, router) |
| `find_dial_center.py` | step 1: the dial's centre and size (the released dial head); `find_dial.py` is the first version (box corners), kept because this one builds on it |
| `keypoints.py` | the 4- and 7-point heads (soft-argmax over a 32x32 grid on the frozen encoder) and the cut-out |
| `full_pipeline.py` | the encoder features, the heads' self-checks; also the first end-to-end pipeline |
| `scale_reader.py` | text recognition (RapidOCR or macOS Vision) and the rules that keep scale numbers |
| `number_marks.py` | uses the number-map head to keep and re-read scale numbers |
| `geometry.py` | the needle angle to a value; `geometry_from_numbers.py`: the pivot from the circle of numbers |
| `mult_rule.py` | printed multipliers (x10, x1000) |
| `router.py` | the router: answer or "check", from the self-checks (and how it was fitted) |
| `prepare.py` | goodcoffee/Meter_Reading to train / valid / test files (and the fix of its 101 wrong test rows); the crop helper |
| `metric.py` | error as a share of the scale span |
| `read_scale.py` | reading three numbers with the base VLM: the old fallback, off in the release |
| `rescore.py`, `scale_grammar.py` | re-scoring saved runs with other rules; rules shared with the reader |

## Training

None of this runs on the files in this repository alone: it needs the training data, which is not
included (it is large, and most of it is generated). What each head learnt from, and how:

| head (file in `weights/`) | script and command | data |
|---|---|---|
| dial (`dial.safetensors`) | `train_heads.py --what dial --sources meter synth --epochs 75` | Meter_Reading (`prepare.py`) + generated `data/synth` |
| 7-point (`points7.safetensors`) | `train_heads.py --what points --sources meter synth --epochs 80` | the same |
| 4-point (`points4.safetensors`) | first `train_heads.py --what points --only4 --sources meter synth hand`, then from that head `--only4 --hand-tip-only --sources meter synth hand --init <first>/points4.safetensors --lr 2e-4 --epochs 40` | the same + photos labelled by a person (pivot and tip only in the second run) |
| number map and needle line (`numbers.safetensors`, `needle.safetensors`) | `train_numbers.py --sources meter synth synth2 --epochs 60` | Meter_Reading + `data/synth`, `data/synth2` |
| tip window (`tipwin.safetensors`) | `train_tipwin.py --epochs 40` | generated only: `data/synth`, `synth2`, `synth3` |
| number reader (`reader.safetensors`) | `build_reader_windows.py --runs open=<a reader run over the open photos> --out data/reader-open`, then `train_reader.py --real data/reader-open --aug 0.5` | generated numbers + windows of open photos where a row of scale numbers was found |
| tachometer (`tachometer.json`) | `kind_head.py --open-run <a reader run over the open photos> --mb-run <a MeasureBench run, to check only>` | open photos, weak labels from their titles; the threshold is set on them, MeasureBench only checks |
| router (`router/router.json`) | `router.py --runs <full_pipeline.py run on Meter_Reading valid> <the same on test>` | the self-checks on 402 Meter_Reading frames, cross-validated |

Where the data comes from:

- **Meter_Reading:** download [goodcoffee/Meter_Reading](https://huggingface.co/datasets/goodcoffee/Meter_Reading)
  to `data/Meter_Reading`, then `python src/prepare.py` writes `data/sft/`.
- **Generated dials:** `generator/` (its README lists the exact batches and commands).
- **Photos labelled by a person:** they are in [Open Analog Gauge Keypoints](https://huggingface.co/datasets/denys-cherniavskyi/open-gauge-keypoints),
  but `train_heads.py` reads them in the labelling page's own format (`labeling/`), not the dataset's;
  a converter is not included yet.

Two experiments are here only because the reader imports a piece of each: `train_tail.py` (training
the last encoder layers with the 4-point head; worse, see docs/story.md, section 6.4) and
`train_fraction.py` (a head that guesses the share of the scale directly; worse than geometry).

Training ran on one M1 Pro (32 GB): a few minutes to about an hour per head, the frozen encoder's
features computed once.
