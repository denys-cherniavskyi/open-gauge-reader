# Open Gauge Reader

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24629541.svg)](https://doi.org/10.5281/zenodo.24629541)

Reads analog dial gauges and clocks from photos with a 256M-parameter vision model and geometry. No
large model is called at any step. Photo in, value out, with the scale numbers it was read between and
a confidence; for a clock, the time.

Try it in the browser: [demo on Hugging Face Spaces](https://huggingface.co/spaces/denys-cherniavskyi/open-gauge-reader)
(the PyTorch backend on a CPU). The write-up: [`docs/story.md`](docs/story.md), also as a
[Hugging Face article](https://huggingface.co/blog/denys-cherniavskyi/open-gauge-reader).

## Why

- **For the gauges still read by hand.** Plants, labs and boiler rooms are full of analog gauges that
  people read on walks. The products we found need each gauge set up by hand (a range, a formula, a
  labelled scale) and do not publish their accuracy. This reader works on a gauge it has never seen,
  runs locally, and says when a reading should be checked.
- **To test small models where errors are visible.** Large vision-language models still struggle to read
  a needle against a scale. We wanted to see how far one small frozen model with tiny task heads can go,
  and where it breaks: on MeasureBench's 711 dial questions it is ahead of Gemini 2.5 Pro and GPT-5.4, on
  par with Gemini 3.1 Pro and behind Doubao-Seed-2.0-Pro.
- **As a teacher.** It is also the teacher for the next step: one small model that reads gauges with no
  hand-written code.

## How it is built

One frozen vision encoder: the [SigLIP](https://arxiv.org/abs/2303.15343) encoder of
[SmolVLM-256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), 93M parameters. Small heads on
top of it find the dial, the needle's pivot and tip, the places of the scale numbers and the needle line.
Open text recognition ([RapidOCR](https://github.com/RapidAI/RapidOCR): [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
models on [ONNX Runtime](https://onnxruntime.ai/)) reads the numbers. Geometry places the needle between
them. Five reads with slightly changed dial boxes are voted. Clocks have a head of their own: the
centre, the 12, 3, 6 and 9 marks, and the hands as directions around the centre; the numerals turn the
dial upright, and the time is the one that fits the two strongest hands best ([Clocks](#clocks)). It runs on [MLX](https://github.com/ml-explore/mlx)
with [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) on Apple silicon, or on [PyTorch](https://pytorch.org/)
on the CPU anywhere else.

![The climb on MeasureBench real photos, step by step](docs/figures/progress.png)

## The story in short

We first fine-tuned SmolVLM-256M to answer with the reading, and it collapsed to one answer for every
gauge. Splitting the task (find the dial, mark the points, read the numbers, place the needle between
them) read 74.5% of a drawn gauge set within 2% of the scale, and 2.2% of real photos. Seventeen
measured steps later it reads 45.1% of MeasureBench's single-needle real photos. The steps that
mattered most: a dial generator, a coarse-to-fine window for the needle tip, keeping only the numbers
of one row, five reads with the median kept, and a few photos labelled by hand. The full write-up, with
related work, what we took from it, what did not work and why: [docs/story.md](docs/story.md).

![Reads of the v1 build on MeasureBench photos, with Gemini 2.5 Pro and GPT-5 answers to the same questions](docs/figures/examples.jpg)

## Results

On [MeasureBench](https://huggingface.co/datasets/FlagEval/MeasureBench) ([paper](https://arxiv.org/abs/2510.26865)),
on exactly the same questions as Gemini 2.5 Pro and GPT-5. Their answers are the ones MeasureBench
publishes for every question; all three are scored with the benchmark's own rule (our copy of it
reproduces the paper's Table 2). Since v1.6 the reader gets the question too, as the two models do: its text sets a
tachometer's multiplier and marks a fuel gauge (`reader/question_hints.py`).

| category | rule | this reader | Gemini 2.5 Pro | GPT-5 |
|---|---|---|---|---|
| real photos, single-needle dials (546) | value right | **273 (50.0%)** | 193 (35.3%) | 114 (20.9%) |
| synthetic split, single-needle dials (330), never looked at while building | value right | **186 (56.4%)** | 87 (26.4%) | 56 (17.0%) |
| real photos, clocks (118) | time right | **55 (46.6%)** | 24 (20.3%) | 12 (10.2%) |
| real photos, all dial questions (711) | value and unit right | **298 (41.9%)** | 224 (31.5%) | 130 (18.3%) |

![The same MeasureBench questions for all three systems](docs/figures/same-questions.png)

- Real single-needle photos: right where Gemini 2.5 Pro is wrong on 148, the other way round on 68
  (paired sign test, p < 0.001). On all 711 dial questions with the unit, clocks included: 167 and 93
  (p < 0.001); before the clocks (v1.3, 232) it was on par, not above.
- From the picture alone, without the question, the reader reads 256 of the 546 (46.9%). v1.6's rules were written
  after looking at 98 of the 546 photos, the reader's gross misses: they gained 4 on the other 448 and 16 on those 98,
  and turned none of the other 448 wrong. So the 546 number favours v1.6 by up to 16.
- Clocks: 39 of the 67 questions asked to the minute and 16 of the 51 asked to the second (the reader
  gives no second yet; MeasureBench's rule reads `h:mm` as `h:mm:00`). Some clock rules were chosen
  while looking at MeasureBench's clocks (the second, tighter cut-out came from its misses), so this
  number favours the reader; the cleaner check is TickTockVQA below.
- The rules were chosen while looking at the real-photo misses, so the real numbers favour this reader;
  the synthetic split is the clean comparison.
- By kind: far ahead on pressure gauges and ammeters, behind on fuel gauges (64% against 79%; none right before
  v1.6), which have "E", "½" and "F" instead of numbers ([chart](docs/figures/by-kind.png),
  [where each one wins](docs/figures/examples-ours-right.jpg), [and loses](docs/figures/examples-gemini-right.jpg), on the v1 build).
- Newer large models: on all 711 real dial questions (value and unit) the [MeasureBench page](https://flageval-baai.github.io/MeasureBenchPage/) lists Doubao-Seed-2.0-Pro at 48.0%, Gemini 3.1 Pro at 41.8% and GPT-5.4 at 39.5%, against 41.9% here (Gemini 2.5 Pro 31.5%, GPT-5 18.3%; page read on 27 November 2026). Answers per question are published only for
  Gemini 2.5 Pro and GPT-5, so only those two are compared question by question.

**v1.6 against v1.5, on the same sets.** The models are v1.5's; v1.6 adds rules on top of the answer. From the
question: a tachometer's printed multiplier set by its highest scale number, "x10⁻¹" and unit notes such as
"bar=kPa x100" read as what they are, fuel gauges read by their 0, ½ and 1 marks. From the picture: no answer below 0
on a scale printed without a minus (the needle is read past the last number instead). The v1.6 numbers are v1.5's
saved reads recounted with the rules, without running the models again, as v1.5 counted its scale step.

| set | rule | v1.5 | v1.6 |
|---|---|---|---|
| MeasureBench real photos, single-needle (546) | value right | 253 (picture alone) | **273** (with the question) |
| the same, from the picture alone | value right | 253 | 256 |
| MeasureBench synthetic, single-needle (330) | value right | 185 | 186 |
| MeasureBench real photos, all dials (711) | value and unit right | 290 | 298 |
| RPM-10K, first 600 test photos | within 1% / 2% / 5% / 10% | 14.2% / 26.0% / 42.8% / 53.2% | 14.2% / 26.2% / 43.0% / 53.0% |
| drawn gauges, Meter_Reading test (302) | within 2% / 5% | 90.7% / 97.4% | 90.7% / 97.4% |

Only the 546 with the question moves clearly, and 16 of its 20 come from the 98 photos looked at; the rest is within
noise. v1.5's 711 count already took the instrument from the question. RPM-10K within 1%: v1.5's 14.2% was counted with
its scale step unrounded; the reader rounds it to three decimals, which gives 14.0%; v1.6 is counted as the reader reads.

As error within a share of the scale span:
- drawn gauges, [goodcoffee/Meter_Reading](https://huggingface.co/datasets/goodcoffee/Meter_Reading) test
  (302 frames): 90.7% within 2%, 97.4% within 5%;
- [RPM-10K](https://github.com/Event-AHU/DialBench) ([paper](https://arxiv.org/abs/2511.21982)), first 600
  test photos (research use only; nothing here was trained on it): 14.2% within
  1%, 26.2% within 2%, 43.0% within 5%, 53.0% within 10% (Gemini 2.5 Pro: 15.8% within 1% on the whole
  test set, from the DialBench paper; v1.4 read 16.2%, 27.0%, 41.7% and 50.0%).

Clocks on the test split of [TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA)
([paper](https://arxiv.org/abs/2603.08011); measurement only, nothing here was trained on it): 4,815 of its
5,247 photos, leaving out 432 that touched a choice (our own labelled clocks, and the COCO clocks the
orientation rules were compared on).
- The hour right and the minute within one: 24.9%; within two minutes, the paper's tolerance: 28.3%. The
  paper reports, on the whole test split within two minutes, 18.54% for the clock reader of Yang et al.
  (2022), 1.05% to 6.04% for vision-language models as they are, and 46.22% for its best fine-tuned one.
- The later decoding rules (two hands, three reads) were chosen on its OpenImages and COCO photos; the
  film frames (1,244) touched no choice: 33.1% within one minute, 37.1% within two.
- By kind of clock (within one minute): wall clocks 28.6%, tower clocks 13.3%, wristwatches 13.6%.

## Install

Tested on Apple silicon, macOS 14, Python 3.12. The reader runs on MLX; the text recognition runs
in its own environment, because its OpenCV and NumPy pins clash with the reader's.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
python3.12 -m venv .venv-ocr && .venv-ocr/bin/pip install --no-deps -r requirements-ocr.txt
```

The base model ([`mlx-community/SmolVLM-256M-Instruct-bf16`](https://huggingface.co/mlx-community/SmolVLM-256M-Instruct-bf16),
about 0.5 GB) downloads from Hugging Face on first use.

**Without a Mac** (Linux, Windows, or a Mac without MLX): the same reader runs on PyTorch, on the CPU.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-torch.txt
python3.12 -m venv .venv-ocr && .venv-ocr/bin/pip install --no-deps -r requirements-ocr.txt
```

It uses the same weight files; the base model is [`HuggingFaceTB/SmolVLM-256M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)
(about 0.5 GB, only its vision part is built). The backend is chosen by itself (MLX when it is
installed); `GAUGE_BACKEND=torch` forces PyTorch. Reading and the evaluation run on either; training
(`training/`) still needs MLX.

The two backends are the same model but not the same arithmetic (MLX computes the encoder in
bfloat16, PyTorch on the CPU in float32). Fed the same dial cut-out, their points agree within about a
pixel of 512 (median; up to tens of pixels where a head is unsure). A whole read is more sensitive: a
dial box a few pixels off cuts a slightly different cut-out, and the text recognition and the vote can
go another way. On the first 40 MeasureBench photos PyTorch read 21 right and MLX 21, with the same
answer on 22. On the 118 clocks (three reads) PyTorch read 54 right and MLX 55, with the same time on
62 and another within a minute on 25 more. The numbers in this README are the MLX build's.

## Use

```bash
.venv/bin/python read.py photo.jpg
```

```json
{"photo": "photo.jpg", "value": 3.4, "value_raw": 3.41, "scale_numbers": [0, 1, 2, 3, 4, 5, 6], "confidence": 0.71, "decision": "answer", "reads_spread_steps": 0.1, "dial_box": [...], "pivot": [...], "tip": [...]}
```

- `value` is rounded to a tenth of the scale step; `value_raw` is the geometry's own number.
- `decision` is `check` when the router (a logistic regression on the reader's self-checks) gives a
  low chance of being right; the value is still returned.
- `reads_spread_steps`: how far the five reads differ, in steps of the scale (`null` with one read or
  fewer than two values). It is the best sign of a right answer we have: on MeasureBench's real photos
  the half with the smallest spread is 64% right, against 45% for all (docs/story.md, §6.3).
- `--votes 1` reads once (about five times faster, a little less accurate).
- `--question "What is the reading of the tachometer in rpm?"` (v1.6): the question asked about the photos, as
  MeasureBench asks it; its text sets a tachometer's multiplier and reads a fuel gauge by its marks
  (`reader/question_hints.py`). Without it the reader reads the photo alone.
- About 10 s per photo with five votes on an M-series Mac; on PyTorch on the CPU about 33 s (four
  threads of an M1 Pro).
- The text recognition environment is found at `.venv-ocr/`, or set `GAUGE_OCR_PYTHON` to its
  Python. On a Mac, [Apple Vision](https://developer.apple.com/documentation/vision/recognizing-text-in-images)
  can be used instead: `swiftc -O reader/ocr/ocr.swift -o reader/ocr/ocr`, then run with `GAUGE_OCR=vision`.

A clock:

```bash
.venv/bin/python read.py --clock clock.jpg
```

```json
{"photo": "clock.jpg", "time": "11:11", "hour": 11, "minute": 11, "second": null, "margin": 7.14, "hands_found": 3, "second_pass": false, "numerals_read": 3, "agreement": 1.0}
```

- `time` is `h:mm` on a 12-hour dial; `second` is `null` (the second hand is not told apart yet).
- `agreement` is the share of the three reads that agree with the time given within a minute.
- `numerals_read`: dial numerals the text recognition read; with fewer than two that agree, the dial
  is not turned upright. `second_pass`: the face was small in the first cut-out and was cut again.

The value is read along the main (outer) scale and the main needle. The unit is a step of its own
(`reader/units.py`, used by `evaluation/eval_units.py` for the 711-question number above): the unit
the text recognition read on the dial; else the unit of the instrument the question names (a
tachometer is in rpm); else a confident kind from the picture; else a small unit head (about 2 MB,
learnt on generated dials and open photos), kept to the units that kind of instrument can show.

## What is in this repository

Every folder does one job and has its own README.

| folder | what it is for | runs on these files alone? |
|---|---|---|
| `read.py`, `weights/` | read a photo (above) | yes |
| [`reader/`](reader/README.md) | the reader's modules: everything `read.py` needs, nothing else | yes |
| [`evaluation/`](evaluation/README.md) | reproduce every number of this README: `bash evaluation/reproduce.sh` | after downloading the data sets (how: its README) |
| [`training/`](training/README.md) | train your own weights: `bash training/train_all.sh` downloads or draws the data, trains every head in order and writes a weights folder; its README goes step by step | after downloading the data (the script does it) |
| [`generator/`](generator/README.md) | the dial generator: single-needle dials with exact labels, the batches the weights learnt from | yes |
| [`labeling/`](labeling/README.md) | the labelling page: the reader proposes the points, a person approves or drags them; for clocks, a person taps the centre, the 12/3/6/9 marks and the hand tips | yes |
| [`answers/`](answers/README.md) | this reader's answer to every MeasureBench question, to compare with question by question | yes |
| `docs/` | the write-up ([story.md](docs/story.md)) and its figures | |
| `tests/` | `pytest` (fast, no model) and `pytest -m slow` (reads two photos with PyTorch on the CPU); `ruff check .` keeps the style | yes |
| `osaudit.toml`, `audit/` | every number of the write-up and of this README traced by [osaudit](https://github.com/ASSERT-KTH/osaudit) to `audit/paper_numbers.json`, or marked with the reason it is not ours (a cited paper, a year, a setting) | `osaudit numbers` |

## The dial generator

Most of the reader's heads learnt from generated dials, and the tip-window head from nothing else.
The generator draws round gauges and panel meters with exact labels: pivot, needle tip, scale ends,
every tick and printed number with its place, the value and the range. It runs on its own (NumPy and
Pillow) with any fonts, and redraws the batches the released weights learnt from
([generator/README.md](generator/README.md)).

![Generated dials with the labels the generator writes](docs/figures/generated.jpg)

## How it works

1. **Dial.** A head on the encoder's features of the whole photo finds the dial's centre and size.
2. **Points.** On the dial cut-out, a 4-point head marks the pivot, the needle tip and the scale
   ends; a 7-point head gives a second opinion. A tip-window head looks again at a window around the
   tip at full resolution.
3. **Numbers.** A number-map head marks where the scale numbers are. Text recognition reads the
   cut-out; numbers are kept when they lie on one ring around the pivot and in one increasing row.
   A small number reader re-reads the marked places the text recognition missed or misread.
4. **Value.** The needle's angle is placed between the two nearest scale numbers. A printed
   multiplier (x10, x1000) is applied; a tachometer head adds x1000 to tachometers printed 0-12.
5. **Votes.** Steps 1-4 run five times with the dial box slightly moved and resized; the median
   value is kept.

### Clocks

1. **Dial.** The dial head of v1.4 (`clock_dial.safetensors`; the clock rules were chosen with it) and the same cut-out.
2. **Clock head.** On the cut-out, a head marks the centre and the 12, 3, 6 and 9 marks, and says for
   each of 360 directions around the centre whether a hand lies along it and how long it is. The hands
   are the peaks over the directions, so two or three hands are never averaged into one.
3. **Second pass.** Where the face the head found fills under 75% of the cut-out (the dial head often
   takes the whole case, with a pendulum or ornaments), a tighter cut-out around the face is read again.
4. **Upright.** The text recognition reads the dial's numerals; two that agree give its turn, four its
   tilt. With fewer, no correction is made: the head's own marks proved less reliable than none.
5. **Time.** The hour and minute whose hand angles fit the two strongest hands best. On real photos a
   third or fourth peak is more often a pendulum or an ornament than a second hand, so no second is given.
6. **Votes.** Steps 1-5 run three times with the dial box slightly moved and resized; the time most
   reads agree on within a minute is kept.

## What the heads learnt from

| part | trained on |
|---|---|
| base encoder | [SmolVLM-256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) (Apache-2.0), frozen |
| dial head | [goodcoffee/Meter_Reading](https://huggingface.co/datasets/goodcoffee/Meter_Reading) (Apache-2.0) and generated dials, then (v1.5) the dial boxes of the open photos of [Open Analog Gauge Keypoints](https://huggingface.co/datasets/denys-cherniavskyi/open-gauge-keypoints); clocks keep the first one |
| 7-point, number-map, needle-line heads | [goodcoffee/Meter_Reading](https://huggingface.co/datasets/goodcoffee/Meter_Reading) (Apache-2.0) and generated dials |
| 4-point head | the same, plus open photos labelled by hand ([Open Analog Gauge Keypoints](https://huggingface.co/datasets/denys-cherniavskyi/open-gauge-keypoints)) |
| tip window | generated dials |
| number reader | generated numbers and windows of open photos |
| tachometer head | open photos, weak labels from file titles |
| router | the reader's self-checks on Meter_Reading validation and test frames |
| clock head | generated clocks (`generator/synth_clocks.py`), and the clocks of [Open Analog Gauge Keypoints](https://huggingface.co/datasets/denys-cherniavskyi/open-gauge-keypoints) v1.1: OpenImages and Wikimedia Commons photos labelled by a person or by Claude helpers checked against a person's labels |

Nothing was trained on MeasureBench (only measured), on RPM-10K or on TickTockVQA. Open photos: [Wikimedia Commons](https://commons.wikimedia.org/)
and [Openverse](https://openverse.org/), free licences only; the photos MeasureBench took from Commons, and photos that look
like a MeasureBench image, were left out.

Every head's training command, its data, and how close a retrained head gets to the released one: [training/README.md](training/README.md).

## Limitations

- Single-needle dials, round or panel, and clocks (the hour and minute). Multi-needle dials, linear
  scales and digital displays are out of scope.
- Clocks: no second yet; tower clocks, wristwatches and mirrored photos are read worst.
- About half of the misses are the needle tip, about half the scale numbers and ends.
- Panel meters with a hidden pivot, strong perspective and glare are the hardest.

## Roadmap

This repository grows in tagged versions; earlier tags stay available. What is done is under
[Versions](#versions); this is what comes next.

- **v1.7: a more precise reading, 60% to 65% of the 546.** The five reads of one photo disagree mostly because they read
  different scale numbers: one set of scale numbers for all the reads, a better choice among the reads, and the
  scale's long ticks under its numbers. At least one of the five reads is already right on 368 of the 546.
- **v1.8: towards 75% to 80% of the 546.**
- **v1.9: linear scales.**
- **v2.0: one model, no code.** A student (SmolVLM-256M) learns "photo and question in, answer out" from
  generated dials and from the reader's confident answers on open photos, and is measured against the
  reader on the same sets. Its weights go to a Hugging Face model repository; the teacher's labels to a
  separate dataset, apart from the hand labels.
- **v3.0: loops instead of code.** One tip head refining its own guess round by round with the same
  weights, then a controller that chooses which head to call and where to zoom, first imitating the
  pipeline, then rewarded for right readings on generated dials.

## Related work

The same decomposition was described before us by [Howells et al. 2021](https://openaccess.thecvf.com/content/CVPR2021W/MAI/html/Howells_Real-Time_Analogue_Gauge_Transcription_on_Mobile_Phone_CVPRW_2021_paper.html)
and [Reitsma et al. 2024](https://arxiv.org/abs/2404.08785) ([code](https://github.com/ethz-asl/analog_gauge_reader)).
Reitsma et al. also use a frozen pretrained encoder (DINOv2) with a small head, read the range from the
printed numbers with text recognition and need no knowledge of the gauge; reading the range with text
recognition goes back at least to [Li et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7589492) and
Dumberger et al. 2020 (ETFA). What is new here is the combination (one frozen encoder of a small
vision-language model for the dial, pivot, tip, scale ends and number places, plus open text recognition)
and the test on MeasureBench, which nothing here learnt from. The closest open project is
[uhyon/mv2npp-gauge-reading](https://github.com/uhyon/mv2npp-gauge-reading). Real gauge photos with needle
keypoints were published before: [Pointer-10K](https://gitee.com/cnjanus/VectorDetectionNetwork) (CC BY-NC-SA 4.0) and sets on Roboflow Universe under CC BY 4.0
such as [ahns-workspace/gauge-mzcnz](https://universe.roboflow.com/ahns-workspace/gauge-mzcnz) and [hustlegrad/analog-gauge-reading-v4tii](https://universe.roboflow.com/hustlegrad/analog-gauge-reading-v4tii), which do not record where each photo comes from;
our set records the author, licence and source of every photo.
For clocks, [Yang, Xie and Zisserman 2022](https://arxiv.org/abs/2111.09162) ([code](https://github.com/charigyang/itsabouttime))
align the clock with a spatial transformer and classify the hour and minute, trained on generated clocks
and on video; [TickTockVQA](https://arxiv.org/abs/2603.08011) (Choi et al. 2026) labels real clock photos
and fine-tunes vision-language models on them. Here the hands are peaks over directions around the centre,
found by a small head on the same frozen encoder, and the dial is turned upright by its numerals.
What we took from each and what we changed: [docs/story.md](docs/story.md), section 2.

## Versions

- **v1.6:** rules on top of the answer; the models are v1.5's. With the question (`read.py --question`,
  `evaluation/eval_measurebench.py --question-hints`, `reader/question_hints.py`): a tachometer's multiplier from its
  highest scale number, "x10⁻¹" and unit notes, fuel gauges by their marks. From the picture: no answer below 0 on a
  scale without a minus (`reader/scale_reader.py`, `past_the_last_number`). Real single-needle photos 273 of 546 with
  the question (v1.5: 253 from the picture alone; v1.6 from the picture alone: 256), all 711 dial questions 298 (from
  290); 16 of the 20 gained on the 546 are on photos looked at while writing the rules. The scale work planned for
  v1.6 (two scales on one dial, a scale read from part of its numbers) did not pass its checks: `docs/story.md`, §5.6.
  The dataset's v1.2 came out with it: 678 photos, every reading the person's own; the heads here learnt from its v1.1.
- **v1.5:** the dial head fine-tuned on the dataset's real photos (`weights/dial.safetensors`; training step
  3f); clocks keep the first one (`weights/clock_dial.safetensors`). A needle beyond the scale numbers it read is
  read with one more scale step instead of a straight line through the lowest numbers
  (`reader/scale_reader.py`, `beyond_numbers`). Real single-needle photos 253 of 546 (from 246), all 711 dial
  questions 290 (from 287): within noise; on the 112 development photos the needle is right on 43.8% (from 33.9%). Tests
  cover 71% of the code on the CI (from 26% in v1.3). The main needle and two scales, planned for v1.5, move to v1.6.
- **v1.4.1:** the clocks get their own figures in `docs/story.md` §5.4 (Figs. 9-11): MeasureBench's clocks by
  what the question asks, TickTockVQA next to its paper's numbers, and reads drawn on clocks held out from
  training. Figures 5 and 7 show the 711 with the clocks. Weights and numbers are those of v1.4.
- **v1.4:** reads clocks: `read.py --clock`, `reader/clock_reader.py`, the clock head
  (`weights/clock_polar.safetensors`, on MLX and PyTorch) and `evaluation/eval_clock_reader.py`; the
  711-question score counts the clocks (287, from 232); `answers/` holds the time for every clock
  question; the labelling page labels clocks too; `training/` trains the clock head from generated clocks
  and the clocks of the dataset's v1.1; the demo Space has a Clock tab. The gauge reader's weights and
  numbers are those of v1. A DOI badge and `CITATION.cff`.
- **v1.3.1:** `docs/story.md` brought up to v1.3 (sections 10 and 11: the versions ahead, the demo, `answers/`,
  the checks on every push); links to the demo Space and to the article on Hugging Face at the top of this README.
- **v1.3:** runs without a Mac: the same weights on PyTorch on the CPU (`requirements-torch.txt`,
  `GAUGE_BACKEND=torch`), with answers close to the MLX build's, not identical. The unit step is in the
  package (`reader/units.py`, `evaluation/eval_units.py`, `weights/units/`), so `reproduce.sh` reruns the
  232 of 711 (value and unit); `answers/` holds our answer to every MeasureBench question. `read.py` also
  prints `reads_spread_steps`. Tests (`pytest`, `pytest -m slow`), ruff and osaudit run on every push.
  Fixed: units printed in Cyrillic were never matched (no MeasureBench answer changes); in `docs/story.md`,
  the confidence numbers of an older three-read build (the most agreeing fifth is 74.3% right with this
  build, not 78%) and the weights' size. New in the write-up: both scoring rules on both sets with paired
  tests (section 5.3) and confidence on this build's own reads (section 6.3). The reader's weights and
  numbers are those of v1; `weights/units/` is new. The reference list of `docs/story.md` now gives every work a year
  and a lasting link (authors, years and two DOIs added), and every pinned dependency is named with its licence;
  both are checked by `tests/test_text.py`.
- **v1.2.4:** `docs/story.md`, section 2 rewritten after a wider literature review (1983–2026): classical
  readers, neural pipelines, reading the range with text recognition, frozen encoders, vision-language models,
  datasets, and what is new here; 23 more references.
- **v1.2.3:** corrections after a wider literature review: newer large models are ahead on dials
  (not only on the benchmark as a whole); real gauge photos with needle keypoints were published before
  (Pointer-10K, Roboflow Universe); prior work on frozen encoders and on reading the range with text
  recognition (Reitsma et al. 2024, Li et al. 2020).
- **v1.2.2:** `docs/story.md`: the mlx-vlm trainer bug we met in 0.7.11 is fixed in mlx-vlm 0.8.0.
- **v1.2.1:** `training/read_folder.py` no longer looks for a router outside this repository;
  the whole training chain checked end to end (`QUICK=1 bash training/train_all.sh`).
- **v1.2:** one folder per job: `reader/` (only what reading needs; the heads' definitions moved out of
  the training scripts into `reader/heads.py`, the text recognition into `reader/ocr/`; the answers
  unchanged) and `training/` instead of `src/` and `tools/`. Training goes step by step:
  `training/train_all.sh` runs it all, the hand labels come from the dataset (`dataset_to_labeling.py`),
  and `read.py` and `reproduce.sh` take your weights folder. The weights and the numbers are those of v1.
- **v1.1:** the generator runs on any system with any fonts and has its own folder and README; the
  evaluation scripts have their own folder, take every weight path and come with `reproduce.sh`; every
  script is described, with the training commands; comments no longer point to
  notes that are not in this repository. The weights and the numbers are those of v1.
- **v1:** the first release.

## Citation

Cite the software with its [Zenodo DOI](https://doi.org/10.5281/zenodo.24629541) (the badge at the top; it
covers all versions, and Zenodo gives each release its own DOI too), or from `CITATION.cff` (GitHub's "Cite
this repository"). The write-up is [`docs/story.md`](docs/story.md).

## Licences

- **Code and weights:** Apache-2.0 (`LICENSE`).
- **What the weights learnt from:** open data only: [goodcoffee/Meter_Reading](https://huggingface.co/datasets/goodcoffee/Meter_Reading)
  (Apache-2.0), our generated dials, and the photos of [Open Analog Gauge Keypoints](https://huggingface.co/datasets/denys-cherniavskyi/open-gauge-keypoints)
  (CC0, public domain, CC BY, CC BY-SA; author and licence of each in its `attribution.csv`; the clocks from its
  v1.1), and our generated clocks. The generated dials and clocks were drawn with the fonts installed on our Mac; neither those fonts nor the generated images are
  distributed. Nothing was trained on MeasureBench, RPM-10K or TickTockVQA.
- **Base model:** [SmolVLM-256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) (Apache-2.0), downloaded
  on first use, not included.
- **Write-up and charts** (`docs/`) **and our answers** (`answers/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  **Figures with photos** (`docs/figures/examples*.jpg`, `clocks-examples.jpg`, `labeling-page.png`): [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
  as some of the photos are; the author and licence of each photo are printed under it. Only MeasureBench
  photos under a free licence are shown: most of its real photos are video frames, which we do not reproduce.
- **Fonts:** the figures use [Inter](https://github.com/rsms/inter) (SIL Open Font License) and DejaVu Sans;
  the paper uses Latin Modern (GUST Font License). No font files are included.
- **Other systems' numbers:** Gemini 2.5 Pro and GPT-5 answers per question from the
  [MeasureBench repository](https://github.com/flageval-baai/MeasureBench); other numbers from the cited
  papers ([docs/story.md](docs/story.md)).
- **Not included:** MeasureBench, RPM-10K and TickTockVQA, used for measurement only (RPM-10K's licence
  is "TBD", TickTockVQA's "other").
- **Dependencies**, installed by you and not included (licences as their package metadata states): MLX and
  mlx-vlm (MIT), or PyTorch (BSD-3-Clause; its wheels bundle parts under Apache-2.0, MIT and other permissive
  licences) with Transformers, huggingface_hub and safetensors (Apache-2.0); RapidOCR and its PaddleOCR models
  (Apache-2.0), ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), Pillow (MIT-CMU), PyArrow
  (Apache-2.0); in the text recognition environment also flatbuffers (Apache-2.0), packaging (Apache-2.0 or
  BSD-2-Clause), protobuf (BSD-3-Clause), pyclipper (MIT), PyYAML (MIT), Shapely (BSD-3-Clause) and six (MIT);
  for the checks pytest and ruff (MIT).
