# Reading Analog Gauges with a Frozen 93M Encoder, Tiny Heads and Geometry

Denys Cherniavskyi · November 2026

TL;DR: A frozen 93M-parameter encoder with tiny heads, open OCR and geometry reads more analog gauges right than Gemini 2.5 Pro on the same MeasureBench photos (45% vs 35% on real single-needle dials, 56% vs 26% on unseen synthetic ones), runs on a laptop and needs no per-gauge setup. v1.4 adds clocks: 55 of 118 MeasureBench clocks against Gemini 2.5 Pro's 24, and 40.4% of all 711 dial questions against its 31.5%. v1.6, given the question as the models are: 50.0% of the real single-needle dials. Code, weights and 678 labelled gauge photos and 297 clocks are open.

## Abstract

We read analog dial gauges from photos with a frozen 93M-parameter vision encoder (the SigLIP encoder
of SmolVLM-256M), small heads of about 3 MB each, open text recognition and geometry. A 256M
vision-language model fine-tuned to answer with the reading collapses to a single answer; splitting the
task into finding the dial, marking the needle and the scale, reading the printed numbers and
interpolating works. Moving from one drawn gauge to real photos dropped accuracy to 2.2% on
MeasureBench's 546 single-needle real dials; seventeen measured steps bring it to 45.1%. On exactly the
same questions, scored with the benchmark's rule, Gemini 2.5 Pro reads 35.3% and GPT-5 20.9%; on 330
single-needle dials of the synthetic split, never used while building the reader, it reads 56.4% against
26.4% and 17.0%. One more head on the same encoder reads clocks (v1.4): the hands as peaks over directions
around the centre, the dial turned upright by its numerals. It reads 55 of MeasureBench's 118 real clocks
(Gemini 2.5 Pro 24, GPT-5 12), and with it, on all 711 dial questions with the unit, the reader is ahead of
Gemini 2.5 Pro (40.4% vs 31.5%, p < 0.001) and of a 4B vision-language model fine-tuned for measurement (28.5%). Reading each photo five times with
slightly moved dial boxes is the most robust single gain we found, and the agreement of the reads
is the best confidence signal (AUC 0.75 on the real photos). We release the code, the weights, the labelling page, and
Open Analog Gauge Keypoints: 678 openly licensed real photos with needle keypoints (v1.2), labelled by a
person and by Claude, and 297 clocks with their centre and hand tips. v1.5 fine-tunes the dial head on those
real photos: on 112 held-out photos with a second pointer or two scales the needle is found on 43.8% instead of 33.9%,
while the benchmark numbers move within noise (253 of the 546, 290 of the 711). v1.6 adds rules on top of the
answer: the question sets a tachometer's multiplier and marks a fuel gauge, and no answer falls below a scale's printed
zero. It reads 273 of the 546 with the question (256 from the picture alone) and 298 of the 711; 16 of the 20 gained on
the 546 are on photos looked at while writing the rules.

![Figure 1. Share of MeasureBench's 546 single-needle real photos read right after each step.](figures/progress.png)

## 1. Introduction

**Why we did this.** Factories, labs and boiler rooms still run on analog gauges: pressure, voltage,
current, temperature, flow. Someone walks the floor and writes the numbers down. A camera next to a gauge
could do it, but the products we found ask for each gauge to be set up by hand (a range, a formula, a
labelled scale) and do not publish their accuracy [11]. We wanted a reader that works on a gauge it has
never seen, runs locally, and says when a reading should be checked.

There is a research question behind it too. Large vision-language models (VLMs) still find this hard: on
MeasureBench [1], Gemini 2.5 Pro reads 31.5% of the real-world analog dial questions right (value and
unit), GPT-5 18.3%, Claude Opus 4.1 14.8%. Reading a needle against a scale is a task where every error
is easy to see. Newer models do better (Doubao-Seed-2.0-Pro 48.0% on the same questions, §2.3), but
it is still a good place to test how far one small frozen model with tiny task heads can
go, and where it breaks.

Our contributions:

1. **A reader for unseen single-needle gauges without per-gauge setup** (like Reitsma et al. [4]; what is
   new is the combination and the test, §2.5): a frozen 93M encoder, heads of about 3 MB each, open text
   recognition and geometry. On the same MeasureBench questions it reads
   45.1% of real single-needle dials (Gemini 2.5 Pro 35.3%, GPT-5 20.9%) and 56.4% of synthetic ones
   (26.4%, 17.0%); with the clock reader of §5.4, on all 711 dial questions with the unit it is ahead of
   Gemini 2.5 Pro and TriSCA [9], a 4B VLM fine-tuned for measurement, and behind the newest closed models (§2.3). It runs locally, about 10 s per photo on an M1 Pro.
2. **A measured path from 2.2% to 45.1%** on 546 real photos, with the gain of each step (Fig. 1, §5.2),
   and the steps that did not work (§6.4).
3. **Repeated reads with the median** as a stabiliser and a confidence signal: five reads add 25 photos
   of 546 (221 → 246), and on the fifth of photos whose reads agree best, 74.3% are right (45.1% on
   average; §6.3).
4. **Open Analog Gauge Keypoints**, 678 real photos (v1.2) under free licences with pivot, needle tip and dial
   box and a recorded author, licence and source for every photo, labelled by a person and by Claude, with a blind agreement check (§7), and the labelling page;
   from v1.1 also 297 clocks.
5. **Two fixes for others:** the `mlx-vlm` 0.7.11 trainer lets SmolVLM see the answer during training
   (§4.1; mlx-vlm 0.8.0 no longer does); 101 of 302 test rows of goodcoffee/Meter_Reading [13] point to the wrong image.

## 2. Related work

Reading analog gauges from images is an old problem: systems that inspected gauges on production lines
and calibration benches were published in 1983 [22, 23]. None of the parts of our reader is new on its own. Splitting the task
into dial, needle and scale, keypoints for the pivot, tip and scale ends, reading the range from the
printed numbers, and a frozen pretrained encoder with small heads all have predecessors, listed below.
We arrived at the split ourselves (our log has the order: the idea of splitting the task came first, the
papers below second), but Howells et al. [3] and Reitsma et al. [4] were there first. What is new here is
the combination, the test on a public benchmark of many gauge types that nothing here learnt from, and a
dataset with a recorded author, licence and source for every photo (§2.5).

### 2.1 Classical methods: the gauge is described in advance

From the 1980s to the late 2010s, readers found the dial and the needle with thresholding, thinning and
the Hough transform, and turned the needle angle into a value with information given in advance: a teach
program for each gauge type [22], known input signals on a calibration bench [23, 25], a description of
each instrument type [24] or prior calibration [26]; Hough-based readers remained the most cited line
into the 2010s [27, 28].
Sablatnig and Kropatsch used text recognition, but only to check a hypothesis about an already described
type [24]. Gao et al. read the digits of car dashboards with HOG and SVM classifiers, and fault earlier
methods for needing manual setting [29]. Lauridsen et al. note that the classical works released neither
data nor code [30].

### 2.2 Neural pipelines: the scale is usually given

Since about 2019 most work is a modular pipeline: a detector (Faster R-CNN, YOLO) finds the gauge, a
segmenter or a heatmap finds the needle, and the needle's angle between the scale ends gives the value
[2, 32, 33].
The scale comes from the gauge type's configuration, from a classifier over known types [33], or, in a
minority of works, from text recognition. On the substation set MC1296 such pipelines report reference
errors of 0.24–0.30% of the full scale [35], but on their own data, with the same gauge types in training
and test, so these numbers do not compare with a test on another group's benchmark. Electricity meters
with counting dials are a different task [38].

- **Keypoints.** Howells et al. [3] use the four points we also use (scale start and end, pivot, tip),
  with the range given. VDN [20] finds the tip and the needle's direction, and reads the value through a
  hand-labelled template for each inspection checkpoint. Leon-Alcazar et al. [5] train only on renders and
  assume the unit and the range are known.
- **The range from the printed numbers** is an established family: Li et al. [31] (FOTS), Dumberger et
  al. [34], GAUREAD [6], Shu et al. [35] (one "key number" read by a CRNN head, on a linear scale assumed to
  start at zero), Sun et al. [36] (CRAFT and E2E-MLT, with units), Fan and Li [37] (CRAFT and CRNN) and
  Reitsma et al. [4] (DBNet and ABINet, with a robust line fit over all numbers). Where the text step is
  measured on its own, it is the main failure: in Reitsma et al. it fails on 40% of frontal and 57.5% of
  tilted photos, and their mean errors of 1.15% and 0.77% of the range count only the photos where it
  succeeded; over all readings computed they are 444% and 246% [4].
- **Frozen encoders.** Reitsma et al. [4] already train a small decoder on a frozen DINOv2 backbone, for
  the scale notches, next to a separately fine-tuned YOLOv8 detector and needle segmenter and an
  off-the-shelf text recogniser. No gauge type or range is given at test time, as in GAUREAD [6] and
  Dumberger et al. [34]. It is the closest predecessor of our reader.

What each line of work did, and what we took from it:

| work | approach | worked | did not work | what we took / changed |
|---|---|---|---|---|
| Howells, Charles, Cipolla 2021 [3] | heatmaps for pivot, tip and scale ends; trained only on Blender renders; range given | 3.0% mean error on 2,700 real frames, real time on a phone | the range must be typed in; no text reading | the four keypoints; we read the range from the printed numbers instead, and train on real photos too |
| Leon-Alcazar et al., WACV 2024 [5] | segmentation + three 360-class heads, 12,000 Blender renders | 2.69° mean angle error; 18 of 18 field gauges | range given; real test set is one gauge; data not released | synthetic-first training; our generator is 2D but adds panel meters, second needles, uneven numbers |
| Reitsma et al. (ETH), ICRA 2024 [4] | YOLOv8, frozen DINOv2 + tick heatmaps, ellipse fit, OCR, RANSAC line | 1.15% / 0.77% mean error when OCR succeeds; no range needed | text reading is their most common failure (their Table III); the ellipse needs ≥5 ticks; 11.9% value accuracy on MeasureBench real photos [1, Table 7] | the whole decomposition and the line fit; we find the pivot from the circle of numbers instead of ticks, re-read missed numbers with a small reader head, keep one row of numbers, and vote |
| Milana et al. (GAUREAD), Sensors 2022 [6] | Tesseract reads numbers, number-to-angle line with outlier rejection | 1.4% of full scale head-on | 5–8.5% at 40–50° tilt | the line fit; Tesseract was far worse for us than macOS Vision or RapidOCR |
| uhyon/mv2npp-gauge-reading 2026 [7] | YOLO11s-pose on 7 points, homography, OCR for the range, RETAKE when three runs (straight and ±25°) disagree | 1.36% mean error on 262 MeterFL photos with a known range, 12% retakes | on MeasureBench, 16% even with the range given (42 photos, as reported) | rotation agreement as a router feature (small gain); their hand-checked ranges for 46 MeasureBench photos to tell point errors from number errors; we vote over box shifts instead |
| Yang, Xie, Zisserman, CVPR 2022 [8] (clocks) | synthetic clocks + homography + STN + pseudo-labels from video | COCO clocks 12.2% (synthetic only) → 82.9% with pseudo-labels | — | pseudo-labelling: with our weak teacher it hurt (15.9% → 12.6%); clocks as a second task failed for us (§6.3) |
| Mueez et al. 2026 [10] | Qwen2.5-VL-7B with QLoRA, direct reading | within 2% / 5% of the scale: 64.3% / 96.0% on Endava synthetic, 60.5% / 79.1% on 43 industrial photos | does not transfer to held-out datasets; high-confidence errors | the closest numbers in our measure (Fig. 4) |
| TriSCA, Hu et al. 2026 [9] | Qwen3-VL-4B fine-tuned on 600k synthetic and 1,273 real samples | MeasureBench dials 12.0% → 28.5% | — | the closest model of a small class on MeasureBench (Fig. 7) |
| DialBench, Wang et al. 2025 [2] | RPM-10K (10,730 industrial photos) and MRLM, a VLM with physical relation injection | 62.4% within 1% after training on RPM-10K | in their words, it "struggles to predict well on meter images it has never seen before" | our third test set, never trained on (Fig. 8) |

### 2.3 Vision-language models

MeasureBench [1] made instrument reading a standard test for VLMs. In the paper, Gemini 2.5 Pro was best
with 30.2% on the real-world split, and reinforcement fine-tuning (GRPO) on synthetic gauges took
Qwen2.5-VL-7B from 14.6% to 19.7%. Newer large models are well ahead, on dials too: on the 711 real dial
questions (value and unit) the project page lists Doubao-Seed-2.0-Pro at 48.0%, Gemini 3.1 Pro at 41.8%
and GPT-5.4 at 39.5% (Gemini 2.5 Pro 31.5%, GPT-5 18.3%; read on 27 November 2026), and 41.7% and 36.1%
for the first two on the whole real-world split. The page gives no date or settings for these runs.
Fine-tuned smaller models gain less: TriSCA [9] takes Qwen3-VL-4B from 12.0% to 28.5% on the real dials.
On industrial scenes the best of 24 models reads 25.7% with the unit, and 53–65% on the pressure gauge
category [12]; on videos of gauges, every configuration of four frontier models fails except two of
GPT-5.4 on a linear gauge [42].

Three results bear on our design. Mueez et al. [10] fine-tune SmolVLM2-256M to answer with the number,
and it errs by 26.22% of the scale even with the range given: the same family of small VLMs reads gauges
poorly as a text generator, while its frozen visual features, read out by geometry, do better here (a
contrast, not a comparison: different data and metric). Asked separately, a VLM names the lowest and the
highest scale numbers exactly in 95.3% and 83.7% of cases [10]; and telling VLMs the scale's branch, unit,
direction and tick value does not raise their accuracy, while drawing the two candidate values onto the
scale lifts a three-model majority from 75.5% to 91.1% on 200 MeasureBench scales [40]. VLMs see the
numbers but do not tie them to places on the scale, which is the step our geometry does explicitly. The
claim "a small model beats large VLMs" is partly taken: in MeterFL [39] a 30.6M U-Net reads 87.2% against
76.2–77.0% for fine-tuned Qwen2.5-VL-7B and 49.1% for a frontier VLM without fine-tuning, but it gets the
scale minimum and the division value as metadata of the gauge model and is tested on its own set.

Other tests are not comparable with MeasureBench's interval accuracy: ScaleBench [41] is multiple choice
(Gemini 2.5 Pro 42.6%, people 97.4%), and DialBench [2] trains and tests on the same gauge types. Clocks
(§5.4) remain hard for VLMs: 22.6% exact for the best model on 62 clocks [43], and fine-tuning
lifts Llama-3.2-11B from 1.4% to 46.2% [44]; Yang et al. [8] read real clocks without a VLM, from
synthetic clocks and pseudo-labels.

### 2.4 Datasets

Public sets of real gauge photos with needle keypoints exist, mostly as user uploads on Roboflow Universe
(10,001 and 326 images under CC BY 4.0 [21]), but they carry no record of where each photo came from or
who holds its rights. Sets from papers are synthetic or non-commercial (Howells et al. [3], CC BY-NC 4.0,
keypoints on the rendered part; Pointer-10K [20], CC BY-NC-SA 4.0), not released (Leon-Alcazar et al. [5];
Reitsma et al. [4] release code only), without a licence (RPM-10K [2], "TBD"), or mark the needle as a
polygon (MeterFL [39]); MeasureBench [1] labels an answer interval and a unit, and Meter_Reading [13] is
drawn. We found no other set of real gauge photos with needle keypoints in which every photo has a recorded
author, licence and source; Open Analog Gauge Keypoints (§7) provides this for 678 photos.

### 2.5 What is new here

- **One frozen encoder for all perception heads.** The dial, pivot, tip, scale ends, the places of the
  numbers, the tip window and the number reader all sit on one frozen 93M SigLIP encoder taken from a
  256M-parameter VLM, with heads of about 3 MB each; Reitsma et al. [4] use three separate networks and an
  off-the-shelf text recogniser.
- **How the numbers are tied to the needle.** Recognised numbers are placed by their angle around the
  predicted pivot and kept only as one evenly spaced row with a round step, rather than projected onto an
  ellipse fitted to the ticks [4] or reduced to one key number with an assumed zero start [35].
- **The test.** Zero-shot on MeasureBench, which nothing here learnt from (photos that look like a
  MeasureBench image were left out of our data), with every failure of every step counted as a wrong
  reading, and compared question by question with the published answers of Gemini 2.5 Pro and GPT-5.
- **The dataset** with a recorded author, licence and source for every photo (§2.4, §7).

## 3. Method

![Figure 2. Reads of the release build, with Gemini 2.5 Pro's and GPT-5's answers to the same questions in the panel. On the dial: green pivot, red tip, yellow numbers read. Only MeasureBench photos under a free licence; credits under each photo.](figures/examples.jpg)

All learnt parts share one frozen encoder: the [SigLIP](https://arxiv.org/abs/2303.15343) [16] vision
encoder of [SmolVLM-256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) [14, 19] (93M
parameters). Each head is a small network on its features, about 3 MB, trained in minutes on a laptop.
Everything runs on [MLX](https://github.com/ml-explore/mlx) [17] with [mlx-vlm](https://github.com/Blaizzy/mlx-vlm)
[18] on Apple silicon; the weights are stored as [safetensors](https://github.com/huggingface/safetensors).

1. **Dial.** A head on the whole photo (padded to a square) predicts the dial's centre and size. An
   earlier version predicted the box corners and collapsed on cluttered photos: corners lie on the
   background, the centre lies on the gauge (full misses 7 → 0 of 302).
2. **Points.** On the 512×512 dial cut-out, a 4-point head (soft-argmax over a 32×32 grid) marks the
   pivot, the needle tip, the scale start and the scale end; a 7-point head trained apart gives a
   second opinion. A tip-window head looks again at a window around the tip, cut from the photo at
   full resolution, and moves the tip to the strongest mark weighted by
   exp(−(distance/128)²). If the tip lands inside 0.6 of the ring of numbers, it is searched again on
   the point head's map.
3. **Numbers.** Text recognition ([RapidOCR](https://github.com/RapidAI/RapidOCR) [15], which runs
   [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) models on [ONNX Runtime](https://onnxruntime.ai/);
   [Apple Vision](https://developer.apple.com/documentation/vision/recognizing-text-in-images) as an
   option) reads the cut-out. A
   number-map head marks where scale numbers are; a small reader head reads the marked places the
   recogniser missed. Numbers are kept if they lie on one ring around the pivot and on one straight
   "angle to value" line with a round step (1, 2, 2.5 or 5 × 10ⁿ).
4. **Value.** The needle angle is placed between the two nearest kept numbers. Printed multipliers
   (×10, ×1000) are applied; a tachometer head adds ×1000 to tachometers printed 0–12.
5. **Votes.** Steps 1–4 run five times, with the dial box scaled by 1.0, 1.06 and 0.94 and shifted by 3%;
   the median value is kept. A router (logistic regression on 11 self-checks, trained on drawn frames)
   answers or says "check". The agreement of the reads is a stronger signal still (§6.3); folding it
   into the router is future work.

For the 711-question score only, a unit step (a unit head, text, and the instrument kind named in the
question, which is part of the benchmark's input) adds the unit; it is not in the released package.

**Training data.** goodcoffee/Meter_Reading [13] (1,198 drawn frames, Apache-2.0); our generator of
round gauges and panel meters (scale span 80–310°, ranges and uneven printed numbers, 20 fonts, coloured
zones, second scales and needles, glare, blur, tilt; the first batch had 4,200 dials); and open photos
labelled by a person. Nothing was trained on MeasureBench or RPM-10K. The generator is released
with the code and redraws the batches the weights learnt from (Fig. 3).

![Figure 3. Dials from the generator, with the labels it writes: green pivot, red needle tip, blue scale ends; the value is exact. Drawn here with open fonts.](figures/generated.jpg)

## 4. Two attempts before the pipeline

### 4.1 One model, photo in, number out

SmolVLM-256M fine-tuned to answer with the reading did not learn: on cut-out dials, 14.2% within 5% of
the scale before training and 0.3% after, collapsing to the answer "0.20". On the way we found that the
`mlx-vlm` 0.7.11 trainer passes SmolVLM a padding mask that replaces the causal mask, so the model sees
the answer while training: an untrained model "guessed" 9 of 12 answer digits through the trainer and 0
of 12 with the causal mask. mlx-vlm 0.8.0 fixed it: its trainer no longer passes the padding mask to
models that build their own causal mask (we had stayed on 0.7.11).

### 4.2 The split pipeline on one drawn gauge

With exact points, geometry alone reads 98.7% of the drawn test set within 2% of the scale. With every
step learnt, from the raw frame: 74.5% within 2%, 88.1% within 5%, 0.6 s per frame (Fig. 4). A router on
11 self-checks separates right from wrong answers with AUC 0.789; answering on 80% of frames, 83.9% are
right within 2%.

![Figure 4. Drawn gauges: one model trained to answer directly against the split pipeline.](figures/rivals-drawn.png)

## 5. Experiments

### 5.1 Data and metrics

- **MeasureBench** [1], real-world split: 711 analog dial questions, 546 of them single-needle (the
  rest are clocks, compasses and multi-needle meters). Right means the value inside the labelled
  interval, and for the 711 score also the unit, by the benchmark's own code. Our value is rounded to a
  tenth of the scale step.
- **MeasureBench synthetic split**: its 330 single-needle dial images (11 of its 39 instrument
  appearances, 30 each). Never looked at while building the reader: the clean check.
- **goodcoffee/Meter_Reading** [13] test: 302 drawn frames; error as a share of the scale span.
- **RPM-10K** [2]: the first 600 test photos of industrial gauges; error as a share of the scale span.
  Licence "TBD": used for measurement only.

### 5.2 The path from 2.2% to 45.1%

Fig. 1 shows every step on the same 546 photos. The steps that taught us most:

- **Generated dials, real photos.** Heads trained on one drawn gauge read 2.2% of real photos. Padding
  to a square, a dial finder and point heads trained on the generator took it to 9.9%.
- **Coarse to fine.** The tip-window head was the first head trained only on generated dials that
  helped on two real sets at once (MeasureBench 18.1% → 21.8%; RPM-10K within 1%: 3.7% → 4.8%). At full
  resolution a needle tip looks the same on a drawn and a real gauge; a whole dial does not.
- **An independent set catches what an average hides.** The same head broke the drawn set (83% → 65%
  within 2%): on a correct first guess, the window jumped to the boldest tick nearby. The distance
  weight above fixed it (84%) and kept the gain on photos.
- **Numbers of one row.** The reader head that fills in missed numbers also brought in stray ones from
  labels like "CLASS 2.5". Keeping only numbers on one straight angle-to-value line took MeasureBench
  from 27.1% to 35.2%, the largest single step. The same rule a day earlier gave nothing: then there
  were few numbers and all were real.
- **Person-labelled photos, a little.** 82 different photos labelled by hand raised RPM-10K within 1%
  from 8.2% to 12.2%; a hundred more did not help, as the head on a frozen encoder memorises them.
- **Five reads.** Two builds that differed almost only in the dial box (a median 4% in size) disagreed
  on 148 of 546 photos. Five reads with the median: 216 → 241. The agreement of the reads (measured with
  three) separates right from wrong with AUC 0.78 on MeasureBench and 0.72 on RPM-10K.

### 5.3 Main results: the same questions as Gemini 2.5 Pro and GPT-5

MeasureBench publishes the answer of Gemini 2.5 Pro and GPT-5 to every question [1]. We scored them with
the benchmark's rule (our copy of its code reproduces its Table 2 exactly: Gemini 2.5 Pro 30.2% overall
and 31.5% on dials, GPT-5 19.8% and 18.3%), so all three systems are compared on exactly the same
questions, in three categories:

| category (MeasureBench) | rule | this reader | Gemini 2.5 Pro | GPT-5 |
|---|---|---|---|---|
| real photos, single-needle dials (546) | value right | **246 (45.1%)** | 193 (35.3%) | 114 (20.9%) |
| synthetic split, single-needle dials (330), never looked at while building | value right | **186 (56.4%)** | 87 (26.4%) | 56 (17.0%) |
| real photos, all dial questions (711), clocks counted wrong (v1.3) | value and unit right | **232 (32.6%)** | 224 (31.5%) | 130 (18.3%) |

With the clocks of v1.4 (§5.4) the last row becomes 287 (40.4%), ahead of Gemini 2.5 Pro.

![Figure 5. The same MeasureBench questions for all three systems, scored with the benchmark's rule; the 711 before the clocks (v1.3) and with them (v1.4).](figures/same-questions.png)

On the 546 real single-needle photos the reader is right where Gemini 2.5 Pro is wrong on 141 photos, and
the other way round on 88 (paired sign test, p < 0.001). On the synthetic split the gap is wider: 121
against 22. On all 711 dial questions with the unit, before the clocks, the reader was on par with Gemini 2.5 Pro, not above
it: 8 questions apart (p = 0.65 in a paired test, next paragraph). The 711 score uses the instrument kind named in
the question, as the models get it too; from the image alone an earlier build scored 213 against 229.

**Both rules on both sets** (v1.3, the clocks counted wrong). The main table gives each set under one rule. Here are all four
combinations, with the reader taking the instrument kind from the question on both sets (on the 546
photos this adds 8 right values to the 246 read from the picture alone). The last two columns are a
paired exact test against Gemini 2.5 Pro (McNemar: a two-sided binomial test on the questions only one
of the two gets right):

| questions | rule | this reader | Gemini 2.5 Pro | GPT-5 | right only here / only Gemini | p |
|---|---|---|---|---|---|---|
| 546 single-needle | value | **254 (46.5%)** | 193 (35.3%) | 114 (20.9%) | 142 / 81 | 0.00005 |
| 546 single-needle | value and unit | **230 (42.1%)** | 192 (35.2%) | 114 (20.9%) | 123 / 85 | 0.010 |
| all 711 dial | value | **257 (36.1%)** | 225 (31.6%) | 130 (18.3%) | 144 / 112 | 0.053 |
| all 711 dial | value and unit | **232 (32.6%)** | 224 (31.5%) | 130 (18.3%) | 124 / 116 | 0.65 |

On single-needle dials the reader is ahead of Gemini 2.5 Pro under either rule. Over all 711 dial
questions it is ahead on the value at the edge of significance and on par with the unit: it reads 592
of the 711 and counts the other 119 (118 clocks and one ammeter) as wrong. Against GPT-5 every row has
p < 10⁻¹⁰. Three of the 711 questions take their unit from a small unit head whose per-question answers
were not saved; the total of 232 shows that two of the three are right, and p is 0.651 to 0.653
whichever two they are.

Two caveats. The reader's rules were chosen while looking at its misses on the real photos, so the real
numbers favour it; the synthetic split is the clean comparison. And the comparison is with the models
the benchmark published answers for; newer large models are ahead on dials as well: 48.0%, 41.8% and
39.5% on the 711 dial questions with the unit, against 32.6% here before the clocks and 40.4% with them (§2.3, §5.4).

By instrument kind (Fig. 6), the reader is ahead on pressure gauges (43% against 22%), ammeters, scales
and blood pressure gauges, close on speedometers and thermometers, and far behind on fuel gauges: 0 of
14 against Gemini's 11. A fuel gauge has "E", "½" and "F" instead of numbers, and the reader needs numbers.

![Figure 6. By instrument kind, on the same 546 real single-needle photos.](figures/by-kind.png)

The clean check by kind: wind gauges 29 of 30, ammeters 41 of 60, pressure gauges 71 of 120, scales 34 of
60, voltmeters 11 of 30, hygrometers 0 of 30: that generator draws a humidity and a temperature scale on
one dial, and the reader mixes them.

Against more models on the 711 dial questions, from the MeasureBench and TriSCA papers and the MeasureBench page (§2.3):

![Figure 7. MeasureBench, 711 dial questions: this reader before the clocks (v1.3) and with them (v1.4), next to the models reported in the MeasureBench and TriSCA papers and on the MeasureBench page.](figures/rivals-measurebench.png)

**Other sets.** Drawn gauges: 90.7% within 2%, 96.7% within 5%. RPM-10K, first 600: 16.2% within 1%,
27.0% within 2%, 41.7% within 5%.

![Figure 8. RPM-10K, within 1% of the scale: this reader (never trained on RPM-10K) next to the models in the DialBench paper.](figures/rivals-rpm.png)

**Open text recognition.** With macOS Vision instead of RapidOCR: 247 of 546 (one more) and 178 of 330 on
the clean check (eight fewer). RapidOCR alone reads more scales than macOS Vision (191 vs 159 of 546), but
in the full reader the gap is gone: the reader head and the one-row filter cover what the weaker
recogniser misses.

**Speed.** About 10 s per photo with five reads on an M1 Pro, about 2 s with one.

### 5.4 Clocks (v1.4)

118 of the 711 dial questions are clocks, and 51 of them ask for the second. Up to v1.3 the reader did not
read them and they counted as wrong; a first clock head failed (§6.4). The clock reader of v1.4 uses the
same frozen encoder, the same dial head (v1.5 keeps that of v1.4 for clocks) and the same open text recognition, with one more head of about
3 MB:

1. **Hands as directions.** On the dial cut-out the head marks the centre and the 12, 3, 6 and 9 marks, and
   says for each of 360 directions around the centre whether a hand lies along it and how long it is. The
   hands are the peaks over the directions: a single soft-argmax would average two or three hands into one.
2. **Upright by the numerals.** On real photos clocks are turned in the frame, and the hands' angles read as
   they are give the wrong time even when the hands are found. The text recognition reads the dial's
   numerals; two that agree give the turn, four the tilt; with fewer, no correction is made.
3. **A second, tighter cut-out** where the face the head found is small: the dial head, which learnt from
   gauges, often takes the whole clock case with its pendulum.
4. **The two strongest hands.** On real photos a third or fourth peak is more often a pendulum or an
   ornament than a second hand, so the hour and minute come from the two strongest peaks and no second is
   given.
5. **Real clocks in training,** with the 12, 3, 6 and 9 marks: generated clocks (`generator/synth_clocks.py`)
   and the clocks of the dataset (§7).
6. **Three reads** with the dial box slightly moved; the time most reads agree on within a minute is kept.

On the same questions as Gemini 2.5 Pro and GPT-5, scored with the benchmark's rule:

| MeasureBench, real photos | rule | this reader | Gemini 2.5 Pro | GPT-5 |
|---|---|---|---|---|
| clocks (118) | time right | **55 (46.6%)** | 24 (20.3%) | 12 (10.2%) |
| all dial questions (711), clocks included | value and unit right | **287 (40.4%)** | 224 (31.5%) | 130 (18.3%) |

![Figure 9. MeasureBench's clocks for all three systems, by what the question asks: the minute, or the second (the reader answers h:mm).](figures/clocks-measurebench.png)

The reader is right on 39 of the 67 clocks asked to the minute and 16 of the 51 asked to the second (it
answers `h:mm`, which the rule reads as `h:mm:00`). On all 711 dial questions it is now ahead of Gemini 2.5
Pro: right only here on 160, only Gemini on 97 (p < 0.001), where v1.3 was on par. It is also ahead of
TriSCA [9], on par with GPT-5.4 and behind Gemini 3.1 Pro and Doubao-Seed-2.0-Pro (§2.3). Some clock rules
were chosen while looking at MeasureBench's clocks (the second cut-out came from its misses), so this
number favours the reader.

**A cleaner check: TickTockVQA.** Its test split [44] (measurement only; nothing here learnt from it):
4,815 of its 5,247 photos, leaving out 432 that touched a choice (our own labelled clocks, and the COCO
clocks the orientation rules were compared on). The hour right and the minute within one: 24.9%; within
two minutes, the paper's tolerance: 28.3%. On the whole test split within two minutes the paper reports
18.54% for the clock reader of Yang et al. [8], 1.05% to 6.04% for vision-language models as they are, and
46.22% for its best fine-tuned one. The later rules (two hands, three reads) were chosen on its OpenImages
and COCO photos; the film frames (1,244) touched no choice: 33.1% within one minute, 37.1% within two. By
kind, wall clocks are read best (28.6% within one minute), tower clocks (13.3%) and wristwatches (13.6%)
worst.

![Figure 10. TickTockVQA's test split within two minutes: this reader, never trained on it, next to the numbers its paper reports for the whole split.](figures/clocks-ticktock.png)

On the 30 real clocks held out when the clock head was trained, 12 are read right (the hour, and the minute within
one; the time as labelled by Yang et al. [8], used here only to check). Fig. 11 shows six of them, three right and three
wrong, with what the reader found.

![Figure 11. Reads on clocks held out from training: the centre (green), the 12, 3, 6 and 9 marks (blue), the two strongest hands (red, orange) and the numerals read (yellow); credits under each photo.](figures/clocks-examples.jpg)

**What did not help.** A head that also says which hand each direction holds (hour, minute or second), to
give the second back: worse on everything but the film frames. Turning the dial upright by the head's own
12, 3, 6 and 9 marks, and moving the centre to where its 12-6 and 3-9 lines cross: both worse than the
numerals alone. A lower threshold for the hand peaks helped a little with one read and is not yet measured
with three.

### 5.5 The dial box on real photos, and one more scale step (v1.5)

v1.5 was planned to read the main needle where a gauge has two, and the right one of two scales. A needle
head built like the clock head (directions around the centre, with a role per peak) helped on the development
photos but not on MeasureBench, and not on top of the change below; it was left out. The development photos are
the dataset's 112 with a second pointer or two scales (§7), which no head trained on; the choices below were made
on them, so their numbers favour v1.5. Two changes went in:

1. **The dial box learnt from real photos.** The dial head had seen only drawn and generated dials. Fine-tuned
   on the dial boxes of the dataset's other real photos, it puts the needle within 5° of the labelled tip on 43.8%
   of the 112 (from 33.9%), and the reading within 2% of the scale on 47.6% of those that have one (from 36.5%). Clocks
   keep the first dial head, which their rules were chosen with.
2. **One more scale step past the numbers.** Where the zero is not read, the reader extended its line through
   the lowest numbers; near zero that reads too high, since many scales are compressed at their start. Now a
   needle below the lowest read number, when that number is one or two scale steps, is read on the line from the
   scale's low end found by the point head; and the side of the gap between the scale's ends is judged from
   where the reader's own line puts zero. Designed on the 277 photos then taken as labelled in full by a person
   (§7): right within 2% of the scale on 96 instead of 87; on the 110 of them the point head never trained on, 21
   instead of 20. 65 of those 277 readings later turned out to be the reader's own pre-labels (§7), so this count
   is no clean check; the benchmark rows below are.

| set | rule | v1.4 | v1.5 |
|---|---|---|---|
| development photos (112) | needle within 5° of the labelled tip | 33.9% | **43.8%** |
| MeasureBench real, single-needle (546) | value right | 246 | 253 |
| MeasureBench synthetic, single-needle (330) | value right | 186 | 185 |
| MeasureBench real, all dials (711) | value and unit right | 287 | 290 |
| RPM-10K, first 600 test photos | within 1% / 2% / 5% / 10% | 16.2% / 27.0% / 41.7% / 50.0% | 14.2% / 26.0% / 42.8% / 53.2% |
| Meter_Reading test (302) | within 2% / 5% | 90.7% / 96.7% | 90.7% / 97.4% |

Only the development photos move clearly; on the benchmarks the differences are within noise. With the new dial
box alone, 58 of the 546 are right only with it and 54 only with the old one. It finds more gauges roughly and
fewer exactly: on RPM-10K within 1% of the scale this build reads 14.2%, below Gemini 2.5 Pro's 15.8% (v1.4:
16.2%). The scale step is no clearer: on v1.5's answers it adds 3 of the 546, on v1.4's it would have taken 3
away.

**Fuel gauges** (0 of 14 by the numbers, §5.3) were tried too. A rule that reads the needle between the E and F
marks is right on 81 of 85 fuel gauges labelled by Claude helpers, with their pivot, tip and marks, and on 26
of 86 with the reader's own: the dial box and the points are off on these dials. Dial and point heads fine-tuned on 56 of them
read 6 of 20 held-out ones right, against 7 for the rule on the reader's own points, so they did not go in.

### 5.6 Rules on top of the answer, and the scale work that did not pass (v1.6)

v1.6 was planned to read scales better: the right one of two scales, a scale read from part of its numbers, fuel
gauges. Every rule was written down with its threshold before it was counted, and none of the scale changes passed:
taking the outer ring of numbers where there are two (12 instead of 14 right on the development half), the number head
fine-tuned on generated dials with a second, labelled scale (no change on the 63 two-scale photos), reading a needle at
rest as the scale's start (better on the dataset's photos, 253 → 245 on MeasureBench), fuel heads on 93 labelled fuel
gauges (as good as the rule, not better), and the needle line searched in the photo's own pixels (worse on RPM-10K
within 2%).

Then we looked at where the reader misses on MeasureBench. Its gross misses (more than 30% of the scale off) are
mostly numbers read wrong (".5" read as 5, "½" as 12, another scale's numbers), a printed multiplier missed or misread
("x1000 r/min" as x100, "x10⁻¹" as x10), the needle's tail taken for its tip, or another instrument in the photo. What
went in, all on top of v1.5's answer, with v1.5's models:

1. **From the question**, which MeasureBench asks with every photo and the two models also get: a tachometer's printed
   multiplier set by its highest scale number; "x10⁻¹" read as a tenth; a unit note such as "bar=kPa x100" not taken
   for a multiplier; a fuel gauge read by its 0 and 1 marks along the short arc, or by its printed E, ½ and F.
2. **From the picture**: no answer below 0 on a scale printed without a minus. Such an answer came from reading the
   needle across the scale's gap; it is read past the last number instead.

| set | rule | v1.5 | v1.6 |
|---|---|---|---|
| MeasureBench real, single-needle (546) | value right | 253 (picture alone) | **273** (with the question) |
| the same, from the picture alone | value right | 253 | 256 |
| MeasureBench synthetic, single-needle (330) | value right | 185 | 186 |
| MeasureBench real, all dials (711) | value and unit right | 290 | 298 |
| RPM-10K, first 600 test photos | within 1%, 2%, 5%, 10% of the scale | 14.2% / 26.0% / 42.8% / 53.2% | 14.2% / 26.2% / 43.0% / 53.0% |

The rules were written after looking at 98 of the 546 photos. They gained 4 on the other 448 and 16 on those 98, and
turned none of the other 448 wrong, so the 546 number favours v1.6 by up to 16. The numbers are v1.5's saved reads
recounted with the rules; the models were not run again.

What limits the reader now is precision. The five reads of one photo, with the dial box moved by up to 6%, disagree by
a median 0.7% of the scale where they read the same numbers and by 3.7% where they read different ones, and they read
different ones in 60% of the pairs. At least one of the five reads is right on 368 of the 546. That is where v1.7 starts
(§10).

## 6. Analysis

### 6.1 Where the reader beats Gemini 2.5 Pro, and where it loses

The two make different mistakes: on 229 of the 546 photos only one of them is right, and at least one is
right on 334 (61%). The reader wins where the needle and the numbers are clear but the scale is unusual
(panel meters, two needles, scales in MPa, several rings), where large models tend to answer a round
number. It loses where there are no numbers to read (fuel gauges), where a multiplier is printed small,
where two scales share the dial, and on near misses of one division.

![Figure 12. The reader right, Gemini 2.5 Pro wrong. The panel on each photo shows the true value and each system's answer; credits under each photo.](figures/examples-ours-right.jpg)

![Figure 13. Gemini 2.5 Pro right, the reader wrong; credits under each photo.](figures/examples-gemini-right.jpg)

### 6.2 Where the misses are

On 191 real photos labelled fully by a person: with the person's pivot and tip, reading by the
recognised numbers gets 68 right; with the person's scale ends and their values, 124. About half the
remaining loss is the needle tip, half the scale's numbers and ends. Looking at 37 misses by eye
(fuel gauges aside): about 20% read a second needle or a set-point marker, about 35% put the tip 1–3% of
the scale from the true one; panel meters with the pivot under a cover are the hardest.

### 6.3 Confidence

How far the five reads spread, in steps of the scale, is the best sign of a right answer we have, and it
costs nothing once the reader reads five times. Answering only on the photos whose reads agree best,
nothing fitted:

| set (right as the set scores) | all photos | most agreeing half | most agreeing fifth | AUC |
|---|---|---|---|---|
| MeasureBench real, 546 single-needle | 45.1% | 64.1% | 74.3% | 0.75 |
| MeasureBench synthetic, 330 single-needle | 56.4% | 74.5% | 80.3% | 0.75 |
| RPM-10K, first 600, within 1% | 16.2% | 24.7% | 39.2% | 0.73 |
| Meter_Reading test, 302, within 2% | 90.7% | 97.4% | 96.7% | 0.80 |

The released router, trained only on drawn frames, separates less well on photos (AUC 0.67 on
MeasureBench's real photos), and adding its confidence to the agreement does not help there (0.74). It
answers on its own for 54% of MeasureBench photos and is right on 57% of them, against 31% on the photos
it marks "check". `read.py` prints the spread of the five reads, so a user can set their own bar.

### 6.4 What did not work

- **A learnt value head** on the points (a small transformer trained on 12,000 drawn dials): 192–202 of
  546 against 241 for plain geometry.
- **Rounding to the minor division:** worse on every set; a tip off by 1–3% of the scale is more than
  half a division.
- **Self-training with a weak teacher:** pseudo-labels of 169 photos whose reading matched dropped the
  result from 15.9% to 12.6%. A right number does not mean right points.
- **Training the last four encoder layers** with the point head on 280 real photos: a more precise tip on
  held-out photos, but 247 → 239 on MeasureBench with five reads.
- **Rectifying the dial** to a frontal view with a rim head: worse, as the rim head was imprecise.
- **Unwrapping the dial, the pivot from the ticks, reading by tick marks, a 7B VLM for the numbers**
  (Qwen2.5-VL-7B, 4-bit: 51 against 73 right for our recogniser).
- **Stopping early** when the first two reads agree (within 1% of the scale span), the rule fixed
  before looking: the first two agree on fewer than half the real photos, so it saves about a fifth of
  the time (9.6 → 7.6 s a photo on MeasureBench, where it reads 249 against 246), and loses 4 to 6 right
  answers on the synthetic split, RPM-10K and the drawn set.
- **Clocks, the first try** (before §5.4). A head on generated clocks reads 2.5% of MeasureBench's 118 real clocks; fine-tuned on
  about 1,200 real clocks from OpenImages, it got worse. A clock has two or three similar hands and an
  ornate face, and 51 of the 118 ask for the exact second.

## 7. Dataset: Open Analog Gauge Keypoints

678 real photos of analog gauges (v1.2; v1 had 758) from [Wikimedia Commons](https://commons.wikimedia.org/) and
[Openverse](https://openverse.org/), free licences only (CC0, public domain, CC BY, CC BY-SA), authors
credited per photo. **Why a new set:** real gauge photos with needle keypoints were published before, but
Pointer-10K [20] is non-commercial (CC BY-NC-SA 4.0) and the CC BY 4.0 sets on Roboflow Universe [21] do
not record where each photo comes from; the others are synthetic, closed or without a licence. Here every
photo has its author, licence and source page recorded, each a free licence chosen by its author. Real photos
matter: a reader trained on drawn gauges alone read 2.2% of MeasureBench's real dials. Each has the needle pivot, the needle tip and the
dial box; 213 also have the scale ends, the lowest and highest numbers and the reading. Photos that look
like a MeasureBench image (perceptual hash), and the Commons files MeasureBench took, were removed.

**Clocks (v1.1).** 297 photos of analog clocks with the centre, the hand tips and the face box: 154 from
OpenImages (the OpenImages clocks of Yang et al. [8], CC BY 2.0, each author credited), labelled by the
person or by Claude, and 143 from Wikimedia Commons, labelled by Claude helpers from pixel grids, 141 of them
with the 12, 3, 6 and 9 marks. On the person's clocks mixed in as hidden checks, the helpers' centre was
within 3.6 px and the hour hand within 1.7° (medians). 149 of the OpenImages clocks are in TickTockVQA's
test split and are flagged, so they can be left out when measuring there.

**Labelling.** Round one: 300 photos pre-labelled by the reader; a person checked each in a web page and
dragged the wrong points (Fig. 14). The page keeps a streak and gives ranks, from Trainee to Chief
Metrologist. Rounds two and three: photos screened (is it an analog gauge of the named kind?), then
labelled partly by the person and partly by Claude by eye, blind (no model pre-labels and no human labels
in view), from a pixel grid over the photo and zoomed windows around the pivot and the tip. On photos the
person had labelled and Claude had not seen, the needle direction agreed within 0.1–4.5°. 245 photos are
labelled by the person, 433 by Claude, with Claude's confidence per photo.

**v1.2.** Round one had a flaw we found only later. In the page, the key that flags "not a single needle gauge" also
saved the reader's pre-labels unchanged, and v1 released those photos as labelled by the person. v1.2 removes 35
photos that show no needle gauge at all and 44 whose points or reading were the reader's pre-label; of 47 such
photos the person labelled 7 again from scratch, with no pre-labels shown. Every reading in the set is now the
person's own. The heads of this release learnt from v1.1.

![Figure 14. The labelling page: Enter approves the marks, or drag the wrong one. Photo in the screenshot: "Manometer mit CO2 Flasche" by Lupus in Saxonia, CC BY-SA 4.0.](figures/labeling-page.png)

## 8. Discussion: one small base, many heads

The idea behind this work is broader than gauges: most tasks need small models. One small base, many
tiny heads, and a router that knows when to hand off. Here the base is a frozen 93M encoder, each head is
about 3 MB, and the whole reader, clocks included, is ahead of Gemini 2.5 Pro on dials, locally, with no per-gauge setup.

We tried to measure this both ways, and it breaks in clear places: a frozen base memorises a hundred
real photos instead of learning from them; clocks needed a head of their own and still miss the second; the newest large models are ahead on the
real-world split as a whole. And the reader is a pipeline of heads, geometry and rules, written by hand.
That is what made it work, and it is also its limit.

## 9. Limitations

- Single-needle dials, round or panel, and clocks (the hour and minute, no second yet); multi-needle
  dials, linear scales and digital displays are out of scope.
- The clock rules were chosen partly on MeasureBench's clocks and on TickTockVQA's OpenImages and COCO
  photos; its film frames are the clean clock check.
- The rules were chosen while looking at MeasureBench's misses, so the real-world number is optimistic;
  the synthetic split is the clean one. v1.6's rules were written after looking at 98 of the 546 photos (§5.6).
- Two scales on one dial and second needles are the most common systematic misses.
- About 10 s per photo with five reads on MLX (Apple silicon). A PyTorch backend runs the same weights
  on the CPU of any system, about 33 s per photo; its answers are close to, not identical with, the MLX
  build's, and every number here is the MLX build's.

## 10. Next

This text describes v1.6 of the repository (v1.4 added the clocks, §5.4; v1.5 the dial box on real photos, §5.5; v1.6
rules on top of the answer, §5.6), which grows in tagged versions; earlier tags stay available. Next, v1.7 makes the
reading more precise, for 60% to 65% of the 546: one set of scale numbers for all five reads, a better choice among the
reads, and the scale's long ticks under its numbers; v1.8 aims at 75% to 80%; v1.9 reads linear scales. v2.0 distils the
reader into one small model that answers from the photo and the question alone, with no hand-written code: a student
(SmolVLM-256M) learns from generated dials and from the reader's confident answers on open photos, and is measured
against the reader on the same sets.

## 11. Release

- Code and weights: [open-gauge-reader](https://github.com/denys-cherniavskyi/open-gauge-reader),
  Apache-2.0 (31.1 MB of weights; the base encoder downloads from Hugging Face).
- Dataset: [Open Analog Gauge Keypoints](https://huggingface.co/datasets/denys-cherniavskyi/open-gauge-keypoints).
- Demo: a [Hugging Face Space](https://huggingface.co/spaces/denys-cherniavskyi/open-gauge-reader) reads a photo
  in the browser, with the PyTorch backend on a CPU.
- Our answer to every MeasureBench question (711 real, 330 synthetic) is in `answers/`, to compare with this
  reader question by question; `evaluation/reproduce.sh` reruns the evaluations behind the numbers here.
- Checked on every push (GitHub Actions): tests (`pytest`, and `pytest -m slow`, which reads two photos with
  PyTorch on the CPU), ruff, and [osaudit](https://github.com/ASSERT-KTH/osaudit), which traces every number
  of this text and of the README to `audit/paper_numbers.json`, or marks the reason it is not ours.
- Every part learnt only from open data: Meter_Reading (Apache-2.0), our generated dials and clocks and the
  open photos. Nothing was trained on MeasureBench (only measured), on RPM-10K or on TickTockVQA.
- Licences: the code and weights are Apache-2.0; this text and the charts CC BY 4.0; the figures with
  photos CC BY-SA 4.0, with each photo's author and licence printed under it. Only MeasureBench photos
  under a free licence are shown: most of its real photos are video frames, which we do not reproduce.
  The figures use the Inter and DejaVu Sans fonts (open licences); the dial generator drew its training
  images with fonts installed on our Mac, and neither those fonts nor the images are distributed.

## Acknowledgements

Built over four days (23–26 November 2026) on one laptop, with [Claude](https://www.anthropic.com/claude)
(Anthropic) as the coding partner and the second labeller.

## References

1. F. Lin, Y. Liu, H. Xu, C. Yue, Z. He et al. (BAAI FlagEval Team). *Do Vision-Language Models Measure Up?
   Benchmarking Visual Measurement Reading with MeasureBench.* CVPR 2026. [arXiv:2510.26865](https://arxiv.org/abs/2510.26865);
   [project page](https://flageval-baai.github.io/MeasureBenchPage/); [data](https://huggingface.co/datasets/FlagEval/MeasureBench).
2. F. Wang, C. Weng, X. Wang, Z. Chen, Z. Zhao, J. Tang. *DialBench: Towards Accurate Reading Recognition
   of Pointer Meter using Large Foundation Models.* arXiv preprint, 2025. [arXiv:2511.21982](https://arxiv.org/abs/2511.21982);
   [code and RPM-10K](https://github.com/Event-AHU/DialBench).
3. B. Howells, J. Charles, R. Cipolla. *Real-Time Analogue Gauge Transcription on Mobile Phone.* CVPR
   Workshops 2021, pp. 2369–2377. [Paper](https://openaccess.thecvf.com/content/CVPR2021W/MAI/html/Howells_Real-Time_Analogue_Gauge_Transcription_on_Mobile_Phone_CVPRW_2021_paper.html).
4. M. Reitsma, J. Keller, K. Blomqvist, R. Siegwart. *Under Pressure: Learning-Based Analog Gauge Reading
   in the Wild.* ICRA 2024. [arXiv:2404.08785](https://arxiv.org/abs/2404.08785);
   [code](https://github.com/ethz-asl/analog_gauge_reader).
5. J. Leon-Alcazar, Y. Alnumay, C. Zheng, H. Trigui, S. Patel, B. Ghanem. *Learning to Read Analog Gauges
   from Synthetic Data.* WACV 2024. [arXiv:2308.14583](https://arxiv.org/abs/2308.14583).
6. E. Milana, A. Ramírez-Agudelo, A. Estevam Schmiedt et al. *Autonomous Reading of Gauges in Unstructured
   Environments* (GAUREAD). Sensors 22(17):6681, 2022. [doi:10.3390/s22176681](https://doi.org/10.3390/s22176681).
7. uhyon. *mv2npp-gauge-reading.* [GitHub](https://github.com/uhyon/mv2npp-gauge-reading), MIT, 2026.
8. C. Yang, W. Xie, A. Zisserman. *It's About Time: Analog Clock Reading in the Wild.* CVPR 2022.
   [arXiv:2111.09162](https://arxiv.org/abs/2111.09162); [code](https://github.com/charigyang/itsabouttime).
9. Y. Hu, G. Li, Y. Lan, Q. Yu, Z. Yang, J. Jing et al. *State Beyond Appearance: Diagnosing and Improving State
   Consistency in Dial-Based Measurement Reading* (TriSCA). arXiv preprint, 2026. [arXiv:2604.26614](https://arxiv.org/abs/2604.26614).
10. A. Mueez, A. Baranwal, J. Chaj-Mejia, G. Bhatia, J. T. Voelker, S. Vyas. *Vision-Language Models for
    Analog Gauge Reading: An Empirical Study of Specialization, Transfer and Reliability.* arXiv preprint, 2026.
    [arXiv:2608.17723](https://arxiv.org/abs/2608.17723).
11. J. Gallagher. *Turn Analog Dials into Digital Data with Computer Vision.* Roboflow blog, 2022
    ([link](https://blog.roboflow.com/read-analog-dials-computer-vision); a formula fitted per gauge);
    LiLz Gauge (setup per gauge by the user). Neither publishes accuracy.
12. C. Shen, X. Li, Y. Zhou, J. Yao, H. Guan, Z. Wang et al. *InSituMeasure: Probing Situated Measurement Grounding
    in Industrial Scenes with Multimodal Large Language Models.* arXiv preprint, 2026. [arXiv:2609.04014](https://arxiv.org/abs/2609.04014).
13. goodcoffee. *Meter_Reading.* Hugging Face dataset, 2024. [Hugging Face](https://huggingface.co/datasets/goodcoffee/Meter_Reading), Apache-2.0.
14. Hugging Face. *SmolVLM-256M-Instruct* [19]. Model, 2025. [Model](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), Apache-2.0;
    the MLX copy used here: [mlx-community/SmolVLM-256M-Instruct-bf16](https://huggingface.co/mlx-community/SmolVLM-256M-Instruct-bf16).
15. RapidAI. *RapidOCR* (rapidocr-onnxruntime 1.4.4, 2025). [GitHub](https://github.com/RapidAI/RapidOCR) (PaddleOCR models on ONNX Runtime).
16. X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer. *Sigmoid Loss for Language Image Pre-Training* (SigLIP).
    ICCV 2023. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343).
17. A. Hannun, J. Digani, A. Katharopoulos, R. Collobert. *MLX: Efficient and flexible machine learning on
    Apple silicon.* 2023. [GitHub](https://github.com/ml-explore/mlx).
18. Blaizzy and contributors. *mlx-vlm: vision-language models on MLX* (version 0.7.11, 2026). [GitHub](https://github.com/Blaizzy/mlx-vlm).
19. A. Marafioti, O. Zohar et al. *SmolVLM: Redefining small and efficient multimodal models.* arXiv preprint, 2025.
    [arXiv:2504.05299](https://arxiv.org/abs/2504.05299).
20. Z. Dong, Y. Gao, Y. Yan, F. Chen. *Vector Detection Network: An Application Study on Robots Reading
    Analog Meters in the Wild.* IEEE Transactions on Artificial Intelligence 2(5), 2021.
    [arXiv:2105.14522](https://arxiv.org/abs/2105.14522); Pointer-10K: [code and data](https://gitee.com/cnjanus/VectorDetectionNetwork), CC BY-NC-SA 4.0.
21. Roboflow Universe gauge keypoint sets, CC BY 4.0, for example
    [ahns-workspace/gauge-mzcnz](https://universe.roboflow.com/ahns-workspace/gauge-mzcnz) (10,001 images) and
    [hustlegrad/analog-gauge-reading-v4tii](https://universe.roboflow.com/hustlegrad/analog-gauge-reading-v4tii) (326 images); read on 27 November 2026.
22. M. L. Baird. *GAGESIGHT: A Computer Vision System for Automatic Inspection of Instrument Gauges.*
    IEEE TPAMI 5(6):618–621, 1983. [doi:10.1109/TPAMI.1983.4767451](https://doi.org/10.1109/TPAMI.1983.4767451).
23. C. R. Dyer. *Gauge Inspection Using Hough Transforms.* IEEE TPAMI 5(6):621–623, 1983.
    [doi:10.1109/TPAMI.1983.4767452](https://doi.org/10.1109/TPAMI.1983.4767452).
24. R. Sablatnig, W. G. Kropatsch. *Automatic Reading of Analog Display Instruments.* ICPR 1994,
    vol. 1, pp. 794–797. [doi:10.1109/ICPR.1994.576447](https://doi.org/10.1109/ICPR.1994.576447).
25. F. Corrêa Alegria, A. Cruz Serra. *Automatic Calibration of Analog and Digital Measuring Instruments
    Using Computer Vision.* IEEE Trans. Instrumentation and Measurement 49(1):94–99, 2000.
    [doi:10.1109/19.836317](https://doi.org/10.1109/19.836317).
26. M. K. Gellaboina, G. Swaminathan, V. G. Venkoparao. *Analog Dial Gauge Reader for Handheld Devices.*
    IEEE ICIEA 2013, pp. 1147–1150. [doi:10.1109/ICIEA.2013.6566539](https://doi.org/10.1109/ICIEA.2013.6566539).
27. J. Chi, L. Liu, J. Liu, Z. Jiang, G. Zhang. *Machine Vision Based Automatic Detection Method of
    Indicating Values of a Pointer Gauge.* Mathematical Problems in Engineering 2015, 283629.
    [doi:10.1155/2015/283629](https://doi.org/10.1155/2015/283629).
28. C. Zheng, S. Wang, Y. Zhang, P. Zhang, Y. Zhao. *A Robust and Automatic Recognition System of Analog
    Instruments in Power System by Using Computer Vision.* Measurement 92:413–420, 2016.
    [doi:10.1016/j.measurement.2016.06.045](https://doi.org/10.1016/j.measurement.2016.06.045).
29. H. Gao, M. Yi, J. Yu, J. Li, X. Yu. *Character Segmentation-Based Coarse-Fine Approach for Automobile
    Dashboard Detection.* IEEE Trans. Industrial Informatics 15(10):5413–5424, 2019.
    [doi:10.1109/TII.2019.2905662](https://doi.org/10.1109/TII.2019.2905662).
30. J. S. Lauridsen, J. A. G. Grassmé, M. Pedersen, D. G. Jensen, S. H. Andersen, T. B. Moeslund. *Reading
    Circular Analogue Gauges using Digital Image Processing.* VISAPP 2019, pp. 373–382.
    [doi:10.5220/0007386003730382](https://doi.org/10.5220/0007386003730382).
31. Z. Li, Y. Zhou, Q. Sheng, K. Chen, J. Huang. *A High-Robust Automatic Reading Algorithm of Pointer
    Meters Based on Text Detection.* Sensors 20(20):5946, 2020. [PMC7589492](https://pmc.ncbi.nlm.nih.gov/articles/PMC7589492/).
32. Y. Liu, J. Liu, Y. Ke. *A Detection and Recognition System of Pointer Meters in Substations Based on
    Computer Vision.* Measurement 152:107333, 2020. [doi:10.1016/j.measurement.2019.107333](https://doi.org/10.1016/j.measurement.2019.107333).
33. L. Zuo, P. He, C. Zhang, Z. Zhang. *A Robust Approach to Reading Recognition of Pointer Meters Based on
    Improved Mask-RCNN.* Neurocomputing 388:90–101, 2020. [doi:10.1016/j.neucom.2020.01.032](https://doi.org/10.1016/j.neucom.2020.01.032).
34. S. Dumberger, R. Edlinger, R. Froschauer. *Autonomous Real-Time Gauge Reading in an Industrial
    Environment.* IEEE ETFA 2020. [doi:10.1109/ETFA46521.2020.9211895](https://doi.org/10.1109/ETFA46521.2020.9211895).
35. Y. Shu, S. Liu, H. Xu, F. Jiang. *Read Pointer Meters in Complex Environments Based on a Human-like
    Alignment and Recognition Algorithm.* [arXiv:2302.14323](https://arxiv.org/abs/2302.14323), 2023.
36. J. Sun, Z. Huang, Y. Zhang. *A Novel Automatic Reading Method of Pointer Meters Based on Deep
    Learning.* Neural Computing and Applications 35(11):8357–8370, 2023. [doi:10.1007/s00521-022-08110-7](https://doi.org/10.1007/s00521-022-08110-7).
37. H. Fan, Y. Li. *Image Recognition and Reading of Single Pointer Meter Based on Deep Learning.* IEEE
    Sensors Journal 24(15):25163–25174, 2024. [IEEE Xplore](https://ieeexplore.ieee.org/document/10571813/).
38. G. Salomon, R. Laroca, D. Menotti. *Deep Learning for Image-based Automatic Dial Meter Reading: Dataset
    and Baselines.* IJCNN 2020. [arXiv:2005.03106](https://arxiv.org/abs/2005.03106).
39. W. Zhao, L. Bellamy, Y. Tu, J. Wang. *Type-Balanced Federated Learning for Visual Analog Meter Reading.*
    [arXiv:2609.31998](https://arxiv.org/abs/2609.31998), 2026.
40. Q. Mu, J. Zheng. *StateBind: Exposing the Symbol-to-State Binding Gap in Visual Measurement.*
    [arXiv:2611.28118](https://arxiv.org/abs/2611.28118), 2026.
41. J. Jin et al. *Tiny Scales, Great Challenges: The Limits of Multimodal LLMs in Scale Recognition.*
    ACL 2026, pp. 40619–40632. [ACL Anthology](https://aclanthology.org/2026.acl-long.1887/).
42. T. Fu, F. J. Santos-Martín, J. Conde, E. Merino-Gómez et al. *Lost in Motion: Vision Language Models
    Fail the Dynamic Gauges Test.* [arXiv:2604.22829](https://arxiv.org/abs/2604.22829), 2026.
43. R. Saxena, A. P. Gema, P. Minervini. *Lost in Time: Clock and Calendar Understanding Challenges in
    Multimodal LLMs.* [arXiv:2502.05092](https://arxiv.org/abs/2502.05092), 2025.
44. J. Choi, J. W. Lee, S. You, J. Lee. *It's Time to Get It Right: Improving Analog Clock Reading and
    Clock-Hand Spatial Reasoning in Vision-Language Models.* [arXiv:2603.08011](https://arxiv.org/abs/2603.08011), 2026.
