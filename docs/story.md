# Reading Analog Gauges with a Frozen 93M Encoder, Tiny Heads and Geometry

Denys Cherniavskyi · November 2026

TL;DR: A frozen 93M-parameter encoder with tiny heads, open OCR and geometry reads more analog gauges right than Gemini 2.5 Pro on the same MeasureBench photos (45% vs 35% on real single-needle dials, 56% vs 26% on unseen synthetic ones), runs on a laptop and needs no per-gauge setup. Code, weights and 758 labelled real photos are open.

## Abstract

We read analog dial gauges from photos with a frozen 93M-parameter vision encoder (the SigLIP encoder
of SmolVLM-256M), small heads of about 3 MB each, open text recognition and geometry. A 256M
vision-language model fine-tuned to answer with the reading collapses to a single answer; splitting the
task into finding the dial, marking the needle and the scale, reading the printed numbers and
interpolating works. Moving from one drawn gauge to real photos dropped accuracy to 2.2% on
MeasureBench's 546 single-needle real dials; seventeen measured steps bring it to 45.1%. On exactly the
same questions, scored with the benchmark's rule, Gemini 2.5 Pro reads 35.3% and GPT-5 20.9%; on 330
single-needle dials of the synthetic split, never used while building the reader, it reads 56.4% against
26.4% and 17.0%. On all 711 dial questions, with the unit, it is on par with Gemini 2.5 Pro (32.6% vs
31.5%) and above a 4B vision-language model fine-tuned for measurement (28.5%). Reading each photo five times with
slightly moved dial boxes is the most robust single gain we found, and the agreement of the reads
is the best confidence signal (AUC 0.78). We release the code, the weights, the labelling page, and
Open Analog Gauge Keypoints: 758 openly licensed real photos with needle keypoints, labelled by a
person and by Claude.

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
is easy to see. So it is a good place to test how far one small frozen model with tiny task heads can
go, and where it breaks.

Our contributions:

1. **A reader for unseen single-needle gauges without per-gauge setup:** a frozen 93M encoder, heads of
   about 3 MB each, open text recognition and geometry. On the same MeasureBench questions it reads
   45.1% of real single-needle dials (Gemini 2.5 Pro 35.3%, GPT-5 20.9%) and 56.4% of synthetic ones
   (26.4%, 17.0%); on all 711 dial questions with the unit it is on par with Gemini 2.5 Pro and above
   TriSCA [9], a 4B VLM fine-tuned for measurement. It runs locally, about 10 s per photo on an M1 Pro.
2. **A measured path from 2.2% to 45.1%** on 546 real photos, with the gain of each step (Fig. 1, §5.2),
   and the steps that did not work (§6.4).
3. **Repeated reads with the median** as a stabiliser and a confidence signal: five reads add 25 photos
   of 546, and on the 20% of answers the reads agree on most, 78% are right (42% on average).
4. **Open Analog Gauge Keypoints**, 758 real photos under free licences with pivot, needle tip and dial
   box, labelled by a person and by Claude, with a blind agreement check (§7), and the labelling page.
5. **Two fixes for others:** the `mlx-vlm` 0.7.11 trainer lets SmolVLM see the answer during training
   (§4.1; mlx-vlm 0.8.0 no longer does); 101 of 302 test rows of goodcoffee/Meter_Reading [13] point to the wrong image.

## 2. Related work

The decomposition we use is not new. We arrived at it on our own (our log has the order: the idea of
splitting the task came first, the papers below second), but Howells et al. [3] and Reitsma et al. [4]
were there first. What each line of work did, and what we took from it:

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

MeasureBench [1] also reports reinforcement fine-tuning (GRPO) on synthetic gauges: Qwen2.5-VL-7B goes
from 14.6% to 19.7% on real photos. Newer large models do better than the ones above, on dials too: on the
711 real dial questions (value and unit) the MeasureBench project page lists Doubao-Seed-2.0-Pro at 48.0%,
Gemini 3.1 Pro at 41.8% and GPT-5.4 at 39.5% (Gemini 2.5 Pro 31.5%, GPT-5 18.3%; read on 27 November
2026), and 41.7% and 36.1% for the first two on the whole real-world split, and InSituMeasure [12] reports 53–65% on its pressure
gauge category for the strongest models. The contrast "large models cannot read gauges" is fading; the
fair comparison is with models of a similar size and cost.

## 3. Method

![Figure 2. Reads of the release build, with Gemini 2.5 Pro's and GPT-5's answers to the same questions in the panel. On the dial: green pivot, red tip, yellow numbers read. Only MeasureBench photos under a free licence; credits under each photo.](figures/examples.jpg)

All learnt parts share one frozen encoder: the [SigLIP](https://arxiv.org/abs/2303.15343) [16] vision
encoder of [SmolVLM-256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) [14] (93M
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
| real photos, all dial questions (711) | value and unit right | **232 (32.6%)** | 224 (31.5%) | 130 (18.3%) |

![Figure 5. The same MeasureBench questions for all three systems, scored with the benchmark's rule.](figures/same-questions.png)

On the 546 real single-needle photos the reader is right where Gemini 2.5 Pro is wrong on 141 photos, and
the other way round on 88 (paired sign test, p < 0.001). On the synthetic split the gap is wider: 121
against 22. On all 711 dial questions with the unit, the reader is on par with Gemini 2.5 Pro, not above
it: 8 questions, within one standard error (about 12). The 711 score uses the instrument kind named in
the question, as the models get it too; from the image alone an earlier build scored 213 against 229.

Two caveats. The reader's rules were chosen while looking at its misses on the real photos, so the real
numbers favour it; the synthetic split is the clean comparison. And the comparison is with the models
the benchmark published answers for; newer large models are ahead on dials as well: 48.0%, 41.8% and
39.5% on the 711 dial questions with the unit, against 32.6% here (§2).

By instrument kind (Fig. 6), the reader is ahead on pressure gauges (43% against 22%), ammeters, scales
and blood pressure gauges, close on speedometers and thermometers, and far behind on fuel gauges: 0 of
14 against Gemini's 11. A fuel gauge has "E", "½" and "F" instead of numbers, and the reader needs numbers.

![Figure 6. By instrument kind, on the same 546 real single-needle photos.](figures/by-kind.png)

The clean check by kind: wind gauges 29 of 30, ammeters 41 of 60, pressure gauges 71 of 120, scales 34 of
60, voltmeters 11 of 30, hygrometers 0 of 30: that generator draws a humidity and a temperature scale on
one dial, and the reader mixes them.

Against more models on the 711 dial questions, from the MeasureBench and TriSCA papers:

![Figure 7. MeasureBench, 711 dial questions: this reader next to the models reported in the MeasureBench and TriSCA papers.](figures/rivals-measurebench.png)

**Other sets.** Drawn gauges: 90.7% within 2%, 96.7% within 5%. RPM-10K, first 600: 16.2% within 1%,
27.0% within 2%, 41.7% within 5%.

![Figure 8. RPM-10K, within 1% of the scale: this reader (never trained on RPM-10K) next to the models in the DialBench paper.](figures/rivals-rpm.png)

**Open text recognition.** With macOS Vision instead of RapidOCR: 247 of 546 (one more) and 178 of 330 on
the clean check (eight fewer). RapidOCR alone reads more scales than macOS Vision (191 vs 159 of 546), but
in the full reader the gap is gone: the reader head and the one-row filter cover what the weaker
recogniser misses.

**Speed.** About 10 s per photo with five reads on an M1 Pro, about 2 s with one.

## 6. Analysis

### 6.1 Where the reader beats Gemini 2.5 Pro, and where it loses

The two make different mistakes: on 229 of the 546 photos only one of them is right, and at least one is
right on 334 (61%). The reader wins where the needle and the numbers are clear but the scale is unusual
(panel meters, two needles, scales in MPa, several rings), where large models tend to answer a round
number. It loses where there are no numbers to read (fuel gauges), where a multiplier is printed small,
where two scales share the dial, and on near misses of one division.

![Figure 9. The reader right, Gemini 2.5 Pro wrong. The panel on each photo shows the true value and each system's answer; credits under each photo.](figures/examples-ours-right.jpg)

![Figure 10. Gemini 2.5 Pro right, the reader wrong; credits under each photo.](figures/examples-gemini-right.jpg)

### 6.2 Where the misses are

On 191 real photos labelled fully by a person: with the person's pivot and tip, reading by the
recognised numbers gets 68 right; with the person's scale ends and their values, 124. About half the
remaining loss is the needle tip, half the scale's numbers and ends. Looking at 37 misses by eye
(fuel gauges aside): about 20% read a second needle or a set-point marker, about 35% put the tip 1–3% of
the scale from the true one; panel meters with the pivot under a cover are the hardest.

### 6.3 Confidence

The agreement of three reads with the reader's own confidence, without any fitting: on the 20% of answers
it is most sure of, 78% are right on MeasureBench (42% on average) and 57% on RPM-10K (23% on average).
The released router, trained only on drawn frames, answers on its own for 54% of MeasureBench photos and
is right on 57% of them, against 31% on the photos it marks "check".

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
- **Clocks.** A head on generated clocks reads 2.5% of MeasureBench's 118 real clocks; fine-tuned on
  about 1,200 real clocks from OpenImages, it got worse. A clock has two or three similar hands and an
  ornate face, and 51 of the 118 ask for the exact second.

## 7. Dataset: Open Analog Gauge Keypoints

758 real photos of analog gauges from [Wikimedia Commons](https://commons.wikimedia.org/) and
[Openverse](https://openverse.org/), free licences only (CC0, public domain, CC BY, CC BY-SA), authors
credited per photo. **Why a new set:** real gauge photos with needle keypoints were published before, but
Pointer-10K [20] is non-commercial (CC BY-NC-SA 4.0) and the CC BY 4.0 sets on Roboflow Universe [21] do
not record where each photo comes from; the others are synthetic, closed or without a licence. Here every
photo has its author, licence and source page recorded, each a free licence chosen by its author. Real photos
matter: a reader trained on drawn gauges alone read 2.2% of MeasureBench's real dials. Each has the needle pivot, the needle tip and the
dial box; 277 also have the scale ends, the lowest and highest numbers and the reading. Photos that look
like a MeasureBench image (perceptual hash), and the Commons files MeasureBench took, were removed.

**Labelling.** Round one: 300 photos pre-labelled by the reader; a person checked each in a web page and
dragged the wrong points (Fig. 11). The page keeps a streak and gives ranks, from Trainee to Chief
Metrologist. Rounds two and three: photos screened (is it an analog gauge of the named kind?), then
labelled partly by the person and partly by Claude by eye, blind (no model pre-labels and no human labels
in view), from a pixel grid over the photo and zoomed windows around the pivot and the tip. On photos the
person had labelled and Claude had not seen, the needle direction agreed within 0.1–4.5°. 325 photos are
labelled by the person, 433 by Claude, with Claude's confidence per photo.

![Figure 11. The labelling page: Enter approves the marks, or drag the wrong one. Photo in the screenshot: "Manometer mit CO2 Flasche" by Lupus in Saxonia, CC BY-SA 4.0.](figures/labeling-page.png)

## 8. Discussion: one small base, many heads

The idea behind this work is broader than gauges: most tasks need small models. One small base, many
tiny heads, and a router that knows when to hand off. Here the base is a frozen 93M encoder, each head is
about 3 MB, and the whole reader is on par with Gemini 2.5 Pro on dials, locally, with no per-gauge setup.

We tried to measure this both ways, and it breaks in clear places: a frozen base memorises a hundred
real photos instead of learning from them; clocks did not work; the newest large models are ahead on the
real-world split as a whole. And the reader is a pipeline of heads, geometry and rules, written by hand.
That is what made it work, and it is also its limit.

## 9. Limitations

- Single-needle dials, round or panel; clocks, multi-needle dials, linear scales and digital displays
  are out of scope.
- The rules were chosen while looking at MeasureBench's misses, so the real-world number is optimistic;
  the synthetic split is the clean one.
- Two scales on one dial and second needles are the most common systematic misses.
- About 10 s per photo with five reads; MLX only (Apple silicon).

## 10. Next

This is the first release. Next we plan to distil the reader into one small model that answers from the
photo and the question alone, with no hand-written code, and to widen it to clocks and other scales. The
code and the dataset will grow in tagged versions.

## 11. Release

- Code and weights: [open-gauge-reader](https://github.com/denys-cherniavskyi/open-gauge-reader),
  Apache-2.0 (22.7 MB of weights; the base encoder downloads from Hugging Face).
- Dataset: [Open Analog Gauge Keypoints](https://huggingface.co/datasets/denys-cherniavskyi/open-gauge-keypoints).
- Every part learnt only from open data: Meter_Reading (Apache-2.0), our generated dials and the open
  photos. Nothing was trained on MeasureBench (only measured) or on RPM-10K.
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
   of Pointer Meter using Large Foundation Models.* [arXiv:2511.21982](https://arxiv.org/abs/2511.21982);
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
9. Hu et al. *State Beyond Appearance (TriSCA).* [arXiv:2604.26614](https://arxiv.org/abs/2604.26614).
10. A. Mueez, A. Baranwal, J. Chaj-Mejia, G. Bhatia, J. T. Voelker, S. Vyas. *Vision-Language Models for
    Analog Gauge Reading: An Empirical Study of Specialization, Transfer and Reliability.*
    [arXiv:2608.17723](https://arxiv.org/abs/2608.17723).
11. J. Gallagher. *Turn Analog Dials into Digital Data with Computer Vision.* Roboflow blog, 2022
    ([link](https://blog.roboflow.com/read-analog-dials-computer-vision); a formula fitted per gauge);
    LiLz Gauge (setup per gauge by the user). Neither publishes accuracy.
12. *InSituMeasure.* [arXiv:2609.04014](https://arxiv.org/abs/2609.04014).
13. goodcoffee. *Meter_Reading.* [Hugging Face](https://huggingface.co/datasets/goodcoffee/Meter_Reading), Apache-2.0.
14. Hugging Face. *SmolVLM-256M-Instruct* [19]. [Model](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), Apache-2.0;
    the MLX copy used here: [mlx-community/SmolVLM-256M-Instruct-bf16](https://huggingface.co/mlx-community/SmolVLM-256M-Instruct-bf16).
15. RapidAI. *RapidOCR.* [GitHub](https://github.com/RapidAI/RapidOCR) (PaddleOCR models on ONNX Runtime).
16. X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer. *Sigmoid Loss for Language Image Pre-Training* (SigLIP).
    ICCV 2023. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343).
17. A. Hannun, J. Digani, A. Katharopoulos, R. Collobert. *MLX: Efficient and flexible machine learning on
    Apple silicon.* 2023. [GitHub](https://github.com/ml-explore/mlx).
18. Blaizzy and contributors. *mlx-vlm: vision-language models on MLX.* [GitHub](https://github.com/Blaizzy/mlx-vlm).
19. A. Marafioti, O. Zohar et al. *SmolVLM: Redefining small and efficient multimodal models.*
    [arXiv:2504.05299](https://arxiv.org/abs/2504.05299).
20. Z. Dong, Y. Gao, Y. Yan, F. Chen. *Vector Detection Network: An Application Study on Robots Reading
    Analog Meters in the Wild.* IEEE Transactions on Artificial Intelligence 2(5), 2021.
    [arXiv:2105.14522](https://arxiv.org/abs/2105.14522); Pointer-10K: [code and data](https://gitee.com/cnjanus/VectorDetectionNetwork), CC BY-NC-SA 4.0.
21. Roboflow Universe gauge keypoint sets, CC BY 4.0, for example
    [ahns-workspace/gauge-mzcnz](https://universe.roboflow.com/ahns-workspace/gauge-mzcnz) (10,001 images) and
    [hustlegrad/analog-gauge-reading-v4tii](https://universe.roboflow.com/hustlegrad/analog-gauge-reading-v4tii) (326 images); read on 27 November 2026.
