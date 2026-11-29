# Dial generator

`synth_dials.py` draws single-needle dials with exact labels, because each dial is drawn from them.
Most heads of the reader learnt from these pictures; the tip-window head learnt from nothing else.
It needs only NumPy and Pillow and imports nothing else from this repository.

![Generated dials with the labels the generator writes](../docs/figures/generated.jpg)

## What changes from dial to dial

- **Scale:** sweep from 80° to 310°, pivot in the middle or low (panel-meter sectors), range and step
  of the numbers (0-1.6, -1-9, 0-250, -40-120 ...), uneven printed numbers (-1, 0.8, 2.5, 4.3, 6),
  minor ticks, a second inner scale in another colour, coloured bands.
- **Print:** fonts, numbers inside or outside the tick ring, upright or turned along the scale, units
  and other text near the pivot ("Cl. 1.6", "DN63": text with digits that are not scale numbers).
- **Needle:** shape and colour; with `--second-needle-share` a second, thinner pointer; with
  `--real-markers` the colours of real gauges (dark main needle, red or orange set-point and drag
  pointers).
- **Panel meters** (`--panel-share`): a rectangular face, the pivot at the bottom and often under a
  cover, a 80-100° sector.
- **Scene:** background, tilt and turn, size and place in the frame, light, glare, blur, noise, JPEG.

## Use

```bash
python generator/synth_dials.py --out data/synth --count 3000 --seed 0 --panel-share 0.3 --second-needle-share 0.3
```

About 0.25 s per dial on one core (`--workers` runs several). Output: `images/*.jpg` (1024x1024) and
`train.jsonl`, `valid.jsonl`, `test.jsonl` (80 / 10 / 10 %), one line per dial:

| field | meaning |
|---|---|
| `points` | in image pixels: `center` (pivot), `tip`, `min_end` / `max_end` (outer ends of the lowest and highest ticks), `label_min` / `label_second` / `label_max` (centres of those printed numbers) |
| `value`, `low`, `high` | the reading and the range |
| `labels` | every printed number: text, value, place |
| `ticks` | every tick: value, major or minor, its two ends |
| `face_box` | the dial face: x, y, width, height |
| `unit`, `marker_tips`, `style` | the printed unit, the tips of any set-point pointers, how the dial was drawn |

**Fonts.** `--fonts DIR` takes a folder of .ttf / .otf files. Without it the generator uses the
system's: the macOS fonts listed in the script (the ones the released weights were trained with),
else common Linux or Windows fonts, else Pillow's built-in font. Any font works for training; with
open fonts (SIL OFL, Apache, Ubuntu Font Licence) you can also publish the pictures. The figure above
was drawn with Inter, Ubuntu, DejaVu Sans, Roboto and Open Sans.

## The batches the released weights learnt from

| batch | command (on macOS, default fonts) | used by |
|---|---|---|
| `data/synth`, part 1 | 3,000 round dials, seed 0, drawn by an earlier version of the generator (before panel meters); the current code does not redraw them exactly | dial, 4-point and 7-point heads, number map and needle line, tip window, number reader |
| `data/synth`, part 2 | `--out data/synth --count 1200 --seed 1 --panel-share 0.85 --append` | the same |
| `data/synth2` | `--out data/synth2 --count 1200 --seed 2 --panel-share 0.3 --second-needle-share 0.5` | number map and needle line, tip window, number reader |
| `data/synth3` | `--out data/synth3 --count 3000 --seed 3 --panel-share 0.3 --second-needle-share 0.3` | tip window |

Batches 2-4 come out the same with the current code (checked on samples of each), as long as the font
list is the same: a different list changes the random draws, and so every dial. The heads also learnt
from goodcoffee/Meter_Reading and, the 4-point head, from photos labelled by hand
([Open Analog Gauge Keypoints](https://huggingface.co/datasets/denys-cherniavskyi/open-gauge-keypoints)).

## Clocks

`synth_clocks.py` (v1.4) draws analog clocks the same way, from the same scene code (it imports
`synth_dials.py`): round, square or rounded faces; Arabic or Roman numerals (all twelve, only 12, 3, 6
and 9, or none), bars, dots and minute ticks; hour, minute and (in 60%) second hands of many shapes,
with the hour hand sometimes nearly as long or as thin as the minute hand, so the look does not tell the
roles; a centre cap, brand text, a date window, an alarm hand as a decoy, a wall case with a pendulum;
hand shadows, stray lines and glass glare; then background, perspective (half the clocks with corners
moved by up to a quarter of the size), turn, light, blur, noise and JPEG. The ideas (not the code) of
perspective and of many hand styles come from SynClock ([Yang et al. 2022](https://arxiv.org/abs/2111.09162)).

```bash
python generator/synth_clocks.py --profile v2 --out data/clocks-v2 --count 6000 --workers 6
```

Each line of `train.jsonl` / `valid.jsonl` / `test.jsonl`: `image`, `points` (in image pixels: `center`, the tips
`hour`, `minute`, `second` (the centre when there is no second hand), and the marks `twelve`, `three`,
`six`, `nine` on the face's edge), `face_box`, `time` (hour, minute, second), `second_hand`, `style`.
The clock head learnt from this batch (the first 4,800 of `train.jsonl`, the first 600 of `valid.jsonl`
to choose the epoch) and from the clocks of the dataset (`../training/README.md`, step 3e). `--profile v1`
draws the first, plainer batch (no perspective, no 6 and 9 marks).

