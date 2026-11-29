# Labelling page

The page the Open Analog Gauge Keypoints photos were checked with. It shows one photo with six marks:
the needle pivot, the needle tip, the scale start and end, and two corners of the dial box. If the
marks are right, press Enter; if not, drag a mark (a magnifier appears) or pick it with keys 1-6 and
tap where it belongs. Three fields take the lowest and highest scale number and the reading; three
flags mark "not one needle", "two scales" and "hard to see". It keeps a streak and ranks, from
Trainee to Chief Metrologist.

```bash
python labeling/make_tasks.py photos/ --out my-labels --prelabel
python labeling/server.py --dir my-labels
```

Then open http://localhost:8765. `--prelabel` lets the reader propose the marks (the reader's
environment is needed; one read per photo); without it they start in the middle. Labels are written to
`my-labels/labels.json` after every photo, one entry per photo:

```json
{"status": "approved | corrected | skipped",
 "points": {"center": [x, y], "tip": [x, y], "min_end": [x, y], "max_end": [x, y]},
 "box": [x0, y0, x1, y1], "low": 0, "high": 10, "reading": 3.4,
 "flags": {"not_single": false, "two_scales": false, "unclear": false},
 "moved": ["tip"], "seconds": 7}
```

All coordinates are pixels of the photo. The server listens on 127.0.0.1 only.

## Clocks

```bash
python labeling/make_tasks.py photos/ --out my-clocks --kind clock
python labeling/server.py --dir my-clocks
```

The same page in its clock kind. Nothing is proposed: the page names one point at a time and the person
taps it, in this order: the centre (the axis of the hands), the 12, 3, 6 and 9 marks (the middle of the
numeral or tick; on a dial without them, where they would be), then the tips of the hour, minute and
second hands. The dial box then goes round the marks and can be dragged. The four marks are what the
frontal view of a tilted or turned clock is computed from. A clock is not saved with a point missing,
unless it is flagged "not one analog clock" or "hard to see". The time field is optional: the time read
off the clock, as a check of the marks. One entry per photo:

```json
{"kind": "clock", "status": "approved | corrected | skipped",
 "points": {"center": [x, y], "twelve": [x, y], "three": [x, y], "six": [x, y], "nine": [x, y],
            "hour": [x, y], "minute": [x, y], "second": [x, y]},
 "box": [x0, y0, x1, y1], "time": "10:08:37",
 "flags": {"no_second": false, "marks_guessed": false, "not_clock": false, "unclear": false},
 "moved": ["center", "twelve"], "seconds": 21}
```

`second` is left out when "no second hand" is ticked. A task may list fewer points in `place` (the rest
are shown to check, as for gauges) and start flags in `flags`; `box_from_marks` lets the box follow the
marks.
