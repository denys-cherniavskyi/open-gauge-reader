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
