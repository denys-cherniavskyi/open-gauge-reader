# reader: reading a gauge

Everything `read.py` needs, and nothing else. `GaugeReader` in `reader.py` is the whole reader as one
call; the scripts in `training/` and `evaluation/` put this folder on their import path.

| file | what it does |
|---|---|
| `reader.py` | `GaugeReader`: dial, points, numbers, value, five reads with the median, the router |
| `heads.py` | the heads' definitions that are not in `keypoints.py`: number map and needle line, number reader, tip window, and the encoder-tail experiment (off by default) |
| `find_dial_center.py` | step 1: the dial's centre and size; `find_dial.py` is the first version (box corners), kept because this one builds on it |
| `keypoints.py` | the 4- and 7-point heads (soft-argmax over a 32x32 grid on the frozen encoder) |
| `full_pipeline.py` | the encoder's features and the heads' self-checks; also the first end-to-end pipeline |
| `scale_reader.py` | text recognition (RapidOCR or macOS Vision) and the rules that keep scale numbers, including one row with a round step |
| `number_marks.py` | uses the number-map head to keep and re-read scale numbers |
| `geometry.py` | the needle angle to a value, the dial cut-out, the homography; `geometry_from_numbers.py`: the pivot from the circle of numbers |
| `mult_rule.py` | printed multipliers (x10, x1000) |
| `router.py` | the router: answer or "check" from the self-checks; run as a script it fits the router |
| `metric.py` | error as a share of the scale span, the rounding to a tenth of the step |
| `ocr/` | text recognition, run in its own process: `ocr_rapid.py` (RapidOCR, in `.venv-ocr`) and `ocr.swift` (macOS Vision, optional; build it with `swiftc -O ocr/ocr.swift -o ocr/ocr`) |
| `read_scale.py` | reading three numbers with the base VLM: the old fallback, off in the release |

The weights are in `../weights/`; the settings of the released build are those in `../read.py`.
