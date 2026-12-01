# reader: reading a gauge

Everything `read.py` needs, and nothing else. `GaugeReader` in `reader.py` is the whole reader as one
call; the scripts in `training/` and `evaluation/` put this folder on their import path.

| file | what it does |
|---|---|
| `reader.py` | `GaugeReader`: dial, points, numbers, value, five reads with the median, the router |
| `backend.py` | picks where the encoder and the heads run: MLX on Apple silicon (the measured build) or PyTorch on the CPU (`GAUGE_BACKEND=mlx` / `torch`; by default MLX when it is installed) |
| `torch_heads.py` | the PyTorch backend: the encoder and the heads with the same maths, loading the same weight files |
| `head_math.py` | what the reader does with the heads' outputs, numpy only, the same for both backends |
| `heads.py` | the MLX heads' definitions that are not in `keypoints.py`: number map and needle line, number reader, unit head, and the encoder-tail experiment (off by default) |
| `find_dial_center.py` | step 1: the dial's centre and size; `find_dial.py` is the first version (box corners), kept because this one builds on it |
| `keypoints.py` | the 4- and 7-point heads (soft-argmax over a 32x32 grid on the frozen encoder) |
| `full_pipeline.py` | the encoder's features (MLX); also the first end-to-end pipeline |
| `scale_reader.py` | text recognition (RapidOCR or macOS Vision) and the rules that keep scale numbers, including one row with a round step; the scale step past the read numbers (v1.5) and no answer below 0 on a scale without a minus (v1.6) |
| `number_marks.py` | uses the number-map head to keep and re-read scale numbers |
| `geometry.py` | the needle angle to a value, the dial cut-out, the homography; `geometry_from_numbers.py`: the pivot from the circle of numbers |
| `mult_rule.py` | printed multipliers (x10, x1000) |
| `question_hints.py` | rules on the question asked about a photo (v1.6): a tachometer's multiplier from its highest scale number, x10^-1, unit notes, fuel gauges by their marks; `read.py --question` |
| `router.py` | the router: answer or "check" from the self-checks; run as a script it fits the router |
| `units.py` | the unit of a reading: printed text, the instrument the question names, the picture's kind (`weights/units/kinds.json`), the unit head (`weights/units/`); used by `evaluation/eval_units.py` |
| `unit_rule.py` | units in the recognised text (including Cyrillic spellings) and MeasureBench's rule for value and unit |
| `metric.py` | error as a share of the scale span, the rounding to a tenth of the step |
| `ocr/` | text recognition, run in its own process: `ocr_rapid.py` (RapidOCR, in `.venv-ocr`) and `ocr.swift` (macOS Vision, optional; build it with `swiftc -O ocr/ocr.swift -o ocr/ocr`) |
| `read_scale.py` | reading three numbers with the base VLM: the old fallback, off in the release (MLX only) |

The weights are in `../weights/`; the settings of the released build are those in `../read.py`.
