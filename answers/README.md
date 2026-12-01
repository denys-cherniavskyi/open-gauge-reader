# This reader's answer to every MeasureBench question

[MeasureBench](https://github.com/flageval-baai/MeasureBench) publishes Gemini 2.5 Pro's and GPT-5's
answer to every question; these are ours, from the released build (five reads for gauges, three for
clocks, RapidOCR, the MLX backend), so anyone can compare with this reader question by question and run paired tests. Only
question ids and our answers: no question text, no images.

| file | questions | what each line holds |
|---|---|---|
| `measurebench_real.jsonl` | all 711 dial questions of the real-world split | `question_id`; `read` (false for one ammeter the reader does not read: counted wrong); `value` and `unit`, the answer to the question (for the 118 clocks, the time as `h:mm` and no unit); `right_value_picture_only`, `right_value`, `right_value_and_unit`; `decision` and `reads_spread_steps` (single-needle photos) |
| `measurebench_synthetic.jsonl` | the 330 single-needle dials of the synthetic split | `question_id`, `value`, `right_value`, `decision`, `reads_spread_steps` |

- `value` is rounded to a tenth of the scale step. It uses the question, as the models compared see it too
  (v1.6, `reader/question_hints.py`): a tachometer's multiplier from its highest scale number, "x10⁻¹" and unit
  notes, fuel gauges by their marks. `right_value_picture_only` is the photo alone; `right_value` (with the question)
  is the README's headline since v1.6.
- `unit` comes from `reader/units.py`; `right_value_and_unit` is MeasureBench's own rule (the value
  inside the interval, one of the accepted units inside the answer).
- Clocks are right by MeasureBench's rule for times (the first `h:mm[:ss]` of the answer inside the
  interval; `h:mm` counts as `h:mm:00`). The clock reader gives no second yet.
- `decision` is the router's `answer` or `check`; `reads_spread_steps` is how far the five reads
  differ, in steps of the scale (§6.3 of [docs/story.md](../docs/story.md)).

Totals of v1.6, the same as the README: real photos, 546 single-needle, value 256 from the picture alone and
273 with the question, value and unit 240; the 118 clocks 55; all 711 dial questions, value 332, value and unit 298;
synthetic split, 330 single-needle, value 186. The answers of earlier versions are in the files at their tags.

Rebuilt by `evaluation/eval_measurebench.py`, `read_kind.py`, `eval_clock_reader.py` and `eval_units.py` (`evaluation/reproduce.sh`).
Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
