# This reader's answer to every MeasureBench question

[MeasureBench](https://github.com/flageval-baai/MeasureBench) publishes Gemini 2.5 Pro's and GPT-5's
answer to every question; these are ours, from the released build (five reads, RapidOCR, the MLX
backend), so anyone can compare with this reader question by question and run paired tests. Only
question ids and our answers: no question text, no images.

| file | questions | what each line holds |
|---|---|---|
| `measurebench_real.jsonl` | all 711 dial questions of the real-world split | `question_id`; `read` (false for 118 clocks and one ammeter the reader does not read: counted wrong); `value` and `unit`, the answer to the question; `right_value_picture_only`, `right_value`, `right_value_and_unit`; `decision` and `reads_spread_steps` (single-needle photos) |
| `measurebench_synthetic.jsonl` | the 330 single-needle dials of the synthetic split | `question_id`, `value`, `right_value`, `decision`, `reads_spread_steps` |

- `value` is rounded to a tenth of the scale step. It uses the instrument the question names, as the
  models compared see the question too: a tachometer whose printed numbers stop at 12 reads in
  thousands, and a fuel gauge is read by its own marks (`evaluation/fuel_read.py`).
  `right_value_picture_only` is the photo alone, the README's headline.
- `unit` comes from `reader/units.py`; `right_value_and_unit` is MeasureBench's own rule (the value
  inside the interval, one of the accepted units inside the answer).
- `decision` is the router's `answer` or `check`; `reads_spread_steps` is how far the five reads
  differ, in steps of the scale (§6.3 of [docs/story.md](../docs/story.md)).

Totals, the same as the README: real photos, 546 single-needle, value 246 from the picture alone and
254 with the question, value and unit 230; all 711 dial questions, value 257, value and unit 232;
synthetic split, 330 single-needle, value 186.

Rebuilt by `evaluation/eval_measurebench.py`, `read_kind.py` and `eval_units.py` (`evaluation/reproduce.sh`).
Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
