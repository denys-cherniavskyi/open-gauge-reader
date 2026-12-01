# Reproducing the numbers

Every number of the README comes from these scripts with the released weights. `reproduce.sh` runs
all of them in order; `LIMIT=5 bash evaluation/reproduce.sh` checks the whole chain on 5 photos of each
set in a few minutes. Results go to `results/`.

| script | what it measures | output |
|---|---|---|
| `eval_measurebench.py` | MeasureBench real photos (546 single-needle dials) or, with `--split synthetic_test`, the 330 single-needle dials of its synthetic split; value right by the benchmark's interval | `summary.json` (`right_rounded`), `answers.jsonl`, `overlays/` (one picture per photo: dial box, pivot, tip, numbers read) |
| `eval_drawn.py` | goodcoffee/Meter_Reading test, 302 drawn frames: error as a share of the scale span | `summary.json` (`within_2pct`, `within_5pct`) |
| `rpm_read.py` | RPM-10K test photos, error as a share of the range, as in the DialBench paper | `summary.json` (`within_1pct` ... `within_10pct`) |
| `read_kind.py` | the other dial kinds of MeasureBench's 711 dial questions (compasses, gas, electricity, flow and water meters), read the same way | `answers.jsonl` |
| `eval_units.py` | value and unit by the benchmark's rule, over the 546 single-needle photos and all 711 dial questions; the unit from `reader/units.py`, the instrument named in the question as the models also see it, fuel gauges by their own marks (`fuel_read.py`) | `summary.json`, `per_question.jsonl` (each question's value, unit, where the unit came from, right) |
| `compare_vlms.py` | Gemini 2.5 Pro and GPT-5 on the same questions: their published answers scored with MeasureBench's rule | `compare.json`, `per_question_546.jsonl` |
| `paired.py` | two runs side by side, photo by photo: how many each fixed and broke | printed |

## Data

Put it under `data/` at the repository root (it is git-ignored):

```bash
hf download FlagEval/MeasureBench data/real_world-00000-of-00001.parquet data/synthetic_test-00000-of-00001.parquet --repo-type dataset --local-dir data/mb-download
mkdir -p data/MeasureBench && mv data/mb-download/data/real_world-00000-of-00001.parquet data/MeasureBench/real_world.parquet && mv data/mb-download/data/synthetic_test-00000-of-00001.parquet data/MeasureBench/synthetic_test.parquet
```

```bash
hf download goodcoffee/Meter_Reading --repo-type dataset --local-dir data/Meter_Reading && .venv/bin/python training/prepare.py
```

- **Gemini 2.5 Pro and GPT-5 answers:** the four files `result_example/{gemini-2.5-pro,gpt-5}_{real,syth}.json`
  of the [MeasureBench repository](https://github.com/flageval-baai/MeasureBench), into `data/MeasureBench/results/`.
- **RPM-10K:** the archive linked from [DialBench](https://github.com/Event-AHU/DialBench) (about 3 GB),
  unpacked into `data/RPM-10K/`, so that `data/RPM-10K/RPM-10K/images/` and `.../labels/test.json`
  exist. Its licence is "TBD": use it for measurement only.

## What you should get

| set | number |
|---|---|
| MeasureBench real, 546 single-needle, value, with the question (`measurebench-real-q`) | 273 right (50.0%) |
| the same from the picture alone (`measurebench-real`) | 256 right (46.9%) |
| MeasureBench synthetic, 330 single-needle, value | 186 right (56.4%) |
| Meter_Reading test, 302 frames | 90.7% within 2%, 97.4% within 5% |
| RPM-10K, first 600 test photos | 14.2% within 1%, 26.2% within 2%, 43.0% within 5% |
| Gemini 2.5 Pro / GPT-5 on the same 546, value | 193 / 114 |
| MeasureBench real, 546 single-needle, value and unit (the question used) | 240 right (44.0%) |
| MeasureBench real, all 711 dial questions, value and unit | 298 right (41.9%), the 118 clocks included (55 right) |

With other versions of the libraries a photo or two may come out differently.

`eval_units.py` scores answers already saved: run it after `eval_measurebench.py` and `read_kind.py`
(`reproduce.sh` does). Its 711 total goes to `compare_vlms.py` as `--ours-711`.
