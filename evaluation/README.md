# Reproducing the numbers

Every number of the README comes from these scripts with the released weights. `reproduce.sh` runs
all of them in order; `LIMIT=5 bash evaluation/reproduce.sh` checks the whole chain on 5 photos of each
set in a few minutes. Results go to `results/`.

| script | what it measures | output |
|---|---|---|
| `eval_measurebench.py` | MeasureBench real photos (546 single-needle dials) or, with `--split synthetic_test`, the 330 single-needle dials of its synthetic split; value right by the benchmark's interval | `summary.json` (`right_rounded`), `answers.jsonl`, `overlays/` (one picture per photo: dial box, pivot, tip, numbers read) |
| `eval_drawn.py` | goodcoffee/Meter_Reading test, 302 drawn frames: error as a share of the scale span | `summary.json` (`within_2pct`, `within_5pct`) |
| `rpm_read.py` | RPM-10K test photos, error as a share of the range, as in the DialBench paper | `summary.json` (`within_1pct` ... `within_10pct`) |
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
| MeasureBench real, 546 single-needle, value | 246 right (45.1%) |
| MeasureBench synthetic, 330 single-needle, value | 186 right (56.4%) |
| Meter_Reading test, 302 frames | 90.7% within 2%, 96.7% within 5% |
| RPM-10K, first 600 test photos | 16.2% within 1%, 27.0% within 2%, 41.7% within 5% |
| Gemini 2.5 Pro / GPT-5 on the same 546, value | 193 / 114 |

With other versions of the libraries a photo or two may come out differently.

The score on all 711 dial questions with the unit (232) needs a unit step that is not in this package
(a unit head and rules from the printed text); `compare_vlms.py` takes it as `--ours-711`.
