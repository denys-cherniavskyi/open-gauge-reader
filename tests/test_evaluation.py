"""The evaluation scripts end to end, as evaluation/reproduce.sh chains them, on a few items of each set laid out as the
real data is (MeasureBench's parquet files and published answers, Meter_Reading, RPM-10K, COCO clock labels), with the
real reader and heads and the encoder and text recognition stood in for (conftest). Then the scripts that re-score saved
runs (paired, router, fuel_read, mult_rule, unit_rule, geometry_from_numbers) on what the chain wrote."""

from __future__ import annotations

import io
import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import PHOTOS, WEIGHTS, head_points, scale_texts, stand_ins, text, write_jsonl
from PIL import Image

W = WEIGHTS
HEADS = ["--dial", f"{W}/dial.safetensors", "--points4", f"{W}/points4.safetensors", "--points7", f"{W}/points7.safetensors",
         "--numbers", f"{W}/numbers.safetensors", "--needle", f"{W}/needle.safetensors", "--tipwin", f"{W}/tipwin.safetensors",
         "--tipwin-rule", "weighted", "--scale-filter", "row", "--mult-rule", "v2", "--n2-guard", "90", "--tach", f"{W}/tachometer.json",
         "--radius-tol", "0.25", "--tip-ring", "0.6", "--router", f"{W}/router"]  # reproduce.sh's build, one read, no number reader


def png(path) -> bytes:
    out = io.BytesIO()
    Image.open(path).convert("RGB").save(out, format="PNG")
    return out.getvalue()


def clock_png(index: int) -> bytes:
    from synth_clocks import make
    out = io.BytesIO()
    make(index, 11, "v2")["rgb"].resize((512, 512)).save(out, format="PNG")
    return out.getvalue()


def question(qid, kind, kw, q, image, design="dial", evaluator="interval_matching"):
    return {"question_id": qid, "image_type": kind, "design": design, "evaluator": evaluator, "evaluator_kwargs": json.dumps(kw),
            "question": q, "image": {"bytes": image, "path": f"{qid}.png"}}


def build_data(root):
    """A few items of every set the evaluation reads, under root/data as evaluation/README.md lays them out."""
    gauge, car = png(PHOTOS / "o0055.jpg"), png(PHOTOS / "c0226.jpg")
    real = [
        question("pressure_gauge_1", "pressure_gauge", {"interval": [150, 170], "units": ["psi"]}, "What is the reading of the pressure gauge?", gauge),
        question("tachometer_2", "tachometer", {"intervals": [[500, 600], [5, 6]], "units": [["rpm"], ["x100 rpm"]]},
                 "How many rpm does the tachometer show?", car, evaluator="multi_interval_matching"),
        question("fuel_gauge_3", "fuel_gauge", {"interval": [0.4, 0.6], "units": []}, "How much fuel is left?", car),
        question("voltmeter_4", "voltmeter", {"interval": [2, 4], "units": ["V"]}, "What is the reading of the voltmeter?", gauge),
        question("compass_5", "compass", {"interval": [80, 100], "units": ["degree", "°"]}, "Which way does the compass point?", gauge),
        question("clock_6", "clock", {"interval": ["10:08:00", "10:12:00"], "units": []}, "What time is it?", clock_png(0)),
        question("clock_7", "clock", {"intervals": [["3:15:20", "3:15:30"]], "units": [[]]}, "What time is it, to the second?", clock_png(1),
                 evaluator="multi_interval_matching"),
        question("thermometer_8", "thermometer", {"interval": [20, 22], "units": ["°C"]}, "What is the temperature?", gauge, design="linear"),
    ]
    synth = [question("ammeter1_1", "ammeter", {"interval": [1, 2], "units": ["A"]}, "Read the ammeter.", gauge),
             question("voltmeter_circle_2", "voltmeter", {"interval": [5, 6], "units": ["V"]}, "Read the voltmeter.", car),
             question("clock_3", "clock", {"interval": ["1:00", "1:01"], "units": []}, "What time is it?", clock_png(2))]
    mb = root / "data" / "MeasureBench"
    (mb / "results").mkdir(parents=True)
    (mb / "images").mkdir()
    pq.write_table(pa.Table.from_pylist(real), mb / "real_world.parquet")
    pq.write_table(pa.Table.from_pylist(synth), mb / "synthetic_test.parquet")
    for q in real:
        if q["question_id"].startswith("clock"):  # the clock reader finds them in images/, as after reproduce.sh's first steps
            (mb / "images" / f"{q['question_id']}.png").write_bytes(q["image"]["bytes"])
    # the other systems' answers: right, except the tachometer (value), the voltmeter (unit) and the thermometer (value)
    said = {"pressure_gauge_1": "The needle points at 160. Answer: 160 psi", "tachometer_2": "Answer: 650 rpm",
            "fuel_gauge_3": "About half: \\boxed{1/2}", "voltmeter_4": "答案：3.1 A", "compass_5": "Answer: 90°",
            "clock_6": "Answer: 10:10", "clock_7": "It reads 3:15:25.", "thermometer_8": "Answer: 25 °C"}
    for stem in ("gemini-2.5-pro", "gpt-5"):
        (mb / "results" / f"{stem}_real.json").write_text(json.dumps([{"question_id": k, "answer": v} for k, v in said.items()]))
        (mb / "results" / f"{stem}_syth.json").write_text(json.dumps([{"question_id": q["question_id"], "answer": "Answer: 1.5 A"} for q in synth]))
    # Meter_Reading, as training/prepare.py leaves it: data/sft/test.jsonl and the frames
    frames = root / "data" / "Meter_Reading" / "data"
    frames.mkdir(parents=True)
    drawn = []
    for i, photo in enumerate(["o0055.jpg", "c0226.jpg", "o0055.jpg", "c0226.jpg"]):
        (frames / f"m{i}.png").write_bytes(png(PHOTOS / photo))
        drawn.append({"id": f"m{i}", "value": 1.5 + i, "low": 0, "high": 10})
    write_jsonl(root / "data" / "sft" / "test.jsonl", drawn)
    # RPM-10K: labels/{test,train}.json and images/; the training subset by name
    rpm = root / "data" / "RPM-10K" / "RPM-10K"
    (rpm / "images").mkdir(parents=True)
    (rpm / "labels").mkdir()
    for name in ("r1.jpg", "r2.jpg", "r3.jpg"):
        Image.open(PHOTOS / "o0055.jpg").save(rpm / "images" / name)
    (rpm / "labels" / "test.json").write_text(json.dumps([
        {"image": "r1.jpg", "reading": "1,5", "range": 10, "meter_type": "pressure", "environment_conditions": "indoor"},
        {"image": "r2.jpg", "reading": "60", "range": "0-100"},
        {"image": "missing.jpg", "reading": "1", "range": 10}]))  # not on disk: left out
    (rpm / "labels" / "train.json").write_text(json.dumps([{"image": "r3.jpg", "reading": "2", "range": "0-3"},
                                                            {"image": "r1.jpg", "reading": "2", "range": "0-3"}]))
    (root / "data" / "RPM-10K" / "train_subset.json").write_text(json.dumps(["r3.jpg"]))
    (root / "data" / "clocks-real").mkdir(parents=True)
    (root / "data" / "clocks-real" / "coco_final.csv").write_text("file_name,hour,minute\na.jpg,10,10\nb.jpg,12,59\nc.jpg,3,0\n")
    (root / "runs").mkdir()


def run(module, *argv):
    """A script's main() with its command line, in this process (so its lines are measured)."""
    saved = sys.argv
    sys.argv = [f"{module.__name__}.py", *map(str, argv)]
    try:
        module.main()
    finally:
        sys.argv = saved


def rows_of(folder, name="answers.jsonl"):
    return [json.loads(line) for line in (folder / name).read_text().splitlines() if line.strip()]


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Every step of evaluation/reproduce.sh on the mini data, once for this module: {step: its output folder}."""
    import clock_scores
    import compare_vlms
    import eval_clock_reader
    import eval_drawn
    import eval_measurebench
    import eval_units
    import fuel_read
    import read_kind
    import rpm_read
    import unit_rule
    from read import build

    root = tmp_path_factory.mktemp("package")
    build_data(root)
    results = root / "results"
    with pytest.MonkeyPatch.context() as mp:
        _, ocr = stand_ins(mp)
        for module in (compare_vlms, eval_clock_reader, eval_drawn, eval_units, fuel_read, read_kind, rpm_read, unit_rule, clock_scores):
            mp.setattr(module, "ROOT", root)
        mp.setattr(eval_measurebench, "DATA", root / "data" / "MeasureBench")
        mp.setattr(clock_scores, "MB", root / "data" / "MeasureBench")
        mp.setattr(rpm_read, "RPM", root / "data" / "RPM-10K" / "RPM-10K")
        mp.setattr(eval_measurebench, "SPLIT", "real_world")
        ocr.texts = scale_texts(head_points(build(votes=1)), values=(0, 2, 4, 6, 8, 10)) + [text("psi", 250, 360)]
        out = {}
        run(eval_measurebench, "--letterbox", "--no-fallback", *HEADS, "--question-hints", "--out", results / "measurebench-real")
        run(eval_measurebench, "--split", "synthetic_test", "--letterbox", "--no-fallback", *HEADS, "--limit", 1, "--out",
            results / "measurebench-synthetic")
        eval_measurebench.SPLIT = "real_world"  # main() sets it for the run
        run(eval_drawn, *HEADS, "--reader", f"{W}/reader.safetensors", "--reader-mode", "plus", "--out", results / "drawn")
        run(rpm_read, "--split", "test", *HEADS, "--out", results / "rpm600")
        run(rpm_read, "--split", "train", *HEADS, "--out", results / "rpm-train")
        run(read_kind, "--kind", "compass", *HEADS, "--out", results / "measurebench-compass")
        run(eval_clock_reader, "--weights", W, "--votes", 2, "--out", results / "measurebench-clocks")
        run(eval_units, "--real", results / "measurebench-real", "--others", results / "measurebench", "--clocks",
            results / "measurebench-clocks", "--weights", W / "units", "--out", results / "units")
        ours = json.loads((results / "units" / "summary.json").read_text())["711 dial, value and unit"]
        run(compare_vlms, "--real", results / "measurebench-real", "--synth", results / "measurebench-synthetic", "--ours-711", ours,
            "--out", results / "compare")
        (results / "clock-answers.jsonl").write_text("".join(json.dumps({"id": r["id"], "answer": r["time"] or ""}) + "\n"
                                                             for r in rows_of(results / "measurebench-clocks")))
        run(clock_scores, "--reader", f"this reader={results / 'clock-answers.jsonl'}", "--out", results / "clock-scores")
        run(fuel_read, "--run", results / "measurebench-real")
        out["coco"] = clock_scores.coco_score({"a.jpg": (10, 11), "b.jpg": (1, 0), "c.jpg": (4, 0)}, root / "data" / "clocks-real" / "coco_final.csv")
        out["root"] = root
        for name in ("measurebench-real", "measurebench-synthetic", "drawn", "rpm600", "rpm-train", "measurebench-compass",
                     "measurebench-clocks", "units", "compare", "clock-scores"):
            out[name] = results / name
        yield out


def test_measurebench_keeps_the_single_needle_dials_and_scores_them(chain):
    rows = rows_of(chain["measurebench-real"])
    assert [r["id"] for r in rows] == ["pressure_gauge_1", "tachometer_2", "fuel_gauge_3", "voltmeter_4"]  # no compass, clock, linear
    s = json.loads((chain["measurebench-real"] / "summary.json").read_text())
    assert s["photos"] == 4 and set(s["by_kind"]) == {"pressure_gauge", "tachometer", "fuel_gauge", "voltmeter"}
    assert s["right_rounded_over_all_711_dials"] == pytest.approx(sum(r["hit_rounded"] for r in rows) / 7, abs=1e-3)  # 7 dial questions
    for r in rows:
        assert r["hit_raw"] == (r["value"] is not None and any(lo <= r["value"] <= hi for lo, hi in r["intervals"]))
        assert (chain["measurebench-real"] / "overlays" / f"{r['id']}.jpg").exists()
    assert (chain["root"] / "data" / "MeasureBench" / "images" / "tachometer_2.png").exists()  # saved from the parquet file
    settings = json.loads((chain["measurebench-real"] / "settings.json").read_text())
    assert settings["question_hints"] and settings["mult_rule"] == "v2" and not settings["fallback"]
    synth = rows_of(chain["measurebench-synthetic"])
    assert [(r["id"], r["kind"]) for r in synth] == [("ammeter1_1", "ammeter")]  # --limit 1; the generator's kind mapped to ours


def test_drawn_and_rpm_scored_as_a_share_of_the_scale(chain):
    drawn = rows_of(chain["drawn"])
    assert [r["id"] for r in drawn] == ["m0", "m1", "m2", "m3"]
    for r in drawn:
        assert r["error"] is None if r["value"] is None else r["error"] == pytest.approx(abs(r["value"] - r["truth"]) / 10)
    assert json.loads((chain["drawn"] / "summary.json").read_text())["frames"] == 4
    rpm = rows_of(chain["rpm600"])
    assert [(r["id"], r["reading"], r["range"]) for r in rpm] == [("r1.jpg", 1.5, 10.0), ("r2.jpg", 60.0, 100.0)]
    assert [r["id"] for r in rows_of(chain["rpm-train"])] == ["r3.jpg"]
    assert json.loads((chain["rpm600"] / "summary.json").read_text())["photos"] == 2


def test_other_kinds_and_clocks(chain):
    compass = rows_of(chain["measurebench-compass"])
    assert [r["id"] for r in compass] == ["compass_5"] and compass[0]["intervals"] == [[80, 100]]
    clocks = rows_of(chain["measurebench-clocks"])
    assert [r["id"] for r in clocks] == ["clock_6", "clock_7"]
    s = json.loads((chain["measurebench-clocks"] / "summary.json").read_text())
    assert s["backend"] == "torch" and s["of"] == 2 and s["minute questions right"].endswith("of 1")
    kept = json.loads((chain["measurebench-clocks"] / "head_outputs.json").read_text())
    assert set(kept) == {"clock_6", "clock_7"} and all("rays" in k for k in kept.values())


def test_units_over_the_546_and_the_711(chain):
    s = json.loads((chain["units"] / "summary.json").read_text())
    per = rows_of(chain["units"], "per_question.jsonl")
    assert s["546 questions"] == 4 and s["711 questions"] == 7 and s["backend"] == "torch"
    assert [p["set"] for p in per].count("546") == 4 and {p["set"] for p in per} <= {"546", "compass", "clock"}
    assert s["711 dial, value and unit"] == sum(p["right"] for p in per)
    assert sum(s["unit from"].values()) == len(per)
    tach = next(p for p in per if p["id"] == "tachometer_2")
    assert tach["question_kind"] == "tachometer"


def test_the_other_systems_on_the_same_questions(chain):
    c = json.loads((chain["compare"] / "compare.json").read_text())
    real = c["categories"]["real 546 single-needle, value"]
    assert real["questions"] == 4 and real["Gemini 2.5 Pro"] == 3  # the value: all but the tachometer ("1/2" is 0.5)
    check = c["check_against_paper_table2"]["GPT-5 real"]
    assert check == {"overall": 62.5, "dial": 71.4}  # value and unit: 5 of 8; of the 7 dials, 5
    assert c["categories"]["real 711 dial, value and unit"]["Gemini 2.5 Pro"] == 5
    assert sum(c["pairs_546_value_vs_gemini"].values()) == 4
    assert len((chain["compare"] / "per_question_546.jsonl").read_text().splitlines()) == 4


def test_clock_scores_by_the_benchmarks_rule(chain):
    s = json.loads((chain["clock-scores"] / "summary.json").read_text())
    assert s["questions"] == 2 and s["need the second (interval under a minute)"] == 1
    assert s["Gemini 2.5 Pro"]["right"] == 2 and s["Gemini 2.5 Pro"]["answers reading 10:10"] == 0.5
    assert s["this reader"]["of"] == 2
    assert chain["coco"]["right"] == 2 and chain["coco"]["of"] == 3  # 10:11 and 10:10; 1:00 and 12:59 (a minute apart); not 4:00 and 3:00


def test_fuel_gauges_rescored_by_their_marks(chain):
    out = json.loads((chain["root"] / "runs" / "fuel_read_measurebench-real.json").read_text())
    assert [p["id"] for p in out["photos"]] == ["fuel_gauge_3"] and out["before"] in (0, 1) and out["after"] in (0, 1)


def test_paired_router_and_rescoring_scripts_on_saved_runs(chain, capsys, tmp_path, monkeypatch):
    import geometry_from_numbers
    import mult_rule
    import paired
    import router
    import unit_rule
    run(paired, chain["drawn"], chain["drawn"])
    run(paired, chain["rpm600"], chain["rpm600"])
    run(paired, chain["measurebench-real"], chain["measurebench-real"])
    said = capsys.readouterr().out
    assert "4 photos in both" in said and "within 1%" in said and "right:" in said and "fixed 0, broke 0" in said
    run(router, "--runs", chain["drawn"], chain["rpm600"].parent / "drawn", "--folds", 2, "--out", tmp_path / "router")
    learnt = json.loads((tmp_path / "router" / "router.json").read_text())
    assert learnt["features"] == router.FEATURES and set(learnt["thresholds"]) == {str(c) for c in router.COVERAGES}
    assert len((tmp_path / "router" / "scores.jsonl").read_text().splitlines()) == 8
    run(mult_rule, "--mb", chain["measurebench-real"], "--rpm", chain["rpm600"], "--drawn", chain["drawn"])
    assert capsys.readouterr().out.count("multiplier changed on") == 3
    monkeypatch.setattr(unit_rule, "ROOT", chain["root"])
    run(unit_rule, "--mb", chain["measurebench-real"], "--others", chain["measurebench-real"].parent / "measurebench")
    said = capsys.readouterr().out
    assert said.startswith("546: value right") and "711 dials, value and unit" in said
    run(geometry_from_numbers, chain["measurebench-real"])
    run(geometry_from_numbers, chain["rpm600"], "--rpm")
    g = json.loads((chain["rpm600"] / "geometry_from_numbers.json").read_text())
    assert g["photos"] == 2 and g["right_means"] == "within 1% of the range" and set(g["within"]) == set(g["right"])


def test_the_benchmarks_answer_parsing():
    from compare_vlms import extract, match, normalize, numbers, score
    assert extract("so... Answer: 3.5 V") == "3.5 V" and extract("\\boxed{12}") == "12" and extract("7 bar") == "7 bar"
    assert numbers("between 1/2 and 0.75, or 3") == [0.5, 0.75, 3.0] and numbers("1/0") == []
    assert normalize("−5 – 3") == "-5 - 3"
    assert match("3.4 V", [3.3, 3.5], ["v"]) == {"all": 1, "value": 1, "unit": 1, "err": 0, "read": 3.4}
    assert match("3.6 V", [3.3, 3.5], [])["err"] == pytest.approx(0.1 / 3.5, rel=1e-3)
    assert match("no number", [3.3, 3.5], [])["read"] is None and match("ten past", ["10:08", "10:12"], [])["read"] is None
    row = {"evaluator": "multi_interval_matching", "evaluator_kwargs": json.dumps({"intervals": [[1, 2], [10, 20]], "units": [["A"], ["mA"]]})}
    assert score("Answer: 15 mA", row)["all"] == 1 and score("Answer: 15 A", row)["unit"] == 0
    assert score("Answer: 25 mA", {**row, "evaluator_kwargs": json.dumps({"intervals": [[1, 2], [10, 20]]})})["err"] is not None


def test_rpm_ranges_and_numbers():
    from rpm_read import number, span_of
    assert number("1,5") == 1.5 and number("abc") is None
    assert span_of(10) == 10 and span_of("0-3") == 3 and span_of("-1 ~ 9") == 10 and span_of("wide") is None
