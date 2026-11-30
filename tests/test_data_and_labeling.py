"""The data steps of training/train_all.sh that need no MLX (prepare.py, dataset_to_labeling.py, read_folder.py,
build_reader_windows.py) chained on a few made-up rows laid out as the real datasets are, and the labelling job:
make_tasks.py (with and without the reader's proposals) and the page's local server."""

from __future__ import annotations

import json
import shutil
import sys
import threading
import urllib.error
import urllib.request

import pytest
from conftest import PHOTOS, ROOT, head_points, scale_texts, write_jsonl
from PIL import Image


def run(module, *argv):
    saved = sys.argv
    sys.argv = [f"{module.__name__}.py", *map(str, argv)]
    try:
        module.main()
    finally:
        sys.argv = saved


def rows_of(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- Meter_Reading -> data/sft


def meter_reading(src):
    """goodcoffee/Meter_Reading's layout: the two VQA files and the frames; one test row names a train frame, whose
    "_ds6" twin (same needle box in its .json) is the right one, as in the published split."""
    src.mkdir()
    rows = []
    for i in range(4):
        name = f"g{i}_rgba.png"
        Image.open(PHOTOS / "o0055.jpg").resize((320, 240)).save(src / name)
        rows.append({"image_id": i, "file_name": name, "measurement_answer": f"The gauge reads {1.5 + i} bar",
                     "range_answer": "from 0 to 10 bar", "face_bbox": [40, 20, 200, 200], "needle_bbox": [100 + i, 80, 30, 60]})
    Image.open(PHOTOS / "c0226.jpg").resize((320, 240)).save(src / "g0_rgba_ds6.png")
    (src / "g0_rgba_ds6.json").write_text(json.dumps([{"bbox": [7, 7, 7, 7]}, {"bbox": [100, 80, 30, 60]}]))
    test = [dict(rows[0], image_id=9), rows[3]]
    (src / "train__vqa_dataset.json").write_text(json.dumps(rows[:3]))
    (src / "test__vqa_dataset.json").write_text(json.dumps(test))
    return src


@pytest.mark.parametrize("crop", [False, True])
def test_prepare_writes_the_splits_and_fixes_the_test_rows(tmp_path, capsys, crop):
    import prepare
    src = meter_reading(tmp_path / "Meter_Reading")
    out = tmp_path / "sft"
    run(prepare, "--source", src, "--out", out, "--valid", 1, *(["--crop"] if crop else []))
    assert "test rows pointed at the right image: 1" in capsys.readouterr().out
    train, valid, test = (rows_of(out / f"{s}.jsonl") for s in ("train", "valid", "test"))
    assert len(train) == 2 and len(valid) == 1 and [r["id"] for r in test] == ["g0_rgba_ds6", "g3_rgba"]
    assert test[1]["value"] == 4.5 and (test[1]["low"], test[1]["high"]) == (0, 10) and test[1]["answer"] == "4.50"
    assert Image.open(out / test[0]["image"]).size == (512, 512)
    assert prepare.numbers("-1.5 to +2") == [-1.5, 2.0]


def test_prepare_stops_on_a_test_row_it_cannot_match(tmp_path):
    import prepare
    src = meter_reading(tmp_path / "Meter_Reading")
    (src / "g0_rgba_ds6.json").write_text(json.dumps([{"bbox": [1, 2, 3, 4]}]))
    with pytest.raises(SystemExit, match="cannot match"):
        run(prepare, "--source", src, "--out", tmp_path / "sft")


# ---------------------------------------------------------------- the open photos -> windows for the number reader


def open_dataset(ds):
    """Open Analog Gauge Keypoints' layout: labels.jsonl and the photos."""
    (ds / "images").mkdir(parents=True)
    rows = []
    for k, (photo, rnd, labeler) in enumerate([("o0055.jpg", 1, "human"), ("c0226.jpg", 2, "model"), ("o0055.jpg", 3, "model")]):
        rid = ("o", "c", "c")[k] + f"{k:04d}"
        shutil.copy(PHOTOS / photo, ds / "images" / f"{rid}.jpg")
        rows.append({"id": rid, "file_name": f"images/{rid}.jpg", "round": rnd, "labeler": labeler, "pivot_xy": [300, 400],
                     "needle_tip_xy": [380, 260], "scale_start_xy": [200, 520], "scale_end_xy": None, "dial_box_xyxy": [100, 200, 500, 600],
                     "scale_low": 0, "scale_high": 300, "reading": 160 if rnd == 1 else None, "several_instruments": False,
                     "two_scales": k == 2, "second_pointer": False, "hard_to_see": False, "title": f"photo {k}", "license": "CC0",
                     "author": "someone", "source_page": "https://example.org", "source": "commons", "kind": "pressure gauge"})
    write_jsonl(ds / "labels.jsonl", rows)
    return rows


def test_dataset_to_labeling_read_folder_and_reader_windows(tmp_path, stand_in, monkeypatch, capsys):
    import build_reader_windows
    import dataset_to_labeling
    import read_folder
    from read import build
    _, ocr = stand_in
    rows = open_dataset(tmp_path / "open-gauge-keypoints")
    lab = tmp_path / "labeling"
    run(dataset_to_labeling, "--dataset", tmp_path / "open-gauge-keypoints", "--out", lab)
    labels = json.loads((lab / "labels.json").read_text())
    assert [v["status"] for v in labels.values()] == ["approved", "round2", "round3"]
    assert labels["o0000"]["points"] == {"center": [300, 400], "tip": [380, 260], "min_end": [200, 520]}  # no scale end labelled
    assert labels["c0002"]["flags"]["two_scales"] and json.loads((lab / "near_measurebench.json").read_text()) == []
    assert [f["query"] for f in rows_of(lab / "found.jsonl")] == ["pressure gauge"] * 3
    assert "(1 with the person's round-1 labels)" in capsys.readouterr().out

    ocr.texts = scale_texts(head_points(build(votes=1)), values=(0, 50, 100, 150, 200, 250))
    first = tmp_path / "open-read"
    run(read_folder, "--dir", lab, "--out", first, "--limit", 2)
    run(read_folder, "--dir", lab, "--out", first)  # goes on where it stopped: the first two are not read again
    answers = rows_of(first / "answers.jsonl")
    assert [a["id"] for a in answers] == [r["id"] for r in rows] and all(a["license"] == "CC0" for a in answers)
    assert set(json.loads((first / "settings.json").read_text())) == {"dial", "points4", "points7", "numbers", "router"}
    run(read_folder, "--dir", lab, "--out", tmp_path / "chosen", "--ids-prefix", "o", "--dial", ROOT / "weights" / "dial.safetensors",
        "--points4", ROOT / "weights" / "points4.safetensors", "--points7", ROOT / "weights" / "points7.safetensors", "--vote", 2)
    assert [a["id"] for a in rows_of(tmp_path / "chosen" / "answers.jsonl")] == ["o0000"]

    monkeypatch.setattr(build_reader_windows, "ROOT", tmp_path)  # data/labeling/near_measurebench.json: none near the benchmark
    (tmp_path / "data").mkdir()
    shutil.copytree(lab, tmp_path / "data" / "labeling")
    out = tmp_path / "reader-real"
    run(build_reader_windows, "--runs", f"open={first}", "--out", out)
    stats = json.loads((out / "stats.json").read_text())
    assert stats["open"]["photos"] == 3 and stats["open"]["photos_with_a_scale_row"] == 3
    windows = rows_of(out / "train.jsonl") + rows_of(out / "valid.jsonl")
    assert len(windows) == stats["windows"]["train"] + stats["windows"]["valid"] == 18  # six printed numbers on each photo
    assert {w["text"] for w in windows} == {"0", "50", "100", "150", "200", "250"} and {w["source"] for w in windows} == {"open"}


def test_round_one_must_be_labelled_by_a_person(tmp_path):
    import dataset_to_labeling
    rows = open_dataset(tmp_path / "ds")
    rows[0]["labeler"] = "model"
    write_jsonl(tmp_path / "ds" / "labels.jsonl", rows)
    with pytest.raises(SystemExit, match="labelled by a person"):
        run(dataset_to_labeling, "--dataset", tmp_path / "ds", "--out", tmp_path / "lab")


def test_reader_window_candidates_keep_numbers_in_the_ring():
    from build_reader_windows import candidates
    from conftest import text
    got = candidates([text("10", 256, 100), text("1.5e3", 300, 100), text("−20 30", 100, 256), text("4", 256, 250)], (256, 256), 150)
    assert [(c["value"], c["text"]) for c in got] == [(10.0, "10"), (-20.0, "-20"), (30.0, "30")]


# ---------------------------------------------------------------- the labelling job


def test_gauge_tasks_with_and_without_the_readers_proposals(tmp_path, stand_in):
    import make_tasks
    photos = tmp_path / "photos"
    photos.mkdir()
    shutil.copy(PHOTOS / "o0055.jpg", photos / "o0055.jpg")
    Image.open(PHOTOS / "c0226.jpg").save(photos / "my photo (1).png")
    (photos / "notes.txt").write_text("not a photo")
    write_jsonl(photos / "sources.jsonl", [{"file": "o0055.jpg", "title": "Hotel stairwell", "author": "dankeck", "license": "CC0",
                                            "page": "https://www.flickr.com/photos/140641142@N05/52752976603"}])
    run(make_tasks, photos, "--out", tmp_path / "plain")
    tasks = json.loads((tmp_path / "plain" / "site" / "tasks.json").read_text())
    assert [t["id"] for t in tasks] == ["my_photo__1_", "o0055"] and tasks[1]["title"] == "Hotel stairwell"
    assert tasks[0]["title"] == "my photo (1).png" and tasks[0]["pre"]["reading"] is None
    assert (tmp_path / "plain" / "site" / "index.html").exists() and (tmp_path / "plain" / "site" / "img" / "o0055.jpg").exists()
    _, ocr = stand_in
    from read import build
    ocr.texts = scale_texts(head_points(build(votes=1)), values=(0, 50, 100, 150, 200, 250, 300))
    run(make_tasks, photos, "--out", tmp_path / "proposed", "--prelabel")
    for t in json.loads((tmp_path / "proposed" / "site" / "tasks.json").read_text()):
        pre = t["pre"]
        assert {"center", "tip", "min_end", "max_end", "box", "low", "high", "reading"} <= set(pre)
        assert pre["low"] is None or pre["high"] is None or pre["low"] <= pre["high"]
        x0, y0, x1, y1 = pre["box"]
        assert x1 > x0 and y1 > y0
    with pytest.raises(SystemExit):
        run(make_tasks, photos, "--out", tmp_path / "x", "--prelabel", "--kind", "clock")
    run(make_tasks, photos, "--out", tmp_path / "clocks", "--kind", "clock")
    clocks = json.loads((tmp_path / "clocks" / "site" / "tasks.json").read_text())
    assert [t["kind"] for t in clocks] == ["clock", "clock"] and clocks[1]["place"] == make_tasks.CLOCK_ORDER
    pre, (w, h) = clocks[1]["pre"], Image.open(PHOTOS / "o0055.jpg").size
    assert pre["center"] == [w / 2, h / 2] and pre["twelve"][1] < pre["center"][1] < pre["six"][1]  # 12 up, 6 down


def request(url, data=None):
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_the_labelling_server_keeps_the_labels(tmp_path, monkeypatch, capsys):
    import server
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "index.html").write_text("<html>the page</html>")
    started = []

    class Server(server.ThreadingHTTPServer):
        def __init__(self, address, handler):
            super().__init__(("127.0.0.1", 0), handler)  # any free port, this machine only
            started.append(self)

    monkeypatch.setattr(server, "ThreadingHTTPServer", Server)
    monkeypatch.setattr(server, "SITE", server.SITE)
    monkeypatch.setattr(server, "STORE", server.STORE)
    thread = threading.Thread(target=run, args=(server, "--dir", tmp_path, "--port", 0), daemon=True)
    thread.start()
    for _ in range(200):
        if started:
            break
        threading.Event().wait(0.05)
    httpd = started[0]
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert request(base + "/api/labels") == (200, b"{}")
        assert request(base + "/index.html") == (200, b"<html>the page</html>")
        assert request(base + "/api/labels/o0055", json.dumps({"status": "approved", "points": {"center": [1, 2]}}).encode())[0] == 200
        assert request(base + "/api/labels/c-1_2", json.dumps({"status": "skipped"}).encode())[0] == 200
        assert request(base + "/api/labels/bad.id", b"{}")[0] == 400
        assert request(base + "/api/labels/x1", b"{not json")[0] == 400
        assert request(base + "/elsewhere", b"{}")[0] == 404
        assert json.loads(request(base + "/api/labels")[1]) == {"o0055": {"status": "approved", "points": {"center": [1, 2]}},
                                                                 "c-1_2": {"status": "skipped"}}
        assert json.loads((tmp_path / "labels.json").read_text())["o0055"]["status"] == "approved"
    finally:
        httpd.shutdown()
        thread.join(timeout=10)
        httpd.server_close()
    said = capsys.readouterr().out
    assert "saved o0055: approved  (done 1, total labels 1)" in said and "labelling page: http://localhost:0/" in said
