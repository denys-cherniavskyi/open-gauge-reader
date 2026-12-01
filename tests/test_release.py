"""The package as released: what read.py prints, the weights it needs, and the published answers adding
up to the README's numbers."""

from __future__ import annotations

import json
import re

import pytest
from conftest import ROOT

WEIGHTS = ["dial.safetensors", "points4.safetensors", "points7.safetensors", "numbers.safetensors", "needle.safetensors",
           "tipwin.safetensors", "reader.safetensors", "tachometer.json", "router/router.json",
           "units/unit.safetensors", "units/classes.json", "units/config.json", "units/kinds.json", "clock_polar.safetensors",
           "clock_dial.safetensors"]


@pytest.mark.parametrize("name", WEIGHTS)
def test_every_weight_file_is_there(name):
    assert (ROOT / "weights" / name).stat().st_size > 0


class FakeReader:
    """GaugeReader.read's answer for a photo, five reads, without a model."""

    def read(self, photo):
        return {"value": 3.44, "numbers_read": [0, 2, 4, 6, 8, 10], "confidence": 0.8, "decision": "answer",
                "signals": {"vote_values": [3.44, 3.5, None, 3.4, 3.46]},
                "steps": {"dial_box": [100, 100, 356, 356], "center": [256, 256], "tip": [256, 56]}}


def test_read_py_prints_the_rounded_value_the_spread_and_photo_points():
    from read import answer
    a = answer(FakeReader(), "photo.jpg")
    assert a["value"] == pytest.approx(3.4)  # a tenth of the step 2
    assert a["value_raw"] == 3.44
    assert a["reads_spread_steps"] == pytest.approx(0.05)  # (3.5 - 3.4) / 2
    assert a["pivot"] == [228.0, 228.0] and a["tip"] == [228.0, 128.0]  # the 512 cut-out scaled to a 256-px box
    assert a["decision"] == "answer" and a["scale_numbers"] == [0, 2, 4, 6, 8, 10]


def rows(name):
    return [json.loads(line) for line in (ROOT / "answers" / name).read_text().splitlines() if line.strip()]


def test_the_published_answers_add_up_to_the_readme():
    real, synth = rows("measurebench_real.jsonl"), rows("measurebench_synthetic.jsonl")
    assert len(real) == 711 and len(synth) == 330
    single = [r for r in real if r["decision"] is not None]
    assert len(single) == 546
    totals = {"546 picture only": sum(r["right_value_picture_only"] for r in single),
              "711 value and unit": sum(r["right_value_and_unit"] for r in real),
              "330 synthetic": sum(r["right_value"] for r in synth),
              "118 clocks": sum(r["right_value_and_unit"] for r in real if r["question_id"].startswith("clock"))}
    assert totals == {"546 picture only": 256, "711 value and unit": 298, "330 synthetic": 186, "118 clocks": 55}  # v1.6
    readme = (ROOT / "README.md").read_text()
    for n in totals.values():
        assert re.search(rf"\b{n}\b", readme), n


def test_requirements_pin_what_the_numbers_were_measured_with():
    torch = (ROOT / "requirements-torch.txt").read_text()
    for pin in ("torch==", "transformers==", "huggingface_hub==", "safetensors=="):
        assert pin in torch
    assert "rapidocr-onnxruntime==" in (ROOT / "requirements-ocr.txt").read_text()
