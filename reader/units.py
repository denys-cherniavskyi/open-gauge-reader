"""The unit of a reading, for scores that ask for the value and the unit (MeasureBench).

The first of these that gives one:
1. the unit the text recognition read on the dial (unit_rule.unit_of), when the instrument the question
   names can show it;
2. the unit of the instrument the question names, for kinds with a single unit (tachometer rpm,
   sphygmomanometer mmHg, hygrometer %, weighing scale kg);
3. for a question that names no instrument: rpm when the dial prints x1000, or the unit of a kind the
   picture shows with confidence (kinds.json: one-vs-rest logistic regressions on the mean and max of
   the encoder's features of the dial cut-out, learnt on open photos only, each with a threshold set on
   them);
4. the unit head (unit.safetensors: attention over the 32x32 features of the dial cut-out, learnt on
   generated dials and on open photos whose unit the text recognition read), kept to the units the
   named kind can show, or for an unnamed one to the units of the confident kinds (all but ammeters
   and voltmeters, which look alike);
5. rpm for a printed x1000, degrees for a scale that runs full circle.
The tables of kinds and their units are knowledge about instruments, not fitted.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from unit_rule import unit_of

# which units each kind of instrument can show
KIND_UNITS = {"ammeter": {"A", "mA", "μA"}, "voltmeter": {"V", "mV", "kV"}, "thermometer": {"°C", "°F"},
              "pressure_gauge": {"psi", "bar", "mbar", "MPa", "kPa", "kgf/cm²", "kg/cm²", "lbs/in²", "lb/in²", "inHg", "mmHg"},
              "speedometer": {"km/h", "mph"},
              "barometer": {"mbar", "inHg", "mmHg", "kPa"}, "tachometer": {"rpm"}, "hygrometer": {"%"},
              "weighing_scale": {"kg", "lb"}, "sphygmomanometer": {"mmHg"}}
# the instrument the question names, used on top of what the picture says; the first match wins, so
# "the lower scale of the voltmeter" is a voltmeter
QUESTION_KINDS = [("voltmeter", r"voltmeter"), ("ammeter", r"ammeter"), ("tachometer", r"tachometer|\brpm\b|r/min"),
                  ("speedometer", r"speedometer"), ("sphygmomanometer", r"sphygmo|blood pressure"), ("fuel_gauge", r"fuel"),
                  ("hygrometer", r"hygrometer|humidity"), ("thermometer", r"thermometer|temperature"), ("barometer", r"barometer"),
                  ("pressure_gauge", r"pressure gauge|pressure meter|manometer"), ("weighing_scale", r"weigh\w* scale|the scale\b")]


def question_kind(q: str | None) -> str | None:
    q = (q or "").lower()
    return next((k for k, p in QUESTION_KINDS if re.search(p, q)), None)


def tach_thousands(r: dict, qk: str | None):
    """A tachometer the question names whose printed numbers stop at 12, with no x1000 found on the
    dial, reads in thousands: (value, numbers read)."""
    nums = r.get("numbers_read") or []
    if qk != "tachometer" or r.get("value") is None or (r.get("raw") or {}).get("multiplier") == 1000.0 or not nums or max(nums) > 12:
        return r["value"], nums
    return r["value"] * 1000, [v * 1000 for v in nums]


class UnitPicker:
    """The unit of a reader's answer. `folder` holds unit.safetensors, classes.json, config.json (the
    unit head) and kinds.json (the kinds); `vision` is the encoder the reader loaded."""

    def __init__(self, folder: str | Path, vision, kind_mask: str = "no-panel"):
        import backend
        folder = Path(folder)
        self.classes = json.loads((folder / "classes.json").read_text())
        cfg = json.loads((folder / "config.json").read_text())
        assert cfg.get("grid") == 32 and not cfg.get("window"), cfg  # the released head: the whole dial cut-out, 32x32
        self.head = backend.UnitHead(classes=len(self.classes), queries=cfg["queries"])
        self.head.load_weights(str(folder / "unit.safetensors"))
        self.kinds = json.loads((folder / "kinds.json").read_text())
        self.vision, self.kind_mask = vision, kind_mask

    def features(self, photo: Image.Image, box):
        """The encoder's features of the dial cut-out: the box in photo pixels, scaled to 512."""
        import backend
        return backend.encode(self.vision, photo.crop(tuple(box)).resize((512, 512), Image.LANCZOS))

    def kind_probs(self, feats) -> dict[str, float]:
        import backend
        x = backend.mean_max(feats)
        out = {}
        for k, p in self.kinds["kinds"].items():
            z = (x - np.asarray(p["mu"])) / np.asarray(p["sd"])
            out[k] = float(1 / (1 + np.exp(-(z @ np.asarray(p["w"]) + p["b"]))))
        return out

    def unit(self, r: dict, photo: Image.Image, qk: str | None = None, kind: str | None = None,
             use_kinds: bool = True) -> tuple[str | None, str]:
        """(unit, where it came from) for the reader's answer `r` on `photo`; `qk` the instrument the
        question names, `kind` one known in advance (compass); `use_kinds=False` skips step 3 and the
        kinds' limit in step 4."""
        import backend
        fits = (lambda u: qk not in KIND_UNITS or u in KIND_UNITS[qk])  # noqa: E731
        u = unit_of((r.get("raw") or {}).get("ocr") or [], r["steps"]["center"], read=r.get("numbers_read"))
        if u and fits(u):
            return u, "text"
        unit_of_kind = self.kinds.get("unit_of_kind") or {}
        if qk in unit_of_kind:
            return unit_of_kind[qk], "question kind"
        feats = self.features(photo, r["steps"]["dial_box"])
        probs = self.kind_probs(feats) if use_kinds else None
        if probs is not None and qk is None:
            if (r.get("raw") or {}).get("multiplier") == 1000.0:
                return "rpm", "kind"
            best = None
            for k, u in unit_of_kind.items():
                thr = (self.kinds["kinds"].get(k) or {}).get("threshold")
                p = probs.get(k)
                if thr is not None and p is not None and p >= thr and (best is None or p / thr > best[0]):
                    best = (p / thr, u)
            if best:
                return best[1], "kind"
        logits = backend.numpy(self.head(feats))[0]
        pred = self.classes[int(np.argmax(logits))]
        if qk in KIND_UNITS:
            allowed = KIND_UNITS[qk]
            if pred not in allowed and any(c in allowed for c in self.classes):
                return max((c for c in self.classes if c in allowed), key=lambda c: logits[self.classes.index(c)]), "head within question kind"
        elif probs is not None and self.kind_mask == "no-panel":
            allowed = set()
            for k, us in KIND_UNITS.items():
                if k in ("ammeter", "voltmeter"):
                    continue
                thr = (self.kinds["kinds"].get(k) or {}).get("threshold")
                p = probs.get(k)
                if thr is not None and p is not None and p >= thr:
                    allowed |= us
            if allowed and pred not in allowed:
                return max((c for c in self.classes if c in allowed), key=lambda c: logits[self.classes.index(c)]), "head within kind"
        if pred != "none":
            return pred, "head"
        nums = r.get("numbers_read") or []
        if (r.get("raw") or {}).get("multiplier") == 1000.0:
            return "rpm", "tachometer"
        if kind == "compass" or (nums and max(nums) >= 300 and min(nums) <= 45):
            return "degree", "circle"
        return None, "none"
