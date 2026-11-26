"""Open text recognition with RapidOCR (PaddleOCR models on ONNX, Apache-2.0), same output as the `ocr` program
(ocr.swift):
one JSON line per image, {"image": path, "texts": [{"text", "confidence", "box": [x, y, w, h]}]}.
Runs in its own environment (.venv-ocr) so the shared one is left alone.
usage: .venv-ocr/bin/python ocr_rapid.py IMAGE [IMAGE ...]
"""
import json
import sys

from rapidocr_onnxruntime import RapidOCR

engine = RapidOCR()
# --serve: read image paths from stdin, one per line, answer one JSON line each (the reader keeps
# one process for a whole run, so the models load once)
paths = (l.strip() for l in sys.stdin) if sys.argv[1:] == ["--serve"] else iter(sys.argv[1:])
for path in paths:
    if not path:
        continue
    result, _ = engine(path)
    texts = []
    for box, text, score in result or []:
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        texts.append({"text": text, "confidence": round(float(score), 3),
                      "box": [float(min(xs)), float(min(ys)), float(max(xs) - min(xs)), float(max(ys) - min(ys))]})
    print(json.dumps({"image": path, "texts": texts}, ensure_ascii=False), flush=True)
