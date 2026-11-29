"""The released text keeps its own rules: every work it cites is in the reference list with a year and a lasting
link, every entry is cited, and every dependency the requirement files pin is named with its licence in the README.
(Every number is traced separately, by osaudit: osaudit.toml.)"""

from __future__ import annotations

import re

import pytest
from conftest import ROOT

STORY = (ROOT / "docs" / "story.md").read_text()
BODY, _, REFS = STORY.partition("\n## References\n")
CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)(?:,\s*[^\]]*)?\](?!\()")  # [4], [2, 32, 33], [1, Table 7]; not [text](link)


def entries() -> dict[int, str]:
    out, cur = {}, None
    for line in REFS.splitlines():
        m = re.match(r"^(\d+)\. (.*)", line)
        if m:
            cur = int(m.group(1))
            out[cur] = m.group(2)
        elif cur is not None and line.startswith("   "):
            out[cur] += " " + line.strip()
    return out


def cited() -> set[int]:
    return {int(n) for m in CITE.finditer(BODY) for n in re.findall(r"\d+", m.group(1))}


def test_references_are_numbered_one_to_n():
    nums = sorted(entries())
    assert nums == list(range(1, len(nums) + 1))


def test_every_citation_has_an_entry_and_every_entry_is_cited():
    refs, used = set(entries()), cited()
    assert used <= refs, f"cited but not listed: {sorted(used - refs)}"
    assert refs <= used, f"listed but never cited: {sorted(refs - used)}"


@pytest.mark.parametrize("n, text", sorted(entries().items()))
def test_every_entry_has_a_year_and_a_lasting_link(n, text):
    assert re.search(r"\b(19|20)\d\d\b", text), f"[{n}] has no year: {text[:80]}"
    assert re.search(r"\]\((https?://[^)]+)\)", text), f"[{n}] has no link: {text[:80]}"


PACKAGES = {  # pip name -> how the README names it
    "torch": "PyTorch", "transformers": "Transformers", "huggingface_hub": "huggingface_hub", "safetensors": "safetensors",
    "numpy": "NumPy", "pillow": "Pillow", "pyarrow": "PyArrow", "mlx": "MLX", "mlx-vlm": "mlx-vlm",
    "rapidocr-onnxruntime": "RapidOCR", "onnxruntime": "ONNX Runtime", "opencv-python-headless": "OpenCV",
    "flatbuffers": "flatbuffers", "packaging": "packaging", "protobuf": "protobuf", "pyclipper": "pyclipper",
    "PyYAML": "PyYAML", "shapely": "Shapely", "six": "six", "pytest": "pytest", "ruff": "ruff",
}


def pinned() -> set[str]:
    names = set()
    for f in ROOT.glob("requirements*.txt"):
        for line in f.read_text().splitlines():
            line = line.split("#")[0].strip()
            if line and not line.startswith("-"):
                names.add(re.split(r"[=<>\[ ]", line)[0])
    return names


def test_every_pinned_dependency_is_named_with_its_licence():
    licences = (ROOT / "README.md").read_text().partition("## Licences")[2]
    unknown = pinned() - set(PACKAGES)
    assert not unknown, f"add these to PACKAGES and to the README's licences: {sorted(unknown)}"
    missing = [PACKAGES[p] for p in pinned() if PACKAGES[p] not in licences]
    assert not missing, f"not in the README's licences: {missing}"


def test_every_table_starts_with_a_header_row():
    """A row cut off from its table by a blank line renders as text: each block of | rows needs its |---| line."""
    bad = []
    for path in sorted(ROOT.rglob("*.md")):
        if any(part.startswith(".") or part in ("data", "runs") for part in path.relative_to(ROOT).parts):
            continue
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.startswith("|") and (i == 0 or not lines[i - 1].startswith("|")):
                if i + 1 >= len(lines) or not re.match(r"^\|\s*:?-{3,}", lines[i + 1]):
                    bad.append(f"{path.relative_to(ROOT)}:{i + 1}")
    assert not bad, f"table rows without a header: {bad}"
