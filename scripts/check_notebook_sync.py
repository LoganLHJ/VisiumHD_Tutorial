"""Fail if a notebook and its text source in notebooks/source/ differ.

Each notebooks/NN_name.ipynb is paired with notebooks/source/NN_name.py
(jupytext py:percent, see jupytext.toml). Edit either side, then run
    jupytext --sync notebooks/*.ipynb
"""
import sys
from pathlib import Path

import jupytext

ROOT = Path(__file__).resolve().parents[1]


def cells(nb):
    return [(c.cell_type, c.source.strip()) for c in nb.cells]


def main() -> int:
    bad = []
    for ipynb in sorted((ROOT / "notebooks").glob("*.ipynb")):
        src = ROOT / "notebooks" / "source" / (ipynb.stem + ".py")
        if not src.exists():
            bad.append(f"{ipynb.name}: no source {src.relative_to(ROOT)}")
            continue
        if cells(jupytext.read(ipynb)) != cells(jupytext.read(src)):
            bad.append(f"{ipynb.name} and {src.relative_to(ROOT)} differ")
    for msg in bad:
        print("OUT OF SYNC:", msg)
    print("Notebook sources in sync" if not bad else "Run: jupytext --sync notebooks/*.ipynb")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
