"""Trainer tool: turn tools/notebook_src/*.py into the Dxx notebooks (and optionally run them).

    python tools/build_notebooks.py          # write the notebooks
    python tools/build_notebooks.py --run    # write AND execute them (needs Docker running)

Source format: `# %% [markdown]` starts a text cell (lines start with "# "), `# %%` starts a code cell.
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def parse(text):
    cells, kind, lines = [], None, []

    def flush():
        body = "\n".join(lines).strip("\n")
        if kind == "markdown":
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(body))
        elif kind == "code" and body.strip():
            cells.append(nbformat.v4.new_code_cell(body))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        else:
            lines.append(line)
    flush()
    return cells


def main():
    run = "--run" in sys.argv
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    for src in sorted((ROOT / "tools/notebook_src").glob("D[0-9][0-9]_*.py")):
        if only and not any(src.stem.startswith(o) for o in only):
            continue
        nb = nbformat.v4.new_notebook(cells=parse(src.read_text(encoding="utf-8")))
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        if run:
            print("running", src.stem, flush=True)
            NotebookClient(nb, timeout=900, kernel_name="python3",
                           resources={"metadata": {"path": str(ROOT)}}).execute()
        out = ROOT / f"{src.stem}.ipynb"
        nbformat.write(nb, out)
        print("wrote", out.name)


if __name__ == "__main__":
    main()
