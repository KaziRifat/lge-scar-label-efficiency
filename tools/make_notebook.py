"""Convert src/lge_scar_study.py (cells separated by '# %%') into notebooks/LGE_LabelEfficient_Scar.ipynb."""
import sys
from pathlib import Path
import nbformat

src = Path(sys.argv[1] if len(sys.argv) > 1 else "src/lge_scar_study.py")
dst = Path(sys.argv[2] if len(sys.argv) > 2 else "notebooks/LGE_LabelEfficient_Scar.ipynb")
cells = []
for chunk in src.read_text().split("# %%")[1:]:
    if chunk.startswith(" [markdown]"):
        body = chunk[len(" [markdown]"):].strip("\n")
        cells.append(nbformat.v4.new_markdown_cell(
            "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.split("\n"))))
    else:
        cells.append(nbformat.v4.new_code_cell(chunk.strip("\n")))
nb = nbformat.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
dst.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, dst)
print(f"{len(cells)} cells -> {dst}")
