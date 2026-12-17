"""Insert (or replace) the "Partial whitening at starved step sizes" section in the final notebook.

Only the new cells are executed (in a scratch notebook); archived cells and their saved
outputs are left untouched. The section goes right after the "Follow-up experiments"
section (cells tagged followup-dec2026). Text lives in starved/notebook_text.json.
Usage: python starved/build_notebook_section.py
"""
import copy
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "submission/final/analysis_training_runs_final.ipynb"
TAG = "starved-dec2026"
AFTER_TAG = "followup-dec2026"


def tagged(cell):
    cell.metadata["tags"] = [TAG]
    return cell


def md(text):
    return tagged(nbformat.v4.new_markdown_cell(text))


def code(text):
    return tagged(nbformat.v4.new_code_cell(text))


def cells():
    text = json.loads((ROOT / "starved/notebook_text.json").read_text())
    return [
        md(text["intro"]),
        code("import json\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, display\n"
             "REPO = Path.cwd().resolve().parents[1] if Path.cwd().name == 'final' else Path.cwd()\n"
             "RUN = REPO / 'starved' / 'results' / 'run1'\n"
             "starved = json.loads((RUN / 'summary.json').read_text())\n"
             "report = (RUN / 'report.md').read_text()\n"
             "print('Loaded', (RUN / 'summary.json').relative_to(REPO))"),
        md(text["lowlr"]),
        code("def section(n):\n"
             "    # body of report.md section n, without its heading line\n"
             "    body = report.split(f'## {n}.')[1].split(f'## {n + 1}.')[0].split('\\n', 1)[1]\n"
             "    return body.split('Mean step time')[0]\n"
             "display(Markdown(section(1)))\n"
             "display(Image(filename=str(RUN / 'figures' / 'lowlr_loss_vs_lr.png')))"),
        md(text["late"]),
        code("display(Markdown(section(2)))\n"
             "display(Image(filename=str(RUN / 'figures' / 'late_curves.png')))"),
        md(text["finetune"]),
        code("display(Markdown(section(3)))\n"
             "display(Image(filename=str(RUN / 'figures' / 'paired_differences.png')))"),
        md(text["conclusion"]),
    ]


def main():
    nb = nbformat.read(NB, as_version=4)
    nb.cells = [c for c in nb.cells if TAG not in c.get("metadata", {}).get("tags", [])]
    new = cells()
    scratch = nbformat.v4.new_notebook(cells=copy.deepcopy(new), metadata=copy.deepcopy(nb.metadata))
    NotebookClient(scratch, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(NB.parent)}}).execute()
    idx = max(i for i, c in enumerate(nb.cells)
              if AFTER_TAG in c.get("metadata", {}).get("tags", [])) + 1
    nb.cells[idx:idx] = scratch.cells
    nbformat.write(nb, NB)
    print(f"inserted {len(scratch.cells)} cells at index {idx}")


if __name__ == "__main__":
    main()
