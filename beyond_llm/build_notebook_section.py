"""Insert (or replace) the "Muon variants beyond LLM training" section in the final notebook.

Only the new cells are executed (in a scratch notebook); archived cells and their saved outputs
are left untouched. The section goes right after the rebuilt-adaptive section (cells tagged
rebuild-dec2026). Text lives in beyond_llm/notebook_text.json; numbers come from
beyond_llm/results/run1 (summary.json, report.md, figures/).
Usage: python beyond_llm/build_notebook_section.py
"""
import copy
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "submission/final/analysis_training_runs_final.ipynb"
TAG = "beyond-llm-dec2026"
AFTER_TAG = "rebuild-dec2026"


def tagged(cell):
    cell.metadata["tags"] = [TAG]
    return cell


def md(text):
    return tagged(nbformat.v4.new_markdown_cell(text))


def code(text):
    return tagged(nbformat.v4.new_code_cell(text))


def cells():
    text = json.loads((ROOT / "beyond_llm/notebook_text.json").read_text())
    return [
        md(text["intro"]),
        code("import json\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, display\n"
             "REPO = Path.cwd().resolve().parents[1] if Path.cwd().name == 'final' else Path.cwd()\n"
             "RUN = REPO / 'beyond_llm' / 'results' / 'run1'\n"
             "beyond = json.loads((RUN / 'summary.json').read_text())\n"
             "report = (RUN / 'report.md').read_text()\n"
             "print('Loaded', (RUN / 'summary.json').relative_to(REPO), 'tasks:', ', '.join(beyond))"),
        md(text["formulations"]),
        md(text["overview"]),
        code("ARMS = ['baseline', 'muon', 'rms1', 'interp', 'normuon', 'adaptive']  # result-file keys\n"
             "NAME = {'baseline': 'baseline', 'muon': 'Muon', 'rms1': 'Muon-RMS', 'interp': 'Interp-0.25',\n"
             "        'normuon': 'NorMuon', 'adaptive': 'Adaptive-Exact'}\n"
             "rows = ['| task | metric | ' + ' | '.join(NAME[a] for a in ARMS) + ' |', '|---|---|' + '---:|' * len(ARMS)]\n"
             "for task, s in beyond.items():\n"
             "    cell = []\n"
             "    for arm in ARMS:\n"
             "        h = s['heldout'].get(arm)\n"
             "        if not h:\n"
             "            cell.append('')\n"
             "            continue\n"
             "        g = s['vs_muon'].get(arm)  # gain vs Muon, signed so positive is better\n"
             "        if g is None or g['n'] < 2 or g['lower'] == g['upper']:  # no verdict (degenerate interval)\n"
             "            mark = '' if g is None or g['lower'] != g['upper'] else ' †'\n"
             "        else:\n"
             "            mark = ' ▲' if g['lower'] > 0 else ' ▼' if g['upper'] < 0 else ''\n"
             "        cell.append(f\"{h['mean']:.4f}{mark}\")\n"
             "    rows.append(f\"| {task} | {s['metric']} | \" + ' | '.join(cell) + ' |')\n"
             "display(Markdown('\\n'.join(rows) + '\\n\\n▲/▼: 95% paired interval vs. Muon entirely better/worse. '\n"
             "                 '†: degenerate interval (both seeds gave the same difference), no verdict.'))\n"
             "display(Image(filename=str(REPO / 'submission' / 'final' / 'followup_figures' / 'beyond_gains.png')))"),
        md(text["details"]),
        code("display(Markdown(report.split('\\n', 1)[1]))"),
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
