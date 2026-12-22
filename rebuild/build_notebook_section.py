"""Insert (or replace) the "Adaptive-Exact" (rebuilt adaptive Muon) section in the final notebook.

The section goes right after the "Follow-up experiments" and starved-step cells. Only the
new cells are executed (in a scratch notebook); archived cells and their outputs are untouched.
The markdown text lives in rebuild/notebook_text.json; the code cells read rebuild/results/.
Usage: python rebuild/build_notebook_section.py
"""
import copy
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "submission/final/analysis_training_runs_final.ipynb"
TAG = "rebuild-dec2026"
AFTER_TAGS = ("followup-dec2026", "starved-dec2026")  # insert after the last of these


def cell(kind, text):
    c = nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text)
    c.metadata["tags"] = [TAG]
    return c


def cells():
    text = json.loads((ROOT / "rebuild/notebook_text.json").read_text())
    return [
        cell("md", text["intro"]),
        cell("code",
             "import json\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, display\n"
             "REPO = Path.cwd().resolve().parents[1] if Path.cwd().name == 'final' else Path.cwd()\n"
             "RB = REPO / 'rebuild' / 'results'\n"
             "rb = json.loads((RB / 'summary.json').read_text())\n"
             "off = json.loads((RB / 'offline_check.json').read_text())['summary']\n"
             "print('Loaded', (RB / 'summary.json').relative_to(REPO))"),
        cell("md", text["offline"]),
        cell("code",
             "keys = ['kappa_exact_95_5', 'kappa_moment_proxy', 'alpha_new', 'alpha_old', 'cos_eigh_vs_target',\n"
             "        'tail10_gain_ratio_eigh', 'cos_cheb_vs_target', 'tail10_gain_ratio_cheb',\n"
             "        'cos_recorded_poly_vs_target', 'tail10_gain_ratio_recorded_poly']\n"
             "display(Markdown('\\n'.join(['| metric (median over 72 blocks) | value |', '|---|---:|'] +\n"
             "                            [f'| {k} | {off[k]:.4g} |' for k in keys])))"),
        cell("md", text["equivalence"]),
        cell("code",
             "rows = ['| comparison with Muon (seed 0, lr x1) | steps | max abs diff | mean abs diff |', '|---|---:|---:|---:|']\n"
             "rows += [f\"| {k} | {v['steps_compared']} | {v['max_abs_diff']:.4f} | {v['mean_abs_diff']:.5f} |\" for k, v in rb['equivalence'].items()]\n"
             "display(Markdown('\\n'.join(rows)))"),
        cell("md", text["sweep"]),
        cell("code",
             "rows = ['| run | GPU | final val loss @500 | step avg (ms) |', '|---|---|---:|---:|']\n"
             "rows += [f\"| {k} | {v['gpu']} | {v['final_val']:.4f} | {v['step_avg_ms']:.0f} |\" for k, v in sorted(rb['runs'].items())]\n"
             "display(Markdown('\\n'.join(rows)))\n"
             "print('Best lr multipliers (seed 0):', {k: v['lr_mult'] for k, v in rb['best'].items()})\n"
             "rows = ['| seed | GPU | Muon | Adaptive-Exact | Adaptive-Exact - Muon |', '|---:|---|---:|---:|---:|']\n"
             "rows += [f\"| {p['seed']} | {p['gpu']} | {p['muon']:.4f} | {p['adapt']:.4f} | {p['diff']:+.4f} |\" for p in rb['paired']]\n"
             "display(Markdown('\\n'.join(rows)))\n"
             "ci = rb['paired_ci']\n"
             "print(f\"Paired difference (Adaptive-Exact minus Muon): {ci['mean']:+.4f}, 95% CI [{ci['lower']:+.4f}, {ci['upper']:+.4f}], n={ci['n']}\")\n"
             "display(Image(filename=str(RB / 'figures' / 'rebuild_lr_sweep.png')))"),
        cell("md", text["alpha"]),
        cell("code",
             "for k, v in rb['alpha'].items():\n"
             "    print(k, 'mean alpha', round(v['mean_alpha'], 3), {t: round(a, 3) for t, a in v['mean_alpha_by_type'].items()})\n"
             "display(Image(filename=str(RB / 'figures' / 'rebuild_alpha_by_type.png')))"),
        cell("md", text["conclusion"]),
    ]


def main():
    nb = nbformat.read(NB, as_version=4)
    nb.cells = [c for c in nb.cells if TAG not in c.get("metadata", {}).get("tags", [])]
    new = cells()
    scratch = nbformat.v4.new_notebook(cells=copy.deepcopy(new), metadata=copy.deepcopy(nb.metadata))
    NotebookClient(scratch, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(NB.parent)}}).execute()
    idx = max(i for i, c in enumerate(nb.cells)
              if set(AFTER_TAGS) & set(c.get("metadata", {}).get("tags", []))) + 1
    nb.cells[idx:idx] = scratch.cells
    nbformat.write(nb, NB)
    print(f"inserted {len(scratch.cells)} cells at index {idx}")


if __name__ == "__main__":
    main()
