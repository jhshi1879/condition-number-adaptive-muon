"""Insert (or replace) the "Follow-up experiments" section in the final notebook.

Only the new cells are executed (in a scratch notebook); the archived cells and their
saved outputs are left untouched. Usage: python diagnostics/build_notebook_section.py
"""
import copy
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "submission/final/analysis_training_runs_final.ipynb"
TAG = "followup-dec2026"


def md(text):
    c = nbformat.v4.new_markdown_cell(text)
    c.metadata["tags"] = [TAG]
    return c


def code(text):
    c = nbformat.v4.new_code_cell(text)
    c.metadata["tags"] = [TAG]
    return c


def cells():
    text = json.loads((ROOT / "diagnostics/notebook_followup_text.json").read_text())
    out = [md(text["intro"])]
    out.append(code(
        "import json\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, display\n"
        "REPO = Path.cwd().resolve().parents[1] if Path.cwd().name == 'final' else Path.cwd()\n"
        "RES = REPO / 'diagnostics' / 'results'\n"
        "summary = json.loads((RES / 'summary.json').read_text())\n"
        "pilot = json.loads((REPO / 'pilot' / 'results' / 'run1' / 'summary.json').read_text())\n"
        "print('Loaded', (RES / 'summary.json').relative_to(REPO))"))
    out.append(md(text["pilot"]))
    out.append(code(
        "rows = ['| alpha | lr | mean final loss (seeds 0-2) |', '|---|---|---:|']\n"
        "for a, by_lr in pilot['grid'].items():\n"
        "    for lr, v in sorted(by_lr.items(), key=lambda kv: float(kv[0])):\n"
        "        rows.append(f\"| {a} | {lr} | {v['mean']:.4f} |\")\n"
        "display(Markdown('\\n'.join(rows)))\n"
        "pc = pilot['paired_confirm']\n"
        "print(f\"Held-out paired difference (Interp-0.25 minus Muon-RMS): {pc['mean']:+.4f}, 95% CI [{pc['lower']:+.4f}, {pc['upper']:+.4f}], n={pc['n']}\")"))
    out.append(md(text["adaptive_pilot"]))
    out.append(code(
        "adaptive = json.loads((REPO / 'pilot' / 'results' / 'adaptive' / 'summary.json').read_text())\n"
        "rows = ['| alpha | lr | mean final loss (seeds 0-2) |', '|---|---|---:|']\n"
        "for a, by_lr in adaptive['grid'].items():\n"
        "    for lr, v in sorted(by_lr.items(), key=lambda kv: float(kv[0])):\n"
        "        rows.append(f\"| {a} | {lr} | {v['mean']:.4f} |\")\n"
        "display(Markdown('\\n'.join(rows)))\n"
        "print('Held-out losses:', {a: [round(x, 4) for x in v] for a, v in adaptive['confirm'].items()})\n"
        "print('Mean Adaptive-Moment alpha per held-out seed:', [round(x, 3) for x in adaptive['mean_alpha']['adaptive']])\n"
        "pc = adaptive['paired_confirm']\n"
        "print(f\"Held-out paired difference (Adaptive-Moment minus Muon-RMS): {pc['mean']:+.4f}, 95% CI [{pc['lower']:+.4f}, {pc['upper']:+.4f}], n={pc['n']}\")"))
    out.append(md(text["exp1"]))
    out.append(code(
        "display(Image(filename=str(RES / 'offline' / 'polynomial_gain_curves.png')))\n"
        "steps = json.loads((RES / 'offline' / 'alpha1_step_check.json').read_text())\n"
        "rows = ['| shape | log-sd | cos(poly, polar) | cos(NS5, polar) | recorded step RMS / Muon |', '|---|---:|---:|---:|---:|']\n"
        "rows += [f\"| {r['shape']} | {r['log_sd']} | {r['cos_poly_polar']:.3f} | {r['cos_ns5_polar']:.3f} | {r['recorded_step_rms_over_muon']:.3f} |\" for r in steps]\n"
        "display(Markdown('\\n'.join(rows)))\n"
        "rows = ['| run (500 steps, 124M, H100) | final val loss | step avg (ms) |', '|---|---:|---:|']\n"
        "rows += [f\"| {k} | {v['val_loss']:.4f} | {v['step_avg_ms']:.0f} |\" for k, v in summary['exp1'].items() if 'val_loss' in v]\n"
        "display(Markdown('\\n'.join(rows)))\n"
        "print({k: v for k, v in summary['exp1'].items() if k.startswith('svd_')})\n"
        "display(Image(filename=str(RES / 'figures' / 'exp1_alpha1_vs_muon.png')))"))
    out.append(md(text["exp2"]))
    out.append(code(
        "display(Markdown('\\n'.join(['| metric | median over blocks and steps |', '|---|---:|'] + "
        "[f'| {k} | {v:.4g} |' for k, v in summary['exp2'].items()])))\n"
        "display(Image(filename=str(RES / 'figures' / 'exp2_estimator_and_polynomial_vs_svd.png')))\n"
        "display(Image(filename=str(RES / 'figures' / 'exp2_spectra_examples.png')))"))
    out.append(md(text["exp3"]))
    out.append(code(
        "rows = ['| matrix | mean alpha | first | last | min | max | mean kappa-hat |', '|---|---:|---:|---:|---:|---:|---:|']\n"
        "rows += [f\"| {k} | {v['alpha_mean']:.3f} | {v['alpha_first']:.3f} | {v['alpha_last']:.3f} | {v['alpha_min']:.3f} | {v['alpha_max']:.3f} | {v['kappa_hat_mean']:.1f} |\" for k, v in summary['exp3'].items()]\n"
        "display(Markdown('\\n'.join(rows)))\n"
        "display(Image(filename=str(RES / 'figures' / 'exp3_alpha_kappa_per_layer.png')))\n"
        "display(Image(filename=str(RES / 'figures' / 'exp3_alpha_heatmap.png')))"))
    out.append(md(text["exp4"]))
    out.append(code(
        "rows = ['| run (124M, 6,200 steps) | final val loss | step avg (ms) |', '|---|---:|---:|']\n"
        "rows += [f\"| {k} | {v['val_loss']:.4f} | {v['step_avg_ms']:.0f} |\" for k, v in summary['exp4'].items() if 'val_loss' in v]\n"
        "display(Markdown('\\n'.join(rows)))\n"
        "last = summary['exp4']['Adaptive, warmdown 1800 (H100, this run)']['step']\n"
        "if last < 6200:\n"
        "    print('Note: the new run stopped early; its last logged value is at step', last)\n"
        "display(Image(filename=str(RES / 'figures' / 'exp4_matched_warmdown.png')))\n"
        "display(Image(filename=str(RES / 'figures' / 'speedruns_all_models.png')))"))
    out.append(md(text["conclusion"]))
    return out


def main():
    nb = nbformat.read(NB, as_version=4)
    nb.cells = [c for c in nb.cells if TAG not in c.get("metadata", {}).get("tags", [])]
    new = cells()
    scratch = nbformat.v4.new_notebook(cells=copy.deepcopy(new), metadata=copy.deepcopy(nb.metadata))
    NotebookClient(scratch, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(NB.parent)}}).execute()
    # insert after "Final Considerations and Reproducibility" (before the repository link)
    idx = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown"
               and "".join(c.source).startswith("## Final Considerations and Reproducibility")) + 1
    nb.cells[idx:idx] = scratch.cells
    nbformat.write(nb, NB)
    print(f"inserted {len(scratch.cells)} cells at index {idx}")


if __name__ == "__main__":
    main()
