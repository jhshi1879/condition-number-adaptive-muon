# Project wiki: rules for every change

The wiki is the GitHub Pages site at
https://jhshi1879.github.io/condition-number-adaptive-muon/. It is built by
`build_site.py` (in this folder, needs pandoc) and deployed by
`.github/workflows/pages.yml` on every push to `main` that touches `submission/final/`. Follow these rules whenever the report, summary or notebook changes.

## Pages
- `index.html` is the main page. It holds the **full report** (`paper.pdf`) with the
  same wording, figures, tables, numbering and references; only the formatting differs.
- `summary.html` is `SUMMARY.md`, the short text-only companion.
- `notebook.html` is the final notebook with its saved outputs (no cell is executed).
- Every page links to the others, to both PDFs and to the repository.

## Look
- Encyclopedia style: serif title, contents sidebar, collapsible sections with
  "expand / collapse all", plain white pages. Do **not** use Wikipedia's name or logo.
- Styling lives in `style.css`; pages are self-contained (images embedded).

## Structure
- In each experiment section, the **formal setup comes before the results**: data,
  model, loss, which parameters each arm trains, metric, then tables and figures.
- Keep the report, summary, notebook and wiki in the same order.

## Links
- Every section and subsection has a copy-link icon and a **permanent anchor**.
- Report anchors are LaTeX `\label` names (e.g. `#sec:beyond`, `#sec:beyond-tasks`) or
  number-free slugs of the heading; summary and notebook anchors are number-free slugs.
  A repeated heading is prefixed with its parent section's anchor.
- Keep labels and heading text stable. If a heading must be renamed or given a
  `\label`, add its old anchor to `OLD_ANCHORS` in `build_site.py` so shared links work.

## Writing
- Write as a scientific paper. Give the **scientific reason** for each experiment, never
  who asked for it, reviews, costs, pods or other project logistics.
- Claims must match the evidence: scope them (model size, budget, seeds) and say what
  was not tested. Numbers come from saved results and never change in a rewrite.
- Review the writing like a paper reviewer (clarity, tone, supported claims, structure)
  before each push.

## Updating (all artifacts together)
A change to any one of these means checking all of them in the same commit:
`paper.pdf` (from `paper*.tex`), the wiki pages, `SUMMARY.md`, the notebook and its PDF,
`README.txt`, the experiment `RESULTS.md` files and `submission_bundle.zip`.

Paths are from the repository root.
1. In `submission/final`: `pdflatex paper.tex` twice (the wiki reads numbering from
   `paper.aux`).
2. Rebuild changed notebook sections with their `*/build_notebook_section.py` scripts,
   then in `submission/final`: `jupyter nbconvert --to pdf
   analysis_training_runs_final.ipynb`.
3. `python submission/final/site/build_site.py`, then check that no page has duplicate
   ids or broken `#` links.
4. Refresh the changed files in `submission_bundle.zip` (`deliverables/` and
   `src/<area>/`, with `zip -r`), commit the built pages with their sources, push, and
   confirm the Pages workflow passed and the live pages show the change.
