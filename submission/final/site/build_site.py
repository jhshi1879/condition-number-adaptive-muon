"""Build the static web pages for the final submission (GitHub Pages).

Writes three self-contained pages into submission/final/:
  index.html     - the full report (paper.tex with every input and appendix), same wording
                   as paper.pdf; numbers for sections, figures, tables, cross-references
                   and citations come from paper.aux, so run pdflatex first
  summary.html   - SUMMARY.md
  notebook.html  - analysis_training_runs_final.ipynb, read-only, with saved outputs

All pages get a sticky table of contents and collapsible sections; code cells are
collapsed by default. No notebook cell is executed. Requires pandoc on PATH.
Usage: python submission/final/site/build_site.py
"""
import base64
import html
import itertools
import json
import posixpath
import re
import subprocess
from pathlib import Path

FINAL = Path(__file__).resolve().parent.parent
CSS = (Path(__file__).resolve().parent / "style.css").read_text()
TITLE = "Condition-number-adaptive Muon"
REPO = "https://github.com/jhshi1879/condition-number-adaptive-muon"
NAV = [
    ("index.html", "Report"),
    ("summary.html", "Summary"),
    ("notebook.html", "Notebook"),
    ("paper.pdf", "Report (PDF)"),
    ("analysis_training_runs_final.pdf", "Notebook (PDF)"),
    (REPO, "Repository"),
]
HEADING = re.compile(r"^(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
DEPLOYED = {"index.html", "summary.html", "notebook.html", "paper.pdf", "analysis_training_runs_final.pdf",
            "analysis_training_runs_final.ipynb", "SUMMARY.md", "README.txt"}  # see pages.yml
HREF = re.compile(r'(href|src)="([^"#:][^":]*?)"')
SCRIPT = re.compile(r"<script\b.*?</script>|<button\b.*?</button>", re.S | re.I)


def fix_links(text, base):
    """Point relative links to files the site does not publish at the repository on GitHub.

    base is the repository folder the links are relative to.
    """
    def repl(m):
        attr, target = m.groups()
        if target in DEPLOYED or target.startswith("data"):
            return m.group(0)
        path = posixpath.normpath(posixpath.join(base, target))
        return f'{attr}="{REPO}/tree/main/{path}"'
    return HREF.sub(repl, text)


def markdown_to_html(chunks):
    """Convert many markdown chunks with one pandoc call; returns one HTML string per chunk."""
    if not chunks:
        return []
    marker = "PANDOCSPLIT7f3a"
    joined = "\n\n".join(f"{c}\n\n<div class=\"{marker}\"></div>" for c in chunks)
    out = subprocess.run(
        ["pandoc", "--from", "markdown+tex_math_dollars-raw_tex", "--to", "html5", "--mathml"],
        input=joined, capture_output=True, text=True, check=True).stdout
    parts = re.split(rf'<div class="{marker}">\s*</div>', out)
    check(len(parts) == len(chunks) + 1, "pandoc split mismatch")
    return parts[:-1]


def split_markdown(text):
    """Yield ("heading", level, title) and ("text", markdown) items, ignoring # inside code fences."""
    items, buf, fenced = [], [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        m = None if fenced else HEADING.match(line)
        if m:
            if "".join(buf).strip():
                items.append(("text", "\n".join(buf)))
            buf = []
            items.append(("heading", len(m.group(1)), m.group(2)))
        else:
            buf.append(line)
    if "".join(buf).strip():
        items.append(("text", "\n".join(buf)))
    return items


def plain_text(title):
    text = re.sub(r"<annotation[^>]*>.*?</annotation>|<span class=\"secno\">[^<]*</span>", "", title, flags=re.S)
    return html.unescape(re.sub(r"<[^>]+>|\$", "", text)).strip()


def slug(title, used, parent=""):
    """A section anchor that survives renumbering: numbers and "report Section N" are left
    out, and a repeated heading is qualified by its parent's anchor before any counter."""
    text = re.sub(r"^\d+\.\s*", "", plain_text(title))
    text = re.sub(r",?\s*report section [0-9A-Z.]+", "", text, flags=re.I)
    base = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"
    if base in used and parent:
        base = f"{parent}-{base}"
    s, n = base, 2
    while s in used:
        s, n = f"{base}-{n}", n + 1
    used.add(s)
    return s


def join_text(value):
    return "".join(value) if isinstance(value, list) else value


def render_outputs(outputs, md_queue):
    parts = []
    for o in outputs:
        kind = o["output_type"]
        if kind == "stream":
            parts.append(f'<pre class="out">{html.escape(join_text(o["text"]))}</pre>')
        elif kind == "error":
            tb = ANSI.sub("", "\n".join(o.get("traceback", [])))
            parts.append(f'<pre class="out err">{html.escape(tb)}</pre>')
        else:
            data = o.get("data", {})
            if "image/png" in data:
                png = join_text(data["image/png"]).replace("\n", "")
                parts.append(f'<figure class="out"><img alt="notebook output" src="data:image/png;base64,{png}"></figure>')
            elif "text/html" in data:
                # drop notebook-host widgets (scripts, buttons) that cannot work on a static page
                parts.append(f'<div class="out html">{SCRIPT.sub("", join_text(data["text/html"]))}</div>')
            elif "text/markdown" in data:
                md_queue.append(join_text(data["text/markdown"]))
                parts.append(("md", len(md_queue) - 1))
            elif "text/plain" in data:
                parts.append(f'<pre class="out">{html.escape(join_text(data["text/plain"]))}</pre>')
    return parts


def build_tree(items):
    """items: ("heading", level, title) or ("html", str). Returns nested sections."""
    root = {"level": 0, "title": None, "body": [], "children": []}
    stack = [root]
    for item in items:
        if item[0] == "heading":
            level = item[1]
            while stack[-1]["level"] >= level:
                stack.pop()
            node = {"level": level, "title": item[2], "body": [], "children": [],
                    "id": item[3] if len(item) > 3 else None}
            stack[-1]["children"].append(node)
            stack.append(node)
        else:
            stack[-1]["body"].append(item[1])
    return root


# Anchors that were published before a heading was renamed or given a \label: new anchor ->
# old anchors. Each old anchor stays reachable as a hidden target at the renamed heading.
# Sections (rendered by render_tree, any page) and report \paragraph headings both qualify.
OLD_ANCHORS = {
    # report (index.html) sections
    "contributions-and-organization": ["summary"],
    "sec:lrpilot": ["lr-tuned-pilot-linear-interpolation-versus-muon"],
    "sec:background": ["project-description", "background-and-research-questions"],
    "sec:methods": ["methods"],
    "models-and-optimizers": ["models-and-optimizer-revisions"],
    "sec:results": ["results"],
    "what-the-diagnostics-support": ["what-the-new-evidence-supports"],
    "sec:limitations": ["limitations-and-reproducibility"],
    "sec:conclusion": ["conclusion"],
    "original-adaptive-moment-pilot": ["original-adaptive-pilot"],
    "experiments-2-and-3-what-adaptive-moment-actually-does": ["experiments-2-and-3-what-the-adaptive-rule-actually-does"],
    "app:configuration-original-adaptive-moment-pilot": ["app:configuration-original-adaptive-pilot"],
    # report \paragraph headings (pandoc ids)
    "where-could-a-variant-help": ["where-might-a-variation-work-better"],
    "limitations.": ["incidents-and-limitations."],
    # summary.html sections
    "diagnosing-the-adaptive-moment-pilot": ["diagnosing-the-adaptive-pilot", "follow-up-diagnostics-december-2026"],
    "original-adaptive-moment-pilot-124m-single-runs": ["original-adaptive-pilot-124m-single-runs"],
    "interp-0-25-at-below-optimal-learning-rates-6-layer": ["partial-whitening-at-starved-step-sizes-6-layer"],
    "adaptive-exact-adaptive-muon-rebuilt-on-muon-s-update-path-124m": ["rebuilt-adaptive-muon-on-muon-s-update-path-124m"],
    # notebook.html sections
    "lr-tuned-pilot-interp-0-25-versus-muon-rms-six-layer-model":
        ["lr-tuned-pilot-linear-interpolation-alpha-0-25-versus-muon-six-layer-model"],
    "lr-tuned-pilot-adaptive-moment-versus-muon-rms-six-layer-model":
        ["lr-tuned-pilot-original-adaptive-alpha-versus-muon-six-layer-model"],
    "experiment-4-adaptive-moment-with-the-matched-1-800-step-warmdown-124m":
        ["experiment-4-adaptive-muon-with-the-matched-1-800-step-warmdown-124m"],
    "interp-0-25-at-below-optimal-learning-rates-december-2026": ["partial-whitening-at-starved-step-sizes-december-2026"],
    "adaptive-exact-adaptive-muon-rebuilt-on-muon-s-update-path-december-2026": ["rebuilt-adaptive-muon-december-2026"],
    "adaptive-exact-adaptive-muon-rebuilt-on-muon-s-update-path-december-2026-conclusion":
        ["rebuilt-adaptive-muon-december-2026-conclusion"],
}


def render_tree(node, titles_html, used, depth=0, parent=""):
    """Render sections as nested <details>; returns (html, toc_html)."""
    body = "".join(node["body"])
    html_parts, toc_parts = [body], []
    for child in node["children"]:
        title_html = titles_html[id(child)]
        # LaTeX \label names (they contain ':') are kept; everything else gets a stable slug
        if child.get("id") and ":" in child["id"] and child["id"] not in used:
            anchor = child["id"]
            used.add(anchor)
        else:
            anchor = slug(child["title"], used, parent)
        label = html.escape(plain_text(child["title"]), quote=True)
        aliases = OLD_ANCHORS.get(anchor, [])
        check(not used.intersection(aliases), f"old anchor of {anchor} collides with another anchor")
        used.update(aliases)
        alias_html = "".join(f'<span id="{a}" class="old-anchor"></span>' for a in aliases)
        inner, inner_toc = render_tree(child, titles_html, used, depth + 1, anchor)
        tag = f"h{min(depth + 2, 6)}"
        html_parts.append(
            f'<details class="sec lvl{depth}" open id="{anchor}"><summary><{tag}>{title_html}</{tag}>'
            f'<a class="sec-link" href="#{anchor}" title="Copy link to this section" aria-label="Copy link to section: {label}">&#128279;</a></summary>'
            f'<div class="sec-body">{alias_html}{inner}</div></details>')
        sub = f"<ul>{inner_toc}</ul>" if inner_toc and depth < 2 else ""
        toc_parts.append(f'<li><a href="#{anchor}">{title_html}</a>{sub}</li>')
    return "".join(html_parts), "".join(toc_parts)


def titles_to_html(root):
    nodes, stack = [], [root]
    while stack:
        n = stack.pop()
        nodes.extend(n["children"])
        stack.extend(n["children"])
    # escape "1. Title" so pandoc does not turn a numbered heading into a list
    rendered = markdown_to_html([re.sub(r"^(\d+)\.", r"\1\\.", n["title"]) for n in nodes])
    return {id(n): re.sub(r"^<p>|</p>\s*$", "", r.strip()) for n, r in zip(nodes, rendered)}


def page(current, title, lead_html, article_html, toc_html, note, link_base):
    article_html = fix_links(article_html, link_base)
    lead_html = fix_links(lead_html, link_base)
    nav = "".join(
        f'<a class="{"on" if href == current else ""}" href="{href}">{label}</a>' for href, label in NAV)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} - {TITLE}</title>
<style>{CSS}</style></head>
<body>
<header class="top"><a class="site" href="index.html">{TITLE}</a><nav>{nav}</nav></header>
<div class="layout">
<aside class="toc"><div class="toc-head">Contents <button type="button" onclick="toggleAll()">expand / collapse all</button></div>
<ul><li><a href="#top">(Top)</a></li>{toc_html}</ul></aside>
<main id="top">
<h1 class="title">{html.escape(title)}</h1>
<div class="tagline">{note}</div>
{lead_html}
{article_html}
<div id="sec-link-status" class="visually-hidden" aria-live="polite"></div>
<footer>Built from the repository by <code>submission/final/site/build_site.py</code>. Source: <a href="{REPO}">{REPO.removeprefix("https://")}</a>.</footer>
</main></div>
<script>
function toggleAll() {{
  const all = document.querySelectorAll('details.sec');
  const open = [...all].some(d => !d.open);
  all.forEach(d => d.open = open);
}}
// open every collapsed section around the target of a link, then scroll to it
function reveal(hash, scroll) {{
  if (!hash || hash.length < 2) return;
  let target = document.getElementById(decodeURIComponent(hash.slice(1)));
  for (let el = target; el; el = el.parentElement) if (el.tagName === 'DETAILS') el.open = true;
  if (target && scroll) target.scrollIntoView();
}}
document.addEventListener('click', e => {{
  const link = e.target.closest('a.sec-link');
  if (link) {{
    // copy the section's permanent URL; preventDefault also stops the section toggling
    e.preventDefault();
    const hash = link.getAttribute('href');
    const url = location.href.split('#')[0] + hash;
    history.replaceState(null, '', hash);
    const show = ok => {{
      const cls = ok ? 'copied' : 'copy-failed';
      link.classList.add(cls);
      document.getElementById('sec-link-status').textContent = ok ? 'Link copied' : 'Copy failed; the address bar now has the link';
      setTimeout(() => link.classList.remove(cls), 1500);
    }};
    if (navigator.clipboard) navigator.clipboard.writeText(url).then(() => show(true), () => show(false)); else show(false);
    return;
  }}
  const a = e.target.closest('a[href^="#"]');
  if (a) reveal(a.getAttribute('href'), false);
}});
window.addEventListener('hashchange', () => reveal(location.hash, true));
reveal(location.hash, true);
</script>
</body></html>
"""


def build_summary():
    text = (FINAL / "SUMMARY.md").read_text()
    items = split_markdown(text)
    # first heading is the page title; text before the first ## is the lead
    title = items[0][2]
    rest = items[1:]
    texts = [i[1] for i in rest if i[0] == "text"]
    rendered = iter(markdown_to_html(texts))
    seq = [("html", next(rendered)) if i[0] == "text" else i for i in rest]
    lead = []
    while seq and seq[0][0] == "html":
        lead.append(seq.pop(0)[1])
    root = build_tree(seq)
    article, toc = render_tree(root, titles_to_html(root), {"top"})
    lead_html = f'<div class="lead">{"".join(lead)}</div>'
    note = "Summary of the final submission"
    (FINAL / "summary.html").write_text(page("summary.html", title, lead_html, article, toc, note, "submission/final"))


def build_notebook():
    nb = json.loads((FINAL / "analysis_training_runs_final.ipynb").read_text())
    md_queue, seq = [], []
    for cell in nb["cells"]:
        src = join_text(cell["source"])
        if cell["cell_type"] == "markdown":
            for item in split_markdown(src):
                if item[0] == "heading":
                    seq.append(item)
                else:
                    md_queue.append(item[1])
                    seq.append(("md", len(md_queue) - 1))
        elif cell["cell_type"] == "code":
            count = cell.get("execution_count")
            label = f"Code [{count}]" if count else "Code"
            outs = render_outputs(cell.get("outputs", []), md_queue)
            seq.append(("cell", src, label, outs))
    rendered = markdown_to_html(md_queue)

    def resolve(part):
        return f'<div class="out md">{rendered[part[1]]}</div>' if isinstance(part, tuple) else part

    items = []
    for item in seq:
        if item[0] == "heading":
            items.append(item)
        elif item[0] == "md":
            items.append(("html", rendered[item[1]]))
        else:
            _, src, label, outs = item
            code = (f'<details class="code"><summary>{label}</summary>'
                    f'<pre>{html.escape(src)}</pre></details>') if src.strip() else ""
            items.append(("html", f'<div class="cell">{code}{"".join(resolve(p) for p in outs)}</div>'))
    title = items[0][2] if items and items[0][0] == "heading" else "Process notebook"
    title_text = re.sub(r"<[^>]+>", "", markdown_to_html([title])[0]).strip()
    root = build_tree(items[1:])
    article, toc = render_tree(root, titles_to_html(root), {"top"})
    # the notebook's links were written relative to the repository root, where it used to live
    note = ("Read-only rendering of <code>analysis_training_runs_final.ipynb</code> with its saved outputs. "
            "Code cells are collapsed; click to show them.")
    (FINAL / "notebook.html").write_text(page("notebook.html", title_text, "", article, toc, note, ""))


# ---------------------------------------------------------------- full report

def inline_inputs(path):
    text = path.read_text()
    text = re.sub(r"(?m)(?<!\\)%.*$", "", text)
    return re.sub(r"\\input\{([^}]+)\}",
                  lambda m: inline_inputs(path.parent / (m.group(1) if m.group(1).endswith(".tex")
                                                         else m.group(1) + ".tex")), text)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def aux_data():
    aux = (FINAL / "paper.aux").read_text()
    labels = {m.group(1): m.group(2) for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux)}
    cites = dict(re.findall(r"\\bibcite\{([^}]+)\}\{([^}]+)\}", aux))
    toc = re.findall(r"\\contentsline \{(section|subsection|subsubsection)\}\{\\numberline \{([^}]*)\}", aux)
    figures = re.findall(r"\\contentsline \{figure\}\{\\numberline \{([^}]*)\}", aux)
    tables = re.findall(r"\\contentsline \{table\}\{\\numberline \{([^}]*)\}", aux)
    return labels, cites, toc, figures, tables


def report_latex():
    tex = inline_inputs(FINAL / "paper.tex")
    # the appendix figure macro: make each saved plot a captioned figure pandoc understands
    tex = re.sub(r"\\newcommand\{\\savedplot\}\[3\]\[[^]]*\]\{%.*?\n\}\n", "", tex, flags=re.S)
    # pandoc drops \resizebox and its contents; keep the tabular it wraps
    tex = re.sub(r"\\resizebox\{[^}]*\}\{!\}\{%?\s*(\\begin\{tabular\}.*?\\end\{tabular\})\s*\}",
                 lambda m: m.group(1), tex, flags=re.S)
    # pandoc cannot parse @{} inside a \multicolumn column spec
    tex = re.sub(r"(\\multicolumn\{\d+\}\{)@\{\}", r"\1", tex)
    tex = re.sub(r"\\savedplot(?:\[[^]]*\])?\{([^}]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}",
                 r"\\begin{figure}\\includegraphics{notebook_figures/\1}\\caption{\2}\\end{figure}", tex)
    tex = re.sub(r"\\begin\{thebibliography\}\{[^}]*\}", lambda m: r"\section*{References}\begin{enumerate}", tex)
    tex = tex.replace(r"\end{thebibliography}", r"\end{enumerate}")
    tex = re.sub(r"\\bibitem\{([^}]+)\}", r"\\item \\hypertarget{ref-\1}{}", tex)
    return tex


def embed_images(text):
    def repl(m):
        path = FINAL / m.group(1)
        data = base64.b64encode(path.read_bytes()).decode()
        return f'<img src="data:image/png;base64,{data}"'
    out = re.sub(r'<img\s+src="([^"]+\.png)"', repl, text)
    check(not re.search(r'<img\s+src="(?!data:)', out), "report has a non-PNG image the site cannot embed")
    return out


def build_report():
    labels, cites, toc, figures, tables = aux_data()
    out = subprocess.run(["pandoc", "--from", "latex", "--to", "html5", "--mathml", "--standalone",
                          # footnotes right after the paragraph that cites them, not at the very end
                          "--reference-location=block"],
                         input=report_latex(), capture_output=True, text=True, check=True,
                         cwd=FINAL).stdout
    body = out[out.index("<body>") + 6: out.rindex("</body>")]
    # one footnote block per paragraph: give each block its own id (pandoc repeats id="footnotes")
    blocks = itertools.count(1)
    body = re.sub(r'<aside id="footnotes"', lambda m: f'<aside id="footnotes-{next(blocks)}"', body)
    check('id="footnotes"' not in body, "footnote block ids not renumbered")
    # old anchors of renamed \paragraph headings (sections get theirs in render_tree)
    for new, olds in OLD_ANCHORS.items():
        heading = re.search(rf'<h([4-6]) id="{re.escape(new)}"', body)
        if heading:
            check(not any(f'id="{a}"' in body for a in olds), f"old anchor of {new} collides")
            spans = "".join(f'<span id="{a}" class="old-anchor"></span>' for a in olds)
            body = body[:heading.start()] + spans + body[heading.start():]

    # cross-references and citations, numbered as in paper.pdf
    def ref(m):
        label = m.group(1)
        return f'<a href="#{label}">{labels.get(label, "??")}</a>'
    body = re.sub(r'<a\s+href="#([^"]+)"\s+data-reference-type="ref"\s+data-reference="[^"]+">.*?</a>',
                  ref, body, flags=re.S)

    def cite(m):
        keys = m.group(1).split()
        return "[" + ", ".join(f'<a href="#ref-{k}">{cites.get(k, "?")}</a>' for k in keys) + "]"
    body = re.sub(r'<span\s+class="citation"\s+data-cites="([^"]+)">.*?</span>', cite, body, flags=re.S)
    body = re.sub(r'<span id="ref-([^"]+)"></span>', r'<span id="ref-\1" class="anchor"></span>', body)

    # figure and table numbers
    check(body.count("<figcaption>") == len(figures) and body.count("<caption>") == len(tables),
          "figure/table count differs from paper.aux")
    fig_iter, tab_iter = iter(figures), iter(tables)
    body = re.sub(r"<figcaption>", lambda m: f"<figcaption><b>Figure {next(fig_iter)}:</b> ", body)
    body = re.sub(r"<caption>", lambda m: f"<caption><b>Table {next(tab_iter)}:</b> ", body)
    check(next(fig_iter, None) is None and next(tab_iter, None) is None, "figure/table count differs from paper.aux")
    body = embed_images(body)

    # title block -> lead; headings -> numbered collapsible sections
    head_end = body.index("</header>") + len("</header>")
    header, rest = body[:head_end], body[head_end:]
    title = re.sub(r"<[^>]+>", " ", re.search(r'<h1 class="title">(.*?)</h1>', header, re.S).group(1))
    title = re.sub(r"\s+", " ", title).strip()
    lead = re.sub(r'<h1 class="title">.*?</h1>', "", header, flags=re.S)
    lead = lead.replace('<header id="title-block-header">', '<div class="lead">').replace("</header>", "</div>")
    check("data-reference" not in body and 'class="citation"' not in body, "unresolved reference or citation")

    toc_iter = iter(toc)
    items, titles_html, pos = [], {}, 0
    for m in re.finditer(r'<h([123])((?:\s+[a-z-]+="[^"]*")*)>(.*?)</h\1>', rest, re.S):
        if rest[pos:m.start()].strip():
            items.append(("html", rest[pos:m.start()]))
        level, attrs, text = int(m.group(1)), m.group(2), " ".join(m.group(3).split())
        if 'class="unnumbered"' not in attrs:
            kind, number = next(toc_iter)
            expected = {"section": 1, "subsection": 2, "subsubsection": 3}[kind]
            check(expected == level, f"heading level {level} does not match {kind} {number}: {text}")
            text = f'<span class="secno">{number}</span> {text}'
        anchor = re.search(r'id="([^"]+)"', attrs)
        items.append(("heading", level, text, anchor.group(1) if anchor else None))
        pos = m.end()
    items.append(("html", rest[pos:]))
    check(next(toc_iter, None) is None, "section count differs from paper.aux")
    root = build_tree(items)
    stack = [root]
    while stack:
        n = stack.pop()
        for c in n["children"]:
            titles_html[id(c)] = c["title"]
        stack.extend(n["children"])
    article, toc_html = render_tree(root, titles_html, {"top"})
    note = ("Full text of the final report (<a href=\"paper.pdf\">paper.pdf</a>) with the same wording, "
            "figures, tables and references; only the layout differs.")
    (FINAL / "index.html").write_text(page("index.html", title, lead, article, toc_html, note,
                                           "submission/final"))


if __name__ == "__main__":
    build_report()
    build_summary()
    build_notebook()
    for name in ("index.html", "summary.html", "notebook.html"):
        print(name, (FINAL / name).stat().st_size, "bytes")
