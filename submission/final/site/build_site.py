"""Build the static web pages for the final submission (GitHub Pages).

Writes two self-contained pages into submission/final/:
  index.html     - SUMMARY.md as an encyclopedia-style article
  notebook.html  - analysis_training_runs_final.ipynb, read-only, with saved outputs

Both pages get a sticky table of contents and collapsible sections; code cells are
collapsed by default. No notebook cell is executed. Requires pandoc on PATH.
Usage: python submission/final/site/build_site.py
"""
import html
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
    ("index.html", "Summary"),
    ("notebook.html", "Notebook"),
    ("paper.pdf", "Report (PDF)"),
    ("analysis_training_runs_final.pdf", "Notebook (PDF)"),
    (REPO, "Repository"),
]
HEADING = re.compile(r"^(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
DEPLOYED = {"index.html", "notebook.html", "paper.pdf", "analysis_training_runs_final.pdf",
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
    assert len(parts) == len(chunks) + 1, "pandoc split mismatch"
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


def slug(title, used):
    base = re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>|\$", "", title).lower()).strip("-") or "section"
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
            node = {"level": level, "title": item[2], "body": [], "children": []}
            stack[-1]["children"].append(node)
            stack.append(node)
        else:
            stack[-1]["body"].append(item[1])
    return root


def render_tree(node, titles_html, used, depth=0):
    """Render sections as nested <details>; returns (html, toc_html)."""
    body = "".join(node["body"])
    html_parts, toc_parts = [body], []
    for child in node["children"]:
        title_html = titles_html[id(child)]
        anchor = slug(child["title"], used)
        inner, inner_toc = render_tree(child, titles_html, used, depth + 1)
        tag = f"h{min(depth + 2, 6)}"
        html_parts.append(
            f'<details class="sec lvl{depth}" open id="{anchor}"><summary><{tag}>{title_html}</{tag}></summary>'
            f'<div class="sec-body">{inner}</div></details>')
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
<footer>Built from the repository by <code>submission/final/site/build_site.py</code>. Source: <a href="{REPO}">{REPO.removeprefix("https://")}</a>.</footer>
</main></div>
<script>
function toggleAll() {{
  const all = document.querySelectorAll('details.sec');
  const open = [...all].some(d => !d.open);
  all.forEach(d => d.open = open);
}}
document.querySelectorAll('.toc a').forEach(a => a.addEventListener('click', () => {{
  let el = document.querySelector(a.getAttribute('href'));
  while (el) {{ if (el.tagName === 'DETAILS') el.open = true; el = el.parentElement; }}
}}));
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
    (FINAL / "index.html").write_text(page("index.html", title, lead_html, article, toc, note, "submission/final"))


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


if __name__ == "__main__":
    build_summary()
    build_notebook()
    for name in ("index.html", "notebook.html"):
        print(name, (FINAL / name).stat().st_size, "bytes")
