"""Build the v0.5 proposal PDF: cover + TOC + body, with independent page numbering."""
import base64
import html
import re
from pathlib import Path

import markdown
from weasyprint import HTML
from pypdf import PdfWriter, PdfReader

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "创新点" / "实验方案_v0.5.md"
PDF = MD.with_suffix(".pdf")
TMP = Path("/tmp/wm_v05_build")
TMP.mkdir(parents=True, exist_ok=True)

raw = MD.read_text()
assert "<!-- cover -->" in raw and "<!-- body-start -->" in raw
cover_md = raw.split("<!-- cover -->", 1)[1].split("<!-- body-start -->", 1)[0]
body_md = raw.split("<!-- body-start -->", 1)[1]

CSS_COMMON = """
@page { size: A4; }
body { font-family: "Alibaba PuHuiTi", "Droid Sans Fallback", sans-serif; color: #1b1b1b; }
"""

def md2html(text, with_toc=False):
    exts = ["tables", "fenced_code", "sane_lists", "attr_list"]
    if with_toc:
        exts.append("toc")
    return markdown.markdown(text, extensions=exts)

# ---------- cover ----------
cover_body = md2html(cover_md)
cover_css = CSS_COMMON + """
@page { margin: 0; size: A4; @bottom-center { content: none; } }
body { margin: 0; padding: 0; font-size: 11pt; line-height: 1.75; }
.cover { padding: 38mm 22mm 20mm 22mm; }
.kicker { font-size: 9pt; letter-spacing: 0.15em; color: #55738d; margin-bottom: 10mm; }
.cover h1 { font-size: 27pt; line-height: 1.42; color: #16364f; margin: 0 0 5mm; font-weight: normal; }
.cover h2 { font-size: 14pt; line-height: 1.5; color: #49647a; margin: 0 0 17mm; font-weight: normal; border: none; }
.cover p { margin: 2.2mm 0; text-align: left; text-indent: 0; font-size: 9.8pt; color: #43515e; }
.cover strong { color: #23394a; }
.cover blockquote { margin: 12mm 0 0; padding: 7mm 8mm; border-left: 3pt solid #2f5d8a; background: #f3f7fb; color: #283d4d; font-size: 11pt; line-height: 1.65; }
.cover blockquote p { font-size: 11pt; margin: 0; color: #283d4d; }
.cover hr { border: none; border-top: 1.2pt solid #2f5d8a; margin: 0 0 12mm; }
.cover .foot { margin-top: 27mm; font-size: 8.5pt; color: #7b8a96; letter-spacing: 0.08em; }
"""
# add kicker and footer manually
cover_body = cover_body.replace("<h1>", '<div class="kicker">内部研究方案 · v0.5</div><h1>', 1)
cover_body = cover_body.replace("</h1>", "</h1><hr>", 1)
cover_body += '<div class="foot">LIBERO-Goal → LIBERO-Object · JWM-R · Latent-GRPO · 2026-12-23</div>'
cover_html = f'<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><style>{cover_css}</style></head><body><div class="cover">{cover_body}</div></body></html>'
cover_pdf = TMP / "cover.pdf"
HTML(string=cover_html).write_pdf(cover_pdf)

# ---------- body ----------
body_html = md2html(body_md, with_toc=True)

def img_repl(match):
    p = MD.parent / match.group(2)
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<div class="fig"><img src="data:image/png;base64,{b64}"/></div>'

body_html = re.sub(r'<p>\s*<img alt="([^"]*)" src="([^"]+)"\s*/?>\s*</p>', img_repl, body_html)
# caption paragraphs
body_html = re.sub(r'<p><strong>(图\s*\d+|表\s*\d+)', r'<p class="caption"><strong>\1', body_html)

body_css = CSS_COMMON + """
@page {
  size: A4;
  margin: 21mm 17mm 19mm 17mm;
  @top-left { content: "联合潜空间世界模型与 G0.5 潜空间 RL"; font-size: 7.2pt; color: #8b99a5; }
  @bottom-center { content: counter(page); font-size: 8pt; color: #7f8a93; }
}
body { font-size: 9.8pt; line-height: 1.66; }
h1 { font-size: 18pt; line-height: 1.35; color: #16364f; margin: 16pt 0 7pt; padding-bottom: 4pt; border-bottom: 1.4pt solid #2f5d8a; page-break-after: avoid; font-weight: normal; }
h2 { font-size: 12.4pt; line-height: 1.4; color: #24485f; margin: 12pt 0 4pt; page-break-after: avoid; font-weight: normal; }
h1 + h2 { margin-top: 4pt; }
p { margin: 4pt 0; text-align: left; text-indent: 2em; orphans: 2; widows: 2; }
p.caption { text-indent: 0; text-align: center; font-size: 8.6pt; color: #34424e; margin: 2pt 0 8pt; line-height: 1.45; break-after: avoid; }
figure, .fig { margin: 8pt 0 4pt; text-align: center; page-break-inside: avoid; }
.fig img { max-width: 100%; height: auto; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0 8pt; font-size: 7.7pt; line-height: 1.42; page-break-inside: auto; }
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th, td { border: 0.55pt solid #a9b2bb; padding: 3.2pt 4.2pt; vertical-align: top; text-align: left; overflow-wrap: normal; }
th { background: #e9eff5; color: #1e384c; font-weight: 600; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 7.7pt; background: #f2f4f6; padding: 0 1.5pt; overflow-wrap: anywhere; }
pre { background: #f5f6f7; border: 0.4pt solid #ccd2d8; padding: 6pt; white-space: pre-wrap; font-size: 7.6pt; line-height: 1.35; }
blockquote { margin: 7pt 0; padding: 5pt 8pt; border-left: 2.5pt solid #2f5d8a; background: #f5f8fb; color: #34424e; }
blockquote p { text-indent: 0; }
.eq { margin: 7pt 0; padding: 5pt 7pt; background: #f7f9fb; border-left: 2pt solid #8aa7bd; font-size: 9.2pt; text-align: center; text-indent: 0; }
sup, sub { font-size: 70%; line-height: 0; }
hr { border: none; border-top: 0.6pt solid #ccd3da; margin: 10pt 0; }
"""
body_html_full = f'<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><style>{body_css}</style></head><body>{body_html}</body></html>'
body_doc = HTML(string=body_html_full).render()
body_pdf = TMP / "body.pdf"
body_doc.write_pdf(body_pdf)

# ---------- toc ----------
# extract h1/h2 headings and their page numbers from anchors
headings = []
for level in (1, 2):
    for m in re.finditer(rf'<h{level}\s+id="([^"]+)"[^>]*>(.*?)</h{level}>', body_html, flags=re.S):
        ident, text = m.group(1), re.sub(r"<[^>]+>", "", m.group(2))
        headings.append((level, html.unescape(text).strip(), ident))
# preserve document order
# regex above collects h1 then h2, so redo order from HTML
headings = []
for m in re.finditer(r'<h([12])\s+id="([^"]+)"[^>]*>(.*?)</h\1>', body_html, flags=re.S):
    level, ident, text = int(m.group(1)), m.group(2), re.sub(r"<[^>]+>", "", m.group(3))
    headings.append((level, html.unescape(text).strip(), ident))
page_of = {}
for pi, page in enumerate(body_doc.pages, start=1):
    for ident in page.anchors:
        page_of[ident] = pi

def toc_html(entries):
    items = []
    for level, text, ident in entries:
        pg = page_of.get(ident, "?")
        cls = "l1" if level == 1 else "l2"
        items.append(f'<div class="toc-item {cls}"><span class="toc-title">{html.escape(text)}</span><span class="toc-page">{pg}</span></div>')
    return "".join(items)

toc_css = CSS_COMMON + """
@page { size: A4; margin: 22mm 18mm 18mm 18mm; @bottom-center { content: counter(page, lower-roman); font-size: 8pt; color: #7f8a93; } }
body { margin: 0; }
.toc-head { font-size: 20pt; color: #16364f; margin: 0 0 2mm; font-weight: normal; }
.toc-sub { font-size: 8.5pt; color: #7d8b97; margin: 0 0 8mm; }
.toc-list { column-count: 2; column-gap: 11mm; }
.toc-item { display: flex; align-items: baseline; justify-content: space-between; gap: 4mm; break-inside: avoid; margin: 0 0 1.2mm; font-size: 8.3pt; line-height: 1.32; }
.toc-item.l1 { font-size: 9.4pt; color: #16364f; margin-top: 3.4mm; font-weight: 600; }
.toc-item.l1:first-child { margin-top: 0; }
.toc-item.l2 { padding-left: 3.2mm; color: #384a59; }
.toc-title { flex: 0 1 auto; }
.dots { flex: 1 1 auto; border-bottom: 0.4pt dotted #a7b2bc; margin: 0 1mm; transform: translateY(-1.5pt); }
.toc-page { flex: none; font-variant-numeric: tabular-nums; }
"""
toc_body = f'<div class="toc-head">目录</div><div class="toc-sub">Contents · 页码对应正文独立编号</div><div class="toc-list">{toc_html(headings)}</div>'
toc_html_full = f'<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><style>{toc_css}</style></head><body>{toc_body}</body></html>'
toc_doc = HTML(string=toc_html_full).render()
toc_pages = len(toc_doc.pages)
toc_pdf = TMP / "toc.pdf"
toc_doc.write_pdf(toc_pdf)

# ---------- merge ----------
writer = PdfWriter()
for p in (cover_pdf, toc_pdf, body_pdf):
    writer.append(str(p))
writer.add_metadata({
    "/Title": "从联合潜空间世界模型到 G0.5 的潜空间强化学习",
    "/Subject": "LIBERO-Goal → LIBERO-Object 的方案审计与实验规划",
    "/Author": "wm_robust_vla",
    "/Keywords": "V-JEPA 2-AC; LIBERO; G0.5; latent world model; GRPO; dense reward",
})
# outline
offset = 1 + toc_pages
outline_parents = {}
for level, text, ident in headings:
    pg = page_of.get(ident)
    if pg is None:
        continue
    idx = offset + pg - 1
    if level == 1:
        outline_parents[level] = writer.add_outline_item(title=text, page_number=idx)
    else:
        writer.add_outline_item(title=text, page_number=idx, parent=outline_parents.get(1))
writer.set_page_label(0, 0, prefix="封面", start=1)
writer.set_page_label(1, 1, style="/r", start=1)
writer.set_page_label(2, 2 + len(body_doc.pages) - 1, style="/D", start=1)
with open(PDF, "wb") as f:
    writer.write(f)

print("body pages", len(body_doc.pages), "toc pages", toc_pages)
print("wrote", PDF, f"({PDF.stat().st_size/1024:.0f} KB)")
