"""Build the innovation / experiment plan PDF.

The Markdown is the source of truth.  HTML is only an in-memory intermediate:
WeasyPrint receives the HTML string directly, so no .html file is left behind.
"""
import base64
import re
from pathlib import Path

import markdown
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "创新点" / "实验方案.md"
PDF = MD.with_suffix(".pdf")

md = MD.read_text()
md = re.sub(
    r"!\[[^\]]*\]\(([^)]+)\)",
    lambda m: f"\n\n[[IMG:{m.group(1)}]]\n\n",
    md,
)
body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])


def img_repl(match):
    p = MD.parent / match.group(1)
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<div class="fig"><img src="data:image/png;base64,{b64}"/></div>'


body = re.sub(r"<p>\[\[IMG:([^\]]+)\]\]</p>", img_repl, body)

css = """
@page {
  size: A4;
  margin: 17mm 15mm 16mm 15mm;
  @bottom-center { content: counter(page) " / " counter(pages); font-size: 7.5pt; color: #777; }
  @top-right { content: "LWM-VLA 实验方案 · 评审稿 v0.4"; font-size: 7pt; color: #999; }
}
body { font-family: "Droid Sans Fallback","Alibaba PuHuiTi",sans-serif; font-size: 9.7pt; line-height: 1.58; color: #1a1a1a; }
h1 { font-size: 22pt; margin: 10mm 0 2mm; line-height: 1.22; color: #173654; }
h1 + h2 { font-size: 12.5pt; margin-top: 0; border: none; color: #3d5a73; font-weight: normal; }
h2 { font-size: 14pt; border-bottom: 2px solid #2f5d8a; padding-bottom: 3px; margin-top: 15pt; color: #1f3f5f; }
h3 { font-size: 11pt; color: #1f3f5f; margin-top: 10pt; }
p { margin: 4pt 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 9pt; font-size: 7.9pt; page-break-inside: avoid; }
tr { page-break-inside: avoid; }
h2, h3 { page-break-after: avoid; }
th, td { border: 0.6px solid #999; padding: 3.2px 4.6px; vertical-align: top; }
th { background: #eaf0f7; }
code { font-family: "DejaVu Sans Mono",monospace; font-size: 8.0pt; background: #f3f3f3; padding: 0 2px; }
pre { background: #f5f5f5; padding: 6pt; border: 0.5px solid #ccc; white-space: pre-wrap; font-size: 7.8pt; line-height: 1.32; }
.fig { text-align: center; margin: 7pt 0 8pt; page-break-inside: avoid; }
.fig img { max-width: 100%; }
blockquote { border-left: 3px solid #2f5d8a; margin-left: 0; padding-left: 9px; color: #444; }
hr { border: none; border-top: 0.7px solid #ccc; margin: 12pt 0; }
"""

html = (
    '<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">'
    f"<style>{css}</style></head><body>{body}</body></html>"
)
PDF.parent.mkdir(parents=True, exist_ok=True)
HTML(string=html).write_pdf(PDF)
print("wrote", PDF, f"({PDF.stat().st_size/1024:.0f} KB)")
