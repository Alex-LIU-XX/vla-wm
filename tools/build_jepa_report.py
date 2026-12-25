import base64, re
from pathlib import Path
import markdown
root=Path('/root/workspace/wm_robust_vla')
md=(root/'docs'/'JEPA_RSSM_VLA_REPORT.md').read_text()
md=re.sub(r'!\[[^\]]*\]\(([^)]+)\)', lambda m: f'\n\n[[IMG:{m.group(1)}]]\n\n', md)
html=markdown.markdown(md, extensions=['tables','fenced_code','sane_lists'])
def img_repl(m):
    p=root/'docs'/m.group(1); b64=base64.b64encode(p.read_bytes()).decode()
    return f'<div class="fig"><img src="data:image/png;base64,{b64}"/></div>'
html=re.sub(r'<p>\[\[IMG:([^\]]+)\]\]</p>', img_repl, html)
css='''
@page { size: A4; margin: 17mm 15mm 16mm 15mm;
  @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color:#777; }
  @top-right { content: "JEPA-RSSM-VLA 预实验"; font-size: 7.5pt; color:#999; }
}
body { font-family: "Droid Sans Fallback","Alibaba PuHuiTi",sans-serif; font-size: 9.9pt; line-height: 1.58; color:#1a1a1a; }
h1 { font-size: 22pt; margin: 12mm 0 2mm; line-height:1.22; color:#173654; }
h1 + h2 { font-size: 12.5pt; margin-top: 0; border:none; color:#3d5a73; font-weight: normal; }
h2 { font-size: 14pt; border-bottom: 2px solid #2f5d8a; padding-bottom: 3px; margin-top: 15pt; color:#1f3f5f; }
h3 { font-size: 11.2pt; color:#1f3f5f; margin-top: 10pt; }
p { margin: 4pt 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 9pt; font-size: 8.4pt; page-break-inside: avoid; }
tr { page-break-inside: avoid; }
h2, h3 { page-break-after: avoid; }
.fig { page-break-inside: avoid; }
th, td { border: 0.6px solid #999; padding: 3.5px 5px; vertical-align: top; }
th { background: #eaf0f7; }
code { font-family: "DejaVu Sans Mono",monospace; font-size: 8.4pt; background:#f3f3f3; padding:0 2px; }
pre { background:#f5f5f5; padding:7px; border:0.5px solid #ccc; white-space: pre-wrap; font-size:8.2pt; line-height:1.3; }
.fig { text-align:center; margin: 7pt 0 6pt; }
.fig img { max-width: 100%; }
blockquote { border-left: 3px solid #2f5d8a; margin-left:0; padding-left:9px; color:#444; }
hr { border: none; border-top: 0.7px solid #ccc; margin: 12pt 0; }
'''
out=f'<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><style>{css}</style></head><body>{html}</body></html>'
(root/'docs'/'JEPA_RSSM_VLA_REPORT.html').write_text(out)
print('html bytes',len(out))
