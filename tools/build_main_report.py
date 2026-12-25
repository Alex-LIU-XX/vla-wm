import base64, re
from pathlib import Path
import markdown
root=Path('/root/workspace/wm_robust_vla')
md=(root/'docs'/'REPORT_MAIN.md').read_text()
md=re.sub(r'!\[[^\]]*\]\(([^)]+)\)', lambda m: f'\n\n[[IMG:{m.group(1)}]]\n\n', md)
html=markdown.markdown(md, extensions=['tables','fenced_code','sane_lists'])
def img_repl(m):
    p=root/'docs'/m.group(1); b64=base64.b64encode(p.read_bytes()).decode()
    return f'<div class="fig"><img src="data:image/png;base64,{b64}"/></div>'
html=re.sub(r'<p>\[\[IMG:([^\]]+)\]\]</p>', img_repl, html)
css='''
@page { size: A4; margin: 17mm 16mm 17mm 16mm;
  @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color:#777; }
  @top-right { content: "一条 demo → 鲁棒 FM VLA"; font-size: 7.5pt; color:#999; }
}
body { font-family: "Droid Sans Fallback","Alibaba PuHuiTi",sans-serif; font-size: 10.2pt; line-height: 1.62; color:#1a1a1a; }
h1 { font-size: 23pt; margin: 18mm 0 3mm; line-height:1.25; color:#173654; }
h1 + h2 { font-size: 14pt; margin-top: 0; border:none; color:#3d5a73; font-weight: normal; }
h2 { font-size: 15pt; border-bottom: 2px solid #2f5d8a; padding-bottom: 3px; margin-top: 17pt; color:#1f3f5f; }
h3 { font-size: 11.6pt; color:#1f3f5f; margin-top: 12pt; }
h4 { font-size: 10.6pt; color:#2f5d8a; }
p { margin: 5pt 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 7pt 0 10pt; font-size: 8.8pt; }
th, td { border: 0.6px solid #999; padding: 4px 6px; vertical-align: top; }
th { background: #eaf0f7; }
code { font-family: "DejaVu Sans Mono",monospace; font-size: 8.6pt; background:#f3f3f3; padding:0 2px; }
pre { background:#f5f5f5; padding:8px; border:0.5px solid #ccc; white-space: pre-wrap; font-size:8.5pt; line-height:1.35; }
.fig { text-align:center; margin: 9pt 0 8pt; }
.fig img { max-width: 100%; }
blockquote { border-left: 3px solid #2f5d8a; margin-left:0; padding-left:10px; color:#444; }
hr { border: none; border-top: 0.7px solid #ccc; margin: 13pt 0; }
em { color:#444; }
'''
out=f'<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><style>{css}</style></head><body>{html}</body></html>'
(root/'docs'/'REPORT_MAIN.html').write_text(out)
print('html bytes',len(out))
