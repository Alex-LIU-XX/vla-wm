import sys,re
from pathlib import Path
run=Path(sys.argv[1])
for fn in ['.hydra/config.yaml','effective_config.yaml']:
 p=run/fn
 if p.exists():
  s=p.read_text()
  s=re.sub(r'hf_processor_path: \S+','hf_processor_path: /mnt/shared/models/G05/qwen3_5_2b_base_processor',s)
  s=re.sub(r'ckpt_dir: \S+','ckpt_dir: /mnt/shared/models/G05/action_tokenizer.pt',s)
  p.write_text(s)
p=run/'effective_config.json'
if p.exists():
 import json
 d=json.load(open(p))
 # recursive replace
 def rec(o):
  if isinstance(o,dict):
   for k,v in list(o.items()):
    if k=='hf_processor_path' and isinstance(v,str): o[k]='/mnt/shared/models/G05/qwen3_5_2b_base_processor'
    elif k=='ckpt_dir' and isinstance(v,str) and 'action_tokenizer' in v: o[k]='/mnt/shared/models/G05/action_tokenizer.pt'
    else: rec(v)
  elif isinstance(o,list):
   for x in o: rec(x)
 rec(d); json.dump(d,open(p,'w'),indent=2)
print('patched',run)
