import json,sys
from pathlib import Path
from collections import Counter

def load(name):
    p=Path('/root/workspace/wm_robust_vla/results/eval_plus_goal37')/name/'libero_goal'/'episodes.jsonl'
    rows=[json.loads(l) for l in open(p)]
    s=sum(bool(r['success']) for r in rows)
    cats=Counter(r.get('category') for r in rows)
    succ={c:sum(bool(r['success']) for r in rows if r.get('category')==c) for c in cats}
    return dict(n=len(rows), successes=s, rate=round(s/len(rows),3), fails=[r['task_id'] for r in rows if not r['success']], categories={c:[succ[c],cats[c]] for c in cats})
if __name__=='__main__':
    out={}
    for name in sys.argv[1:]:
        out[name]=load(name)
    print(json.dumps(out,indent=2))
