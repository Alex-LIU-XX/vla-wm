import argparse, torch, shutil, os, json
from pathlib import Path
ap=argparse.ArgumentParser(); ap.add_argument('--base'); ap.add_argument('--ft'); ap.add_argument('--alpha',type=float,default=0.5); ap.add_argument('--out'); ap.add_argument('--run_src')
args=ap.parse_args()
b=torch.load(args.base,map_location='cpu',weights_only=False); f=torch.load(args.ft,map_location='cpu',weights_only=False)
bd=b['model_state_dict']; fd=f['model_state_dict']
print('keys',len(bd),len(fd))
merged={}
for k in bd:
    if k not in fd: merged[k]=bd[k]; continue
    x,y=bd[k],fd[k]
    if torch.is_tensor(x) and x.is_floating_point():
        merged[k]=(x*(1-args.alpha)+y*args.alpha)
    else: merged[k]=x
out=Path(args.out); (out/'checkpoints').mkdir(parents=True,exist_ok=True)
torch.save({'step':f.get('step'),'epoch':f.get('epoch'),'batch_idx':f.get('batch_idx'),'model_state_dict':merged,'optimizer_state_dict':None,'scheduler_state_dict':None,'ema_model_state_dict':None},out/'checkpoints'/'step_500.pt')
print('saved',out)
# copy config files if run_src
if args.run_src:
    src=Path(args.run_src)
    for fn in ['.hydra','effective_config.json','effective_config.yaml','dataset_stats.json']:
        s=src/fn; d=out/fn
        if s.is_dir(): shutil.copytree(s,d,dirs_exist_ok=True)
        elif s.exists(): shutil.copy2(s,d)
    # tokenizer symlink
    try: os.symlink(src/'action_tokenizer.pt',out/'action_tokenizer.pt')
    except FileExistsError: pass
