import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)
sys.path.insert(0, '/root/workspace/LIBERO-plus')
sys.path.insert(0, '/root/workspace/GalaxeaVLA/experiments/libero')
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero_eval_utils import quat2axisangle

def get_state(obs):
    return np.concatenate([obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos'][:1]]).astype(np.float32)

class WM(nn.Module):
    def __init__(self,din,dout,h=256):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(din,h),nn.SiLU(),nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU(),nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,dout))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x): return self.net(x)

def load_wm(p):
    ck=torch.load(p,map_location='cpu',weights_only=False)
    m=WM(7+7,7); m.load_state_dict(ck['model']); m.eval()
    return m, {k:torch.tensor(ck[k],dtype=torch.float32) for k in ['s_mean','s_std','a_mean','a_std']}

def predict(m,norm,s,a):
    # s: (...,7), a: (...,7) tensors
    x=torch.cat([(s-norm['s_mean'])/norm['s_std'], (a-norm['a_mean'])/norm['a_std']],dim=-1)
    z=(s-norm['s_mean'])/norm['s_std'] + m(x)
    return z*norm['s_std']+norm['s_mean']

def plan(m,norm,s, targets, a_init, iters=60, lr=0.08, a_prior=None, prior_w=0.5):
    # targets: (H,7); a_init: (H,7)
    s_t=torch.tensor(s,dtype=torch.float32)[None,:]
    tgt=torch.tensor(np.asarray(targets),dtype=torch.float32)
    a=torch.tensor(a_init,dtype=torch.float32).clone().requires_grad_(True)
    opt=torch.optim.Adam([a],lr=lr)
    w=torch.tensor([1.,1.,1.,0.25,0.25,0.25,0.1],dtype=torch.float32)
    for _ in range(iters):
        st=s_t; loss=0.
        for h in range(a.shape[0]):
            st=predict(m,norm,st,a[h:h+1])
            loss=loss+((st-tgt[h:h+1])*w).pow(2).sum()
        loss=loss/a.shape[0] + 0.01*(a*a).sum() + 0.02*((a[1:]-a[:-1])**2).sum()
        if a_prior is not None:
            ap=torch.tensor(np.asarray(a_prior),dtype=torch.float32)
            loss=loss + prior_w*((a-ap)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return a.detach().numpy()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--task_id',type=int,default=577); ap.add_argument('--wm',default='/mnt/data/wm_robust_vla_weights/wm_state.pt'); ap.add_argument('--demo',default='/root/workspace/wm_robust_vla/data/demo_stove.npz'); ap.add_argument('--steps',type=int,default=140); ap.add_argument('--recover_thresh',type=float,default=0.05); ap.add_argument('--no_env',action='store_true')
    args=ap.parse_args()
    m,norm=load_wm(args.wm)
    d=np.load(args.demo,allow_pickle=True); S=d['states7']; A=d['actions']; print('demo',S.shape,A.shape)
    b=benchmark.get_benchmark_dict()['libero_goal']()
    t=b.get_task(args.task_id); bddl=Path(get_libero_path('bddl_files'))/t.problem_folder/t.bddl_file
    env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256); env.seed(0)
    init=b.get_task_init_states(args.task_id)[0]
    obs=env.reset(); obs=env.set_init_state(init) if hasattr(env,'set_init_state') else env.reset()
    # settle
    for _ in range(10): obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    s=get_state(obs); print('init dist to demo0',np.linalg.norm(s[:3]-S[0,:3]),'success',env.check_success())
    imgs=[]; states=[]; acts=[]; succ=env.check_success(); total=0
    # recovery to demo start
    for k in range(30):
        dist=np.linalg.norm((s-S[0])*np.array([1,1,1,.25,.25,.25,.1]))
        if dist<args.recover_thresh: break
        a_seq=plan(m,norm,s,np.repeat(S[0][None],3,0),np.zeros((3,7),dtype=np.float32),iters=20,a_prior=None)
        a=np.clip(a_seq[0],-1,1)
        obs,_,_,_=env.step(a.tolist()); s=get_state(obs); states.append(s.copy()); acts.append(a.copy()); succ=succ or env.check_success(); total+=1
    print('after recovery steps',total,'dist',np.linalg.norm((s-S[0])*np.array([1,1,1,.25,.25,.25,.1])),'success',succ)
    # track demo
    for k in range(min(args.steps,len(S)-1)):
        a_init=A[k:k+4] if k+4<=len(A) else np.repeat(A[-1][None],4,0)
        targets=S[k+1:k+5] if k+5<=len(S) else np.repeat(S[-1][None],4,0)
        a_seq=plan(m,norm,s,targets,a_init,iters=20,a_prior=a_init,prior_w=1.0)
        a=np.clip(a_seq[0],-1,1)
        obs,_,_,_=env.step(a.tolist()); s=get_state(obs); states.append(s.copy()); acts.append(a.copy())
        succ=succ or env.check_success(); total+=1
        if succ: break
    print('final success',succ,'total steps',total,'final dist to demo end',np.linalg.norm(s-S[-1]))
    if args.no_env: pass
if __name__=='__main__': main()
