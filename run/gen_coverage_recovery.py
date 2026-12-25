import argparse,json,sys,time
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0,'/root/workspace/LIBERO-plus')
sys.path.insert(0,'/root/workspace/GalaxeaVLA/experiments/libero')
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero_eval_utils import quat2axisangle
from wm_recover_test import load_wm,plan

def get_state(obs): return np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos'][:1]]).astype(np.float32)
def get_state8(obs): return np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
ap=argparse.ArgumentParser(); ap.add_argument('--attempts',type=int,default=3); ap.add_argument('--noise',type=float,default=0.06); ap.add_argument('--out',default='/root/workspace/wm_robust_vla/data/random_recovery'); ap.add_argument('--render',type=int,default=512); ap.add_argument('--seed',type=int,default=0)
args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); rng=np.random.RandomState(args.seed)
ids=json.load(open('/root/workspace/wm_robust_vla/configs/eval_sets/selection_train20.json'))['libero_goal']
m,norm=load_wm('/mnt/data/wm_robust_vla_weights/wm_state.pt'); d=np.load('/root/workspace/wm_robust_vla/data/demo_stove.npz'); S=d['states7']; A=d['actions']
b=benchmark.get_benchmark_dict()['libero_goal'](); summary={}
summary={}
for tid in ids:
    ok=False
    for attempt in range(args.attempts):
        f=out/f'ep_cov_{tid}_{attempt}.npz'
        if f.exists():
            ok=True; break
        init=np.array(b.get_task_init_states(tid)[0],dtype=np.float64).copy(); init[:7]+=rng.normal(0,args.noise,size=7)
        t0=time.time(); t=b.get_task(tid); bddl=Path(get_libero_path('bddl_files'))/t.problem_folder/t.bddl_file
        env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=args.render,camera_widths=args.render); env.seed(0)
        env.reset(); env.set_init_state(init)
        for _ in range(10): obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        s=get_state(obs); succ=bool(env.check_success()); imgs=[]; states=[]; acts=[]; joints=[]; rec=0
        for k in range(20):
            dist=np.linalg.norm((s-S[0])*np.array([1,1,1,.25,.25,.25,.1]))
            if dist<0.05: break
            a_seq=plan(m,norm,s,np.repeat(S[0][None],3,0),np.zeros((3,7),dtype=np.float32),iters=20,a_prior=None); a=np.clip(a_seq[0],-1,1).astype(np.float32)
            imgs.append(np.stack([obs['agentview_image'],obs['robot0_eye_in_hand_image']],0).astype(np.uint8)); states.append(get_state8(obs)); joints.append(np.asarray(obs['robot0_joint_pos'],dtype=np.float32)); acts.append(a)
            obs,_,_,_=env.step(a.tolist()); s=get_state(obs); succ=succ or bool(env.check_success()); rec+=1
            if succ: break
        if not succ:
            for k in range(min(100,len(S)-1)):
                a_init=A[k:k+3] if k+3<=len(A) else np.repeat(A[-1][None],3,0); targets=S[k+1:k+4] if k+4<=len(S) else np.repeat(S[-1][None],3,0)
                a_seq=plan(m,norm,s,targets,a_init,iters=20,a_prior=a_init,prior_w=1.0); a=np.clip(a_seq[0],-1,1).astype(np.float32)
                imgs.append(np.stack([obs['agentview_image'],obs['robot0_eye_in_hand_image']],0).astype(np.uint8)); states.append(get_state8(obs)); joints.append(np.asarray(obs['robot0_joint_pos'],dtype=np.float32)); acts.append(a)
                obs,_,_,_=env.step(a.tolist()); s=get_state(obs); succ=succ or bool(env.check_success())
                if succ: break
        env.close()
        if succ and len(acts)>0:
            np.savez_compressed(f,images=np.asarray(imgs),states=np.asarray(states,dtype=np.float32),actions=np.asarray(acts,dtype=np.float32),joints=np.asarray(joints,dtype=np.float32),success=True,task_id=int(tid))
            ok=True
        print(tid,attempt,{'success':bool(succ),'frames':len(acts),'recovery':rec,'sec':round(time.time()-t0,1)},flush=True)
        if ok: break
    summary[str(tid)]={'success':ok,'task':int(tid)}
    json.dump(summary,open(out/'summary.json','w'),indent=2)
