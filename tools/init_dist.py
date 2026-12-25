import json, numpy as np, pathlib, sys, torch
torch.set_num_threads(1)
sys.path.insert(0,'/root/workspace/LIBERO-plus')
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
sys.path.insert(0,'/root/workspace/GalaxeaVLA/experiments/libero')
from libero_eval_utils import quat2axisangle
d=np.load('/root/workspace/wm_robust_vla/data/demo_stove.npz'); S=d['states7']; S0=S[0]
ids=json.load(open('/root/workspace/wm_robust_vla/configs/eval_sets/selection.json'))['libero_goal']
b=benchmark.get_benchmark_dict()['libero_goal']()
out={}
for tid in ids:
    t=b.get_task(tid); bddl=pathlib.Path(get_libero_path('bddl_files'))/t.problem_folder/t.bddl_file
    env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=64,camera_widths=64); env.seed(0)
    env.reset(); env.set_init_state(b.get_task_init_states(tid)[0])
    for _ in range(10): obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    s=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos'][:1]])
    dist=float(np.linalg.norm((s-S0)*np.array([1,1,1,.25,.25,.25,.1])))
    out[tid]=dist
    env.close()
print(json.dumps(out,indent=2))
json.dump(out,open('/root/workspace/wm_robust_vla/results/init_dist.json','w'))
# compare to baseline
base={r['task_id']:r['success'] for r in [json.loads(l) for l in open('/root/workspace/wm_robust_vla/results/eval_plus_goal37/base_ar20k/libero_goal/episodes.jsonl')]}
for k in sorted(out,key=lambda x:out[x],reverse=True):
    print(k,round(out[k],3),base[k])
