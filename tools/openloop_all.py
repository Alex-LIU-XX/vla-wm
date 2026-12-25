import json, numpy as np, pathlib, sys, torch
torch.set_num_threads(1)
sys.path.insert(0,'/root/workspace/LIBERO-plus')
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
d=np.load('/root/workspace/wm_robust_vla/data/demo_stove.npz'); A=d['actions']
ids=json.load(open('/root/workspace/wm_robust_vla/configs/eval_sets/selection.json'))['libero_goal']
b=benchmark.get_benchmark_dict()['libero_goal']()
res={}
for tid in ids:
    t=b.get_task(tid); bddl=pathlib.Path(get_libero_path('bddl_files'))/t.problem_folder/t.bddl_file
    env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=64,camera_widths=64); env.seed(0)
    env.reset(); env.set_init_state(b.get_task_init_states(tid)[0])
    for _ in range(10): env.step([0,0,0,0,0,0,-1])
    succ=env.check_success()
    for a in A:
        env.step(a.tolist()); succ=succ or env.check_success()
        if succ: break
    res[tid]=bool(succ); env.close(); print(tid,succ,flush=True)
print('success',sum(res.values()),'/',len(res))
json.dump({str(k):v for k,v in res.items()},open('/root/workspace/wm_robust_vla/results/openloop_all.json','w'))
