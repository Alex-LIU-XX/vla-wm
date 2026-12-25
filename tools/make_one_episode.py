import json, os, shutil, sys
from pathlib import Path
import pyarrow.parquet as pq, pyarrow as pa
src=Path(sys.argv[1]); ep=int(sys.argv[2]); dst=Path(sys.argv[3])
if dst.exists(): shutil.rmtree(dst)
(dst/'meta/episodes/chunk-000').mkdir(parents=True); (dst/'data/chunk-000').mkdir(parents=True)
meta=pq.read_table(src/'meta/episodes/chunk-000/file-000.parquet').to_pandas()
L=int(meta.iloc[ep]['length'])
info=json.load(open(src/'meta/info.json')); info['total_episodes']=1; info['total_frames']=L; info['splits']={'train':'0:1'}
json.dump(info,open(dst/'meta/info.json','w'),indent=2)
shutil.copy(src/'meta/tasks.parquet',dst/'meta/tasks.parquet')
row=meta.iloc[[ep]].copy(); row['episode_index']=0; row['dataset_from_index']=0; row['dataset_to_index']=L; row['length']=L
row['data/chunk_index']=0; row['data/file_index']=0; row['meta/episodes/chunk_index']=0; row['meta/episodes/file_index']=0
pq.write_table(pa.Table.from_pandas(row),dst/'meta/episodes/chunk-000/file-000.parquet')
d=pq.read_table(src/'data/chunk-000/file-000.parquet').to_pandas()
d=d[d['episode_index']==ep].copy().reset_index(drop=True)
d['episode_index']=0; d['frame_index']=range(len(d)); d['index']=range(len(d)); d['timestamp']=d['frame_index']/20.0
pq.write_table(pa.Table.from_pandas(d),dst/'data/chunk-000/file-000.parquet')
os.symlink(os.path.abspath(src/'videos'),dst/'videos')
print('wrote',dst,L,'frames')
