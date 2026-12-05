import json,time
from pathlib import Path
import h5py,numpy as np,torch
from preprocessing import window_offsets,raw_spectrum
from window_dataset import Windows,loader
seed=json.loads(Path('manifests/seed-0.json').read_text())
rows=[json.loads(x) for x in Path('record-sha256.jsonl').read_text().splitlines()]
rows=[r for r in rows if seed['roles'][r['name']]=='train']
names=np.array([r['name'] for r in rows]); paths=np.array([r['path'] for r in rows])
ids=[];starts=[]
for i,p in enumerate(paths):
 with h5py.File(p) as f: ss=list(window_offsets(f['RF0_I'].shape[1]))
 ids+=len(ss)*[i]; starts+=ss
table=dict(names=names,paths=paths,file_id=np.array(ids),starts=np.array(starts),roles=np.array(['train']*len(rows)),selected=np.zeros(len(ids),dtype=int))
print('profiling',len(rows),'seed0 training files, RF0 fixed for IO only',flush=True)
for workers in (4,8,12):
 ds=Windows(table,['train']); batches=loader(ds,32,True,workers,torch.Generator().manual_seed(123),True)
 tick=time.perf_counter(); it=iter(batches)
 for j in range(12):
  raw,labels,_,_=next(it)
  z=raw_spectrum(raw.cuda(non_blocking=True))
  torch.cuda.synchronize()
  if j==2: start=time.perf_counter()
 dt=time.perf_counter()-start
 print(workers,'warm_windows/s',round(9*32/dt,2),'startup+3 batches s',round(start-tick,2),flush=True)
 del it,batches,ds
