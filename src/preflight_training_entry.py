from stages import Inputs
from train_ours import train_epoch
from optimization import configure,BATCH
from ours import Ours
from preprocessing import window_offsets,read_iq
import h5py, torch, yaml, json, numpy as np
from pathlib import Path
records=list(map(json.loads,Path('record-sha256.jsonl').read_text().splitlines()))
roles=json.loads(Path('manifests/seed-0.json').read_text())['roles']
r=next(v for v in records if roles[v['name']]=='train')
with h5py.File(r['path']) as h:
 offsets=list(window_offsets(h['RF0_I'].shape[1]))[:128]
 assert len(offsets)==128
 raw=torch.from_numpy(np.stack([read_iq(h,0,start) for start in offsets])).pin_memory()
cfg=yaml.safe_load(Path('Open-RFNet/configs/paper.yaml').read_text())['model']
model=Ours(cfg).cuda()
inp=Inputs([0.,0.],1.,dict(mean=.1,std=.25),'cuda')
for stage,batch in BATCH.items():
 model.calibrated.fill_(True)
 opt=configure(model,stage)
 data=[(raw[:batch],torch.arange(batch)%20)]*2
 n,stats=train_epoch(model,opt,data,inp,stage,1,.1,0,260)
 print(stage,batch,n,stats,flush=True)
 del opt,data
 torch.cuda.empty_cache()
