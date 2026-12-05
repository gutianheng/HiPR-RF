import torch,yaml
from ours import Ours
from stages import Inputs,objective
from optimization import configure
import numpy as np
import h5py
from preprocessing import read_iq
from jepa import token_mask
cfg=yaml.safe_load(open('Open-RFNet/configs/paper.yaml'))['model']
net=Ours(cfg).cuda()
with h5py.File('T0000_D00_S0000.mat') as h:
 x=torch.from_numpy(np.stack([read_iq(h,0,i) for i in (0,300000)])).cuda()
labels=torch.tensor([0,1],device='cuda')
inputs=Inputs([0,0],1,{'mean':.1,'std':.3},'cuda')
for s in ['1A','1B','2','3','4','5']:
 net.zero_grad(set_to_none=True); opt=configure(net,s)
 net.calibrated.fill_(True)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  loss=objective(net,inputs,s,1,x,labels,.1,True)
 loss.backward()
 grad={k.split('.')[0]+('.'+k.split('.')[1] if k.startswith('jepa.') else '') for k,p in net.named_parameters() if p.grad is not None}
 expected={'1A':'backbone contrast','1B':'backbone coarse fine coarse_head fine_head','2':'jepa.student jepa.predictor','3':'jepa.student jepa.predictor','4':'head','5':'backbone coarse fine coarse_head fine_head jepa.student jepa.predictor head'}[s].split()
 assert grad==set(expected),(s,grad)
 assert torch.isfinite(loss).item()
 print('PASS',s,sorted(grad),flush=True)
