from pathlib import Path
import tempfile
import torch
from torch.utils.data import TensorDataset
from window_dataset import loader
from checkpoint import save,restore
from jepa import JEPA,token_mask
from optimization import ema_momentum
from copy import deepcopy
torch.manual_seed(72)
torch.use_deterministic_algorithms(True)
n=JEPA().cuda().train()
opt=torch.optim.AdamW((p for p in n.parameters() if p.requires_grad),lr=.0001)
g=torch.Generator().manual_seed(39)
ds=TensorDataset(torch.arange(8))
def step(net,opt,i):
 ids=next(iter(loader(ds,2,True,0,g)))[0]
 x=torch.randn(2,2,300000,device='cuda')
 mask=token_mask(2,x.device,True)
 y=ids.cuda()[:,None]
 opt.zero_grad(set_to_none=True)
 err=net(x,mask,y).mean()
 err.backward()
 opt.step()
 net.update_teacher(ema_momentum(i,20))
 return ids,err.detach().item()
step(n,opt,0)
with tempfile.TemporaryDirectory(dir='.') as td:
 p=Path(td)/'resume.pt'
 save(p,n,opt,g,manifest_hash='synthetic-check-only',ema_step=1)
 ids,err=step(n,opt,1)
 final=deepcopy(n.state_dict())
 n2=JEPA().cuda().train(); o2=torch.optim.AdamW((p for p in n2.parameters() if p.requires_grad),lr=.0001)
 progress=restore(p,n2,o2,g,'synthetic-check-only')
 ids2,err2=step(n2,o2,progress['ema_step'])
 assert torch.equal(ids,ids2) and err==err2
 diffs=[k for k,v in n2.state_dict().items() if not torch.equal(v,final[k])]
 assert not diffs,diffs
 print('PASS exact batch order, loss, student, predictor, EMA teacher and BN buffers',flush=True)
