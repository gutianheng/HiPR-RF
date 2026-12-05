import gc, json, time
import h5py,numpy as np,torch,yaml
from ours import Ours
from jepa import token_mask
from preprocessing import raw_spectrum
cfg=yaml.safe_load(open('Open-RFNet/configs/paper.yaml'))['model']
with h5py.File('T0000_D00_S0000.mat') as src:
    # Preflight uses just one recording; labels and fitted moments are placeholders.
    probe=np.stack([src['RF0_'+q][0,:32*300000].reshape(32,300000) for q in 'IQ'],1)
wave=torch.from_numpy(probe).float().cuda()
image=raw_spectrum(wave)
def measure(batch):
    torch.cuda.reset_peak_memory_stats()
    net=Ours(cfg).cuda().train()
    net.calibrated.fill_(True)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-5)
    labels=torch.arange(32,device='cuda')%20
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t=time.perf_counter()
        for start in range(0,32,batch):
            sl=slice(start,start+batch)
            m=token_mask(batch,wave.device,True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=net(image[sl],wave[sl],m)
                loss=net.joint_loss(out,labels[sl],0.1,0.2)
            (loss*batch/32).backward()
            del out
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        net.jepa.update_teacher(.996)
        torch.cuda.synchronize()
        print(json.dumps(dict(batch=batch,step=step,loss=float(loss),norm=float(norm),peakMiB=torch.cuda.max_memory_allocated()/2**20,reservedMiB=torch.cuda.max_memory_reserved()/2**20,seconds=time.perf_counter()-t)),flush=True)
for batch in (32,16,8,4):
    try:
        measure(batch)
        break
    except torch.OutOfMemoryError:
        print('oom',batch,flush=True)
    gc.collect()
    torch.cuda.empty_cache()
