"""Train the official S3R network on common DroneRFa recording windows."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from open_rfnet.constants import UNKNOWN_LABELS
from open_rfnet.training import seed_everything

from calibration import known_threshold
from checkpoint import file_hash
from diagnose import save_json
from final_eval import metrics
from s3r_scoring import classify, fit_geometry, rejected_clusters
from window_dataset import Windows, loader


def tfs(wave):
    samples = torch.complex(wave[:,0],wave[:,1])
    window = torch.hamming_window(2048,periodic=False,device=wave.device)
    fft = torch.stft(samples,2048,1024,window=window,center=False,onesided=False,return_complex=True)
    # The author's raw2tfs loop uses floor((L - 2048) / 1024) frames.
    frames = (samples.size(-1)-2048)//1024
    amp = torch.fft.fftshift(fft[...,:frames],dim=1).abs()/2047
    db = 10*torch.log10(amp.clamp_min(torch.finfo(amp.dtype).tiny))
    spec = F.interpolate(db.transpose(1,2).unsqueeze(1),(512,512),mode="bilinear",align_corners=False)
    return spec,spec[:,0],spec[:,0].transpose(1,2)


@torch.inference_mode()
def features(net, dataset, workers):
    net.eval()
    store = {name:[] for name in ("semantic","expanded","label","file_id","logits")}
    for wave,label,ids,_ in loader(dataset,32,False,workers):
        logits,semantic,_,_,_,expanded = net(*tfs(wave.cuda(non_blocking=True)))
        for key, value in zip(store,(semantic,expanded,label,ids,logits),strict=True):
            store[key].append(value.cpu().numpy())
    return {key:np.concatenate(segments) for key,segments in store.items()}


def run(root,seed,workers,epochs=252):
    sys.path.insert(0,str(root/"S3R"))
    from train import NET, outlier_check, metrics_stage_1
    from contLoss import ContLoss
    seed_everything(seed)
    manifest = root/"manifests"/f"seed-{seed}.json"
    digest = file_hash(manifest)
    with np.load(root/f"windows-seed-{seed}.npz") as table:
        if dict(zip(table["names"],table["roles"],strict=True)) != json.loads(manifest.read_bytes())["roles"]:
            raise ValueError("Window assignment mismatch")
        train = Windows(table, ["train"])
        validation = Windows(table, ["validation"])
    rng = torch.Generator().manual_seed(seed)
    batches = loader(train,32,True,workers,rng,drop_last=True)
    net = NET(1,[512,512],128,20,torch.device("cuda")).cuda()
    criterion = ContLoss(20,torch.device("cuda"),128,8)
    nets = [net,criterion]
    optimizers = [torch.optim.Adam(n.parameters(),lr=1e-4,weight_decay=1e-4,eps=1e-6) for n in nets]
    schedulers = [torch.optim.lr_scheduler.StepLR(o,step_size=10,gamma=.98) for o in optimizers]
    out = root/"runs"/f"seed-{seed}"/"s3r"
    out.mkdir(parents=True,exist_ok=True)
    latest = out/"latest.pt"
    history = []
    if latest.exists():
        state = torch.load(latest,map_location="cpu",weights_only=False)
        if state["manifest_hash"]!=digest:
            raise ValueError("S3R checkpoint belongs to a different recording split")
        for modules, states in ((nets,state["nets"]), (optimizers,state["opts"]), (schedulers,state["schedulers"])):
            for module, saved in zip(modules,states,strict=True):
                module.load_state_dict(saved)
        history = state["history"]
        rng.set_state(state["sampler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        del state
    if len(history) > epochs:
        raise ValueError('Requested S3R epoch precedes the saved checkpoint')
    for epoch in range(len(history),epochs):
        started = time.monotonic()
        net.train()
        losses = torch.zeros(4,device="cuda")
        for step, (wave, label, *_) in enumerate(batches, 1):
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            label = label.cuda(non_blocking=True)
            logits,semantic,*_ = net(*tfs(wave.cuda(non_blocking=True)))
            center,cluster = criterion(semantic,label)
            ce = F.cross_entropy(logits,label)
            loss = .05*center+cluster+.1*ce
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite S3R loss")
            loss.backward()
            for opt in optimizers:
                opt.step()
            losses += torch.stack((loss,center,cluster,ce)).detach()
            if step == 1 or step % 100 == 0:
                print(json.dumps(dict(epoch=epoch+1, step=step, steps=len(batches),
                                      mean_loss=float(losses[0]/step),
                                      seconds=time.monotonic()-started,
                                      peak_mib=torch.cuda.max_memory_allocated()//2**20)), flush=True)
        for scheduler in schedulers:
            scheduler.step()
        history.append(dict(epoch=epoch+1,total_center_cluster_ce=(losses/len(batches)).tolist()))
        temp = latest.with_suffix(".partial")
        torch.save(dict(manifest_hash=digest,nets=[m.state_dict() for m in nets],
                        opts=[o.state_dict() for o in optimizers],schedulers=[s.state_dict() for s in schedulers],
                        sampler=rng.get_state(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),
                        history=history),temp)
        temp.replace(latest)
        save_json(out/"history.json",history)
        print(json.dumps(history[-1]), flush=True)
    del batches,optimizers,schedulers
    refs = features(net,train,workers)
    geometry = fit_geometry(refs["semantic"],refs["label"],outlier_check)
    np.savez(out/"geometry.npz",**geometry)
    val = features(net,validation,workers)
    pred,score = classify(val["semantic"],geometry)
    tau = known_threshold(score,val["file_id"])
    save_json(out/"threshold.json",dict(tau=tau,manifest_hash=digest,native_tau=0.,epoch=epochs))
    np.savez_compressed(out/"validation-scores.npz",file_id=val["file_id"],known_label=val["label"],
                        pred=pred,score=score,starts=validation.starts,channels=validation.channels)
    with np.load(root/f"windows-seed-{seed}.npz") as table:
        test = Windows(table,["known_test","unknown_test"])
    row = features(net,test,workers)
    pred,score = classify(row["semantic"],geometry)
    result = dict(file_id=row["file_id"],known_label=row["label"],pred=pred,score=score)
    rejected = score<0
    true_labels = row["label"].copy()
    for j in np.flatnonzero(true_labels<0):
        name = str(test.names[row["file_id"][j]]).split("_")[0]
        true_labels[j] = 20+list(UNKNOWN_LABELS).index(name)
    cluster,groups = rejected_clusters(np.column_stack((row["semantic"],row["expanded"])),true_labels,
                                      rejected,geometry["theta"],outlier_check)
    if groups is not None:
        np.savez_compressed(out/"rejected-clusters.npz",row_index=np.flatnonzero(rejected),group=groups)
    native = metrics_stage_1(row["label"],np.where(rejected,-1,pred))
    report = metrics(result,test.names,tau)
    report["native_stage_one"] = dict(zip(("TKR","TUR","KP","FKR"),map(float,native),strict=True))
    report["native_stage_two"] = cluster
    np.savez_compressed(out/"test-scores.npz",**result,starts=test.starts,channels=test.channels,
                        names=test.names,accepted=score>=tau,native_rejected=rejected)
    save_json(out/"metrics.json",dict(report,variant="s3r",seed=seed,manifest_hash=digest,tau=tau))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True,choices=range(5))
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--epochs", type=int, default=252, choices=range(1,253), metavar="1..252")
    args = parser.parse_args()
    run(Path.cwd(),args.seed,args.workers,args.epochs)
