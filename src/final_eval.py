"""Calibrate a completed model on Known Validation before opening the test loader."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from calibration import known_threshold
from checkpoint import file_hash
from diagnose import save_json
from jepa import token_mask
from ours import PROTOCOL, VARIANTS, Ours
from stages import Inputs
from training_spectrum import load_scaling
from window_dataset import Windows, loader


def weights(records):
    _, inverse, counts = np.unique(records, return_inverse=True, return_counts=True)
    return 1.0/counts[inverse]


@torch.inference_mode()
def score(model, dataset, inputs, workers):
    rows = []
    for raw, y, ids, indices in loader(dataset, 32, False, workers):
        raw = raw.cuda(non_blocking=True)
        mask = token_mask(len(raw), raw.device, False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _, err, _, _, u = model(inputs.spectrum(raw), inputs.iq(raw), mask)
        logits = logits.float()
        best, pred = logits.max(1)
        row = dict(score=best.cpu().numpy(), pred=pred.cpu().numpy(), known_label=y.numpy(),
                   file_id=ids.numpy(), index=indices.numpy(), logits=logits.cpu().numpy())
        if err is not None:
            row["candidate_mse"] = err.cpu().numpy()
        if "residual" in model.feature_sizes:
            row["residual_embedding"] = u[:, -128:].cpu().numpy()
        if model.variant != "no_arpl":
            p = model.head.points[pred]
            contributions = (u-p).square()/u.shape[1] - u*p
            parts = torch.stack([part.sum(1) for part in contributions.split(tuple(model.feature_sizes.values()),1)],dim=1)
            torch.testing.assert_close(parts.sum(1), best, rtol=5e-5, atol=5e-4)
            row["winner_parts"] = parts.cpu().numpy()
        rows.append(row)
    return {key:np.concatenate([r[key] for r in rows]) for key in rows[0]}


def metrics(result, names, threshold):
    y, pred, files, scores = [result[k] for k in ("known_label","pred","file_id","score")]
    known = y >= 0
    w = weights(files)
    correct = pred == y
    accept = scores >= threshold
    labels = np.array([str(n).split("_")[0] for n in names])[files]
    near = np.isin(labels, ["T0001","T11000"])
    far = ~known & ~near
    def avg(v, use):
        return float(np.average(v[use], weights=w[use]))
    fpr, tpr, _ = roc_curve(known, scores, sample_weight=w)
    order = np.argsort(-scores,kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])),len(scores)-1]
    ccr = np.r_[0.,np.cumsum((w*known*correct)[order])[ends]/w[known].sum()]
    unknown_accept = np.r_[0.,np.cumsum((w*~known)[order])[ends]/w[~known].sum()]
    by_type = {}
    for k in np.unique(labels):
        ix = labels==k
        by_type[k] = dict(recordings=int(np.unique(files[ix]).size),windows=int(ix.sum()),
                          accept=avg(accept,ix), correct_accept=avg(correct&accept,ix) if known[ix].all() else None)
    by_record = {}
    for fid in np.unique(files):
        ix = files == fid
        by_record[str(names[fid])] = dict(label=str(labels[ix][0]), windows=int(ix.sum()),
                                           accept=float(accept[ix].mean()),
                                           correct_accept=float((correct[ix] & accept[ix]).mean()) if known[ix].all() else None)
    return dict(known_accept=avg(accept,known),known_correct_accept=avg(accept&correct,known),
                closed_accuracy=avg(correct,known),macro_f1=float(f1_score(y[known],pred[known],labels=range(20),
                            average="macro",sample_weight=w[known],zero_division=0)),
                near_unknown_false_accept=avg(accept,near),far_unknown_false_accept=avg(accept,far),
                unknown_recall=avg(~accept,~known),auroc=float(roc_auc_score(~known,-scores,sample_weight=w)),
                aupr_out=float(average_precision_score(~known,-scores,sample_weight=w)),
                fpr95=float(fpr[np.flatnonzero(tpr>=.95)[0]]),
                oscr=float(np.sum(np.diff(unknown_accept)*(ccr[:-1]+ccr[1:])/2)), by_type=by_type,
                by_record=by_record)


def evaluate(root, seed, variant, workers):
    out = root/"runs"/f"seed-{seed}"/variant
    final = out/"stage-state.pt"
    with np.load(root/f"windows-seed-{seed}.npz") as t:
        stats = load_scaling(root, seed)["moments"]
        inputs = Inputs(t["dc"],t["scale"],stats,"cuda")
        model = Ours(yaml.safe_load((root/"Open-RFNet/configs/paper.yaml").read_bytes())["model"],variant).cuda()
        state = torch.load(final,map_location="cpu",weights_only=False)
        manifest_hash = file_hash(root/"manifests"/f"seed-{seed}.json")
        complete = json.loads((out/"stage-5/complete.json").read_bytes())
        identity = dict(stage="5", variant=variant, protocol=PROTOCOL, manifest_hash=manifest_hash)
        if any(state.get(k) != v or complete.get(k) != v for k, v in identity.items()):
            raise ValueError("Expected the matching completed joint stage")
        model.load_state_dict(state["weights"])
        del state
        model.eval()
        v = Windows(t,["validation"])
        val = score(model,v,inputs,workers)
        tau = known_threshold(val["score"],val["file_id"])
        save_json(out/"threshold.json",dict(tau=tau,manifest_hash=manifest_hash,weights_sha256=file_hash(final)))
        np.savez_compressed(out/"validation-scores.npz",**val,starts=v.starts,channels=v.channels)
        test = Windows(t,["known_test","unknown_test"])
        results = score(model,test,inputs,workers)
        np.savez_compressed(out/"test-scores.npz",**results,starts=test.starts,channels=test.channels,
                            names=t["names"],hashes=t["hashes"],accepted=results["score"]>=tau)
        report = metrics(results,t["names"],tau)
        report.update(manifest_hash=manifest_hash,tau=tau,seed=seed,variant=variant,protocol=PROTOCOL,
                      upstream_sha256=complete["upstream_sha256"], feature_groups=list(model.feature_sizes))
        save_json(out/"metrics.json",report)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--variant",default="full",choices=VARIANTS)
    parser.add_argument("--workers",type=int,default=8)
    opt=parser.parse_args()
    evaluate(Path.cwd(),opt.seed,opt.variant,opt.workers)
