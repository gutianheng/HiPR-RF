"""Preserve Native preprocessing within each frozen recording partition."""
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from open_rfnet import data
from open_rfnet.constants import ALL_LABELS, KNOWN_INDEX, paper_channels_for_file, paper_uses_file

from checkpoint import file_hash
from native_quota import quota_plan, coverage


def select_partition(label, part, files, paths, quota, cfg):
    if not files or not quota:
        return [], {}
    sources = []
    for name in sorted(files):
        if not paper_uses_file(name,label):
            raise ValueError(f"Frozen recording {name} is outside the Native source policy")
        for channel in paper_channels_for_file(name,label):
            source = data._safe_source(Path(paths[name]),label,channel)
            if source is None:
                raise IOError(f"Cannot read verified recording {name}/{channel}")
            sources.append(source)
    sub = cfg["sub_slice_length"]
    length = cfg["sample_length"]
    if length % sub:
        raise ValueError("Native sample length must be a multiple of its sub-slice")
    segments = length//sub
    cutoff = 10**(cfg["noise_threshold_dbfs"]/20.)
    thresholds = dict.fromkeys(sources,0.)
    if cfg.get("denoise",True) and label != "T0000":
        occupancy = {}
        for src in sources:
            probes = data._probe_rms(src,sub,cfg.get("occupancy_probes",64))
            thresholds[src] = data._adaptive_threshold(probes,cutoff,cfg.get("noise_floor_percentile",10.),
                                                       cfg.get("noise_floor_factor"))
            occupancy[src] = float(np.mean(probes>=thresholds[src])) if len(probes) else 0.
        sources.sort(key=occupancy.__getitem__)
    per_source = math.ceil(quota/len(sources))
    deficit = 0
    records = []
    for src in sources:
        target = min(per_source+deficit,quota-len(records))
        if not target:
            break
        candidate_count = math.ceil(target*segments*cfg.get("candidate_multiplier",2.))
        offsets = data._even_offsets(src.length,sub,candidate_count)
        pending, powers = [], []
        made = 0
        with h5py.File(src.path,"r") as h:
            for start in offsets:
                rms = data._complex_rms(data._read_complex(h,src.channel,int(start),sub))
                if cfg.get("denoise",True) and label!="T0000" and rms<thresholds[src]:
                    continue
                pending.append(int(start))
                powers.append(rms)
                if len(pending)==segments:
                    records.append(dict(source=src.path.name,channel=src.channel,offsets=pending,rms=powers,
                                        split=part,label=label,target=KNOWN_INDEX.get(label,20),
                                        all_class_index=ALL_LABELS.index(label)))
                    pending,powers = [],[]
                    made += 1
                    if made==target:
                        break
        deficit = target-made
    return records,{f"{s.path.name}:{s.channel}":v for s,v in thresholds.items()}


def prepare(root, seed, cfg):
    manifest = root/"manifests"/f"seed-{seed}.json"
    digest = file_hash(manifest)
    if digest != json.loads((manifest.parent/"sha256.json").read_bytes())[str(seed)]:
        raise ValueError("Native requires the locked recording manifest")
    roles = json.loads(manifest.read_bytes())["roles"]
    entries = [json.loads(line) for line in (root/"record-sha256.jsonl").read_text().splitlines()]
    paths = {r["name"]:r["path"] for r in entries}
    if set(paths)!=set(roles):
        raise ValueError("Native preparation requires the complete frozen recording inventory")
    out = root/"runs"/f"seed-{seed}"/"openrfnet-native"
    out.mkdir(parents=True,exist_ok=True)
    dest = out/"native-manifest.json"
    plan = quota_plan(roles,cfg["max_samples_per_class"])
    records, statistics, thresholds = [], {}, {}
    for label, group in plan.items():
        statistics[label] = {}
        for split, item in group.items():
            selected, limits = select_partition(label,split,item["files"],paths,item["quota"],cfg)
            statistics[label][split] = coverage(item["files"],item["quota"],selected)
            thresholds.update(limits)
            records.extend(selected)
    payload = dict(seed=seed,manifest_hash=digest,config=cfg,coverage=statistics,records=records,
                   source_thresholds=thresholds,paths=paths)
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(payload))
    tmp.replace(dest)
    return dest


class NativeSpectra(Dataset):
    """Recreate upstream float16 cache values directly from three recorded MAT offsets."""
    def __init__(self, manifest_path, split):
        manifest = json.loads(Path(manifest_path).read_bytes())
        self.records = [r for r in manifest["records"] if r["split"]==split]
        self.paths = manifest["paths"]
        self.sub = manifest["config"]["sub_slice_length"]
        self.transform = data.STFTTransform(manifest["config"]["stft"],torch.device("cpu"))

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        r = self.records[index]
        with h5py.File(self.paths[r["source"]],"r") as h:
            signal = np.concatenate([data._read_complex(h,r["channel"],start,self.sub) for start in r["offsets"]])
        image = torch.from_numpy(self.transform(signal).astype(np.float32))[None]
        return image,r["target"],r["all_class_index"]
