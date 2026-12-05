"""Report each method once on the preselected seed 0 recording split."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

from checkpoint import file_hash
from diagnose import save_json
from native_quota import PARTS, SPLIT, coverage, quota_plan
from ours import CONTROLS, PROTOCOL, VARIANTS


METHODS = ("full", "openrfnet-native",
           "no_hierarchy", "no_jepa", "no_arpl")
BASELINES = ("full", "openrfnet-native", "s3r", "arpl", "mls")
METRICS = ("known_accept", "known_correct_accept","near_unknown_false_accept","far_unknown_false_accept",
           "closed_accuracy","macro_f1","unknown_recall","auroc","aupr_out","oscr","fpr95")
NATIVE_NAME = "Open-RFNet with Native Preprocessing under Leakage-free Protocol"


def coverage_report(root):
    manifest = root/"manifests/seed-0.json"
    roles = json.loads(manifest.read_bytes())["roles"]
    native = json.loads((root/"runs/seed-0/openrfnet-native/native-manifest.json").read_bytes())
    if native["manifest_hash"] != file_hash(manifest):
        raise ValueError("Native and Ours use different recording splits")
    indexed = {}
    for r in native["records"]:
        if r["split"] != SPLIT[roles[r["source"]]]:
            raise ValueError("Native sample has an incorrect recording role")
        indexed.setdefault((r["label"],r["split"]),[]).append(r)
    with np.load(root/"windows-seed-0.npz") as table:
        if dict(zip(table["names"], table["roles"], strict=True)) != roles:
            raise ValueError("Ours window roles differ from the frozen split")
        counts = dict(zip(table["names"],np.bincount(table["file_id"],minlength=len(table["names"])),strict=True))
    lines = ["# DroneRFa 样本覆盖率", "", NATIVE_NAME, "",
             "seed 0。录制列为实际贡献录制数 / 分配录制数。Native 样本列为实际样本数 / 分配配额。", "",
             "| 类别 | 集合 | Ours 连续窗 | Ours 录制 | Native 样本 | 配额填充率 | Native 录制 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for label, subsets in quota_plan(roles,native["config"]["max_samples_per_class"]).items():
        for part in PARTS:
            item = subsets[part]
            names = item["files"]
            data = coverage(names,item["quota"],indexed.get((label,part),[]))
            if data != native["coverage"][label][part]:
                raise ValueError(f"Native sample coverage differs for {label}/{part}")
            rate = data["quota_fill_rate"]
            fill = "—" if rate is None else f"{100*rate:.1f}%"
            lines.append(f"| {label} | {part} | {sum(counts[n] for n in names)} | "
                         f"{sum(counts[n]>0 for n in names)}/{len(names)} | "
                         f"{data['actual_samples']}/{item['quota']} | {fill} | "
                         f"{data['contributing_recordings']}/{len(names)} |")
    path = root/"runs/seed-0-coverage.md"
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return path


def report(root, controls=False, baseline_only=False, all_baselines=False):
    runs = root/"runs"
    seed = 0
    digest = file_hash(root/"manifests"/"seed-0.json")
    if controls:
        methods, name = ("full", *CONTROLS), "sre-controls"
    elif all_baselines:
        methods, name = BASELINES, "baseline-comparison"
    elif baseline_only:
        methods, name = METHODS[:2], "ours-vs-openrfnet"
    else:
        methods, name = METHODS, "benchmark"
    upstream = file_hash(runs/"seed-0/full/stage-3/shared-upstream.pt") if controls else None
    results = {}
    paired = {}
    for method in methods:
        path = runs/"seed-0"/method/"metrics.json"
        data = json.loads(path.read_bytes())
        if (data["variant"], data["seed"], data["manifest_hash"]) != (method, seed, digest):
            raise ValueError(f"Result provenance differs from seed 0 for {path}")
        if method in VARIANTS and data.get("protocol") != PROTOCOL:
            raise ValueError(f"Result protocol differs for {path}")
        if method in CONTROLS and data.get("upstream_sha256") != upstream:
            raise ValueError(f"Control did not use the same frozen JEPA for {path}")
        if any(not math.isfinite(data[k]) for k in METRICS):
            raise ValueError(f"Nonfinite benchmark metric in {path}")
        results[method] = {k:data[k] for k in METRICS}
        if method != "full":
            paired[method] = {k:results["full"][k] - data[k] for k in METRICS}
    save_json(runs/f"{name}.json",dict(seed=seed, manifest_hash=digest, upstream=upstream, metrics=results,
                                     full_minus_comparator=paired))
    header = ["方法", "已知正确且接受率", "近未知误接收率", "远未知误接收率","AUROC","OSCR"]
    columns = ("known_correct_accept","near_unknown_false_accept","far_unknown_false_accept","auroc","oscr")
    lines = ["# DroneRFa 录制级开集识别结果", "",
             "下表给出同一份录制划分（seed 0）的实测结果，单位为百分数。阈值用各自 Known Validation 校准。",
             ("Full、Scalar 和 Teacher-only 共用 Stage 3 的检查点。"
              if controls else "Native 使用经筛选与拼接的子段，其余连续窗方法共用各自划分的父窗口。"), "",
             "| " + " | ".join(header) + " |","|" + "---|"*len(header)]
    for method, row in results.items():
        cells = [f"{100*row[k]:.2f}" for k in columns]
        lines.append("| " + " | ".join([method,*cells]) + " |")
    if not controls:
        path = coverage_report(root)
        lines.extend(["", f"主基线标记为 {NATIVE_NAME}。该实现来自固定版本的第三方复现。"
                      "两种完整方法共享录制划分，样本构造与预处理的差异也会影响比较结果。"
                      f"[逐类别样本和录制覆盖率]({path.name})"])
    (runs/f"{name}.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path.cwd())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--baseline-only", action="store_true")
    mode.add_argument("--all-baselines", action="store_true")
    args = parser.parse_args()
    report(args.root, args.controls, args.baseline_only, args.all_baselines)
