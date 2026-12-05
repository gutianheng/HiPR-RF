"""Allocate the Native per-class budget before signal-dependent selection."""
from collections import Counter, defaultdict


PARTS = ("train", "val", "test")
SPLIT = {"train":"train", "validation":"val", "known_test":"test", "unknown_test":"test"}


def quota_plan(roles, cap=1000):
    groups = defaultdict(lambda: defaultdict(list))
    for name, role in sorted(roles.items()):
        groups[name.split("_")[0]][SPLIT[role]].append(name)
    plan = {}
    for label, sets in groups.items():
        counts = {part:len(sets[part]) for part in PARTS}
        total = sum(counts.values())
        quotas = {part:cap*count//total for part,count in counts.items()}
        order = sorted(PARTS, key=lambda part: -(cap*counts[part] % total))
        for part in order[:cap-sum(quotas.values())]:
            quotas[part] += 1
        plan[label] = {part:dict(files=sets[part],quota=quotas[part]) for part in PARTS}
    return plan


def coverage(files, quota, records):
    counts = Counter(r["source"] for r in records)
    if len(records)>quota or set(counts).difference(files):
        raise ValueError("Selection outside the partition or quota")
    return dict(allocated_quota=quota, actual_samples=len(records),underfill=quota-len(records),
                quota_fill_rate=len(records)/quota if quota else None,
                contributing_recordings=len(counts), assigned_recordings=len(files),
                recording_coverage=len(counts)/len(files) if files else None,
                samples_per_recording={n:counts[n] for n in files})
