"""Freeze the original test memberships before adding a second validation recording."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from storage_inventory import inventory


UNKNOWN = {"T0001", "T10001", "T10011", "T10110", "T11000"}


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def lock(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Content differs from locked artifact {path}")
    else:
        path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def freeze(index_path, output):
    expected = inventory(index_path)
    grouped = defaultdict(list)
    for row in map(json.loads, index_path.read_text(encoding="utf-8").splitlines()):
        name = row.get("name", "").split("/")[-1]
        if name.endswith(".mat") and ("_D" not in name or "_D00_" in name):
            grouped[name.split("_")[0]].append(name)
    if dict(Counter({k: len(v) for k, v in grouped.items()})) != expected["selected_by_label"]:
        raise ValueError("Directory and selection counts differ")
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for seed in range(5):
        before, after, donor = {}, {}, {}
        for label, records in sorted(grouped.items()):
            if label in UNKNOWN:
                before.update(dict.fromkeys(records, "unknown_test"))
                after.update(dict.fromkeys(records, "unknown_test"))
                continue
            def rank(name):
                return hashlib.sha256(f"{seed}/{label}/{name}".encode()).digest()
            ranked = sorted(records, key=rank)
            n_test = round(.25*len(ranked))
            test, dev = ranked[:n_test], ranked[n_test:]
            if round(.10*len(dev)) != 1:
                raise ValueError("Original and approved validation counts need review")
            before.update(dict.fromkeys(test, "known_test"))
            before.update(dict.fromkeys(dev[1:], "train"))
            before[dev[0]] = "validation"
            after.update(dict.fromkeys(test, "known_test"))
            after.update(dict.fromkeys(dev[2:], "train"))
            after.update(dict.fromkeys(dev[:2], "validation"))
            donor[dev[0]], donor[dev[1]] = dev[1], dev[0]
        tests = sorted(k for k, v in before.items() if v.endswith("test"))
        if tests != sorted(k for k, v in after.items() if v.endswith("test")):
            raise ValueError("The amendment changed test membership")
        previous = lock(output/f"original-seed-{seed}.json", encode(before))
        manifest = dict(seed=seed, roles=after, context_donor=donor, original_sha256=previous,
                        test_sha256=hashlib.sha256(encode(tests)).hexdigest(), counts=dict(Counter(after.values())))
        hashes[str(seed)] = lock(output/f"seed-{seed}.json", encode(manifest))
    lock(output/"sha256.json", encode(hashes))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    freeze(root/"archive-index.jsonl", root/"manifests")
