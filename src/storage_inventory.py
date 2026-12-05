"""Summarize the verified RAR directory using the DroneRFa protocol selection."""
import json
import re
from collections import Counter
from pathlib import Path


def inventory(index):
    rows = [json.loads(line) for line in Path(index).read_text(encoding="utf-8").splitlines()]
    if not rows or rows[-1]["type"] != 5:
        raise ValueError("The archive directory scan is incomplete")
    if any(a["next"] != b["header"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Gap in the archive directory")
    members = [r for r in rows if r.get("name", "").lower().endswith(".mat")]
    selected = []
    labels = Counter()
    excluded = Counter()
    seen = set()
    for row in members:
        name = Path(row["name"]).name
        match = re.fullmatch(r"T([01]+)(?:_D([01]+))?_S([01]+)\.mat", name)
        if not match or name in seen:
            raise ValueError(f"Unexpected or duplicate recording name: {name}")
        seen.add(name)
        label, distance, _ = match.groups()
        outdoor_or_background = int(label, 2) <= 9
        if outdoor_or_background and distance in {"01", "10"}:
            excluded[distance] += 1
            continue
        if distance != ("00" if outdoor_or_background else None):
            raise ValueError(f"Unexpected distance code for this class: {name}")
        selected.append(row)
        labels["T" + label] += 1
    if len(labels) != 25:
        raise ValueError(f"Expected 25 classes but found {len(labels)}")
    return dict(archive_bytes=rows[-1]["next"], total_mat=len(members),
                total_mat_bytes=sum(r["size"] for r in members),
                selected_mat=len(selected), selected_by_label=dict(labels),
                excluded_by_distance=dict(excluded),
                selected_packed_bytes=sum(r["packed"] for r in selected),
                selected_mat_bytes=sum(r["size"] for r in selected),
                largest_packed_bytes=max(r["packed"] for r in selected),
                largest_mat_bytes=max(r["size"] for r in selected),
                selected_solid=sum(r["solid"] for r in selected))


if __name__ == "__main__":
    print(json.dumps(inventory("archive-index.jsonl"), indent=2))
