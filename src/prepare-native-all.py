from pathlib import Path
import json
import yaml
from native_data import prepare
from checkpoint import file_hash
root = Path.cwd()
cfg = yaml.safe_load((root / "Open-RFNet/configs/paper.yaml").read_bytes())["data"]
for seed in range(5):
    path = root / "runs" / f"seed-{seed}" / "openrfnet-native" / "native-manifest.json"
    if not path.exists():
        prepare(root, seed, cfg)
    data = json.loads(path.read_bytes())
    assert data["config"] == cfg and data["manifest_hash"] == file_hash(root / "manifests" / f"seed-{seed}.json")
    print(seed, len(data["records"]), flush=True)
