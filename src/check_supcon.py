"""Measure a true 128-sample/two-view SupCon update on the active GPU."""
import json
from pathlib import Path
import torch
import yaml
from open_rfnet.model import build_model
from open_rfnet.losses import SupervisedContrastiveLoss


def main():
    cfg = yaml.safe_load(Path("Open-RFNet/configs/paper.yaml").read_text())
    net = build_model(cfg["model"]).cuda().train()
    loss_fn = SupervisedContrastiveLoss(cfg["training"]["temperature"])
    opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0001)
    torch.manual_seed(0)
    labels = torch.arange(128, device="cuda") % 20
    try:
        for step in range(2):
            views = []
            for _ in range(2):
                image = torch.randn(128, 1, 775, 775, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    views.append(net.project(net.encode(image)))
            loss = loss_fn(torch.stack(views, dim=1).float(), labels)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            print(json.dumps(dict(step=step, loss=loss.item())), flush=True)
        status = "passed"
    except torch.OutOfMemoryError:
        status = "physical_128_oom"
    print(json.dumps(dict(status=status, peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                          device=torch.cuda.get_device_name(), synthetic=True)), flush=True)


if __name__ == "__main__":
    main()
