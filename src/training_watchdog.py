"""Read-only experiment watchdog. Publish a small durable status for the local alert relay."""
from pathlib import Path
import fcntl
import hashlib
import json
import math
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "seed-0"
EPOCHS = {"1A": 30, "1B": 10, "2": 15, "3": 85, "4": 20, "5": 30}
VARIANTS = ("full", "no_hierarchy", "no_jepa", "no_arpl", "scalar_residual", "teacher_only")


def read(path):
    return json.loads(path.read_bytes())


def live(name):
    return subprocess.run(["tmux", "has-session", "-t", "=" + name], capture_output=True).returncode == 0


def inspect_stages(folder, digest, budget):
    variant = folder.name
    order = list(EPOCHS)
    if variant == "no_jepa":
        order = ["1A", "1B", "4", "5"]
    if variant in ("scalar_residual", "teacher_only"):
        order = ["4", "5"]
    previous_complete = True
    last = None
    for s in order:
        stage = folder / ("stage-" + s)
        if not stage.is_dir():
            previous_complete = False
            continue
        if not previous_complete:
            raise ValueError(f"{variant}/{s} missing predecessor completion")
        completed = stage / "complete.json"
        previous_complete = completed.is_file()
        files = sorted(stage.glob("epoch-*.json"))
        if files:
            d = read(files[-1])
            last = f"{variant}/{s}/{d['epoch']}"
            if (d["stage"], d["epoch"], d["variant"], d["manifest_hash"], d["protocol"]) != (
                    s,len(files),variant,digest,"sre-v1.2"):
                raise ValueError(f"{variant}/{s} epoch identity or sequence")
            if d["successful_updates"] != budget["successful_steps_planned_per_epoch"][s]:
                raise ValueError(f"{variant}/{s} update count")
            if any(not math.isfinite(d[k]) for k in ("train_loss","validation_loss","max_preclip_grad_norm") if k in d):
                raise ValueError(f"{variant}/{s} nonfinite loss or gradient")
        else:
            last = f"{variant}/{s}/0"
        if previous_complete:
            marker = read(completed)
            if (len(files),marker["stage"],marker["variant"],marker["manifest_hash"],marker["protocol"]) != (
                    EPOCHS[s],s,variant,digest,"sre-v1.2"):
                raise ValueError(f"{variant}/{s} incomplete handoff")
            if s == "2":
                diag = read(stage/"context.json")
                if not diag["margin"]["eligible"] or not diag["median_recording_delta"] > 0:
                    raise ValueError(f"{variant}/2 JEPA eligibility")
            if s == "3":
                m = read(stage/"residual-moments.json")
                if m["windows"] != budget["role_windows"]["train"]:
                    raise ValueError(f"{variant}/3 residual calibration coverage")
                if variant == "full" and not (stage/"shared-upstream.pt").is_file():
                    raise ValueError("missing shared stage 3 checkpoint")
    return last


def status():
    baseline_log = ROOT/"remaining-baselines.log"
    if baseline_log.exists():
        baseline_exit = ROOT/"remaining-baselines.exit"
        if baseline_exit.exists():
            methods = ("s3r", "arpl", "mls")
            complete = (baseline_exit.read_text().strip() == "0"
                        and all((RUNS/method/"metrics.json").is_file() for method in methods)
                        and (ROOT/"runs/baseline-comparison.json").is_file())
            if not complete:
                return "alert", "Remaining baseline queue exited; inspect remaining-baselines.log"
            if (ROOT/"runs/baseline-verification.json").is_file():
                return "complete", "S3R, ARPL and MLS results verified"
            if not live("dronerfa-baseline-poweroff"):
                return "alert", "Baseline verification stopped; inspect baseline-poweroff.log"
            return "running", "Verifying S3R, ARPL and MLS results"
        if not live("dronerfa-remaining-baselines"):
            return "alert", "Remaining baseline queue tmux session stopped"
        if shutil.disk_usage(ROOT).free < 5 * 2**30:
            return "alert", "Less than 5 GiB available"
        with baseline_log.open("rb") as log:
            log.seek(max(0, baseline_log.stat().st_size - (128 << 10)))
            lines = log.read().decode(errors="replace").splitlines()
        method = next((line.split()[1] for line in reversed(lines) if line.startswith("START ")),
                      next((name for name in ("s3r", "arpl", "mls")
                            if not (RUNS/name/"metrics.json").is_file()), "report"))
        for line in reversed(lines):
            if line.startswith(("START ", "END ")):
                break
            if not line.startswith("{"):
                continue
            try:
                metrics = json.loads(line)
            except json.JSONDecodeError:
                continue
            for loss in ("mean_loss", "loss"):
                if loss in metrics and not math.isfinite(metrics[loss]):
                    return "alert", f"{method} nonfinite loss"
            if "epoch" in metrics:
                return "running", f"{method} epoch {metrics['epoch']} step {metrics.get('step', 'end')}"
            break
        return "running", method
    exit_file = ROOT/"training-suite.exit"
    if exit_file.exists():
        native_only = (ROOT/"runs/native-only").exists()
        reports = ("ours-vs-openrfnet.json",) if native_only else (
            "ours-vs-openrfnet.json", "benchmark.json", "sre-controls.json")
        if exit_file.read_text().strip() == "0" and all((ROOT/"runs"/f).is_file() for f in reports):
            detail = "Ours and Open-RFNet-Native reports available" if native_only else "Final reports available"
            return "complete", detail
        return "alert", "Suite exited; inspect training-suite.log and JEPA diagnostics"
    if not live("dronerfa-experiments") or not live("dronerfa-checkpoints"):
        return "alert", "Training or checkpoint monitor tmux session stopped"
    if shutil.disk_usage(ROOT).free < 5 * 2**30:
        return "alert", "Less than 5 GiB available"
    digest = hashlib.sha256((ROOT/"manifests/seed-0.json").read_bytes()).hexdigest()
    budget = read(ROOT/"budget-seed-0.json")
    last = "Preparing"
    for variant in VARIANTS:
        folder = RUNS/variant
        if folder.is_dir():
            last = inspect_stages(folder,digest,budget) or last
            reports = sorted((folder/"monitor").glob("*.json"),key=lambda p:p.stat().st_mtime)
            if reports and any(v["nonzero"] == 0 for v in read(reports[-1])["optimizer"].values()):
                return "alert", f"{variant} inactive optimizer group"
    if (RUNS/"full/metrics.json").exists() and not (RUNS/"openrfnet-native/metrics.json").exists():
        last = "Open-RFNet-Native"
    return "running", last


def epoch_summary(detail):
    parts = detail.split("/")
    if len(parts) != 3 or parts[0] not in VARIANTS or parts[1] not in EPOCHS:
        return {}
    variant, stage, epoch = parts
    if not epoch.isdigit() or int(epoch) == 0:
        return {}
    record = read(RUNS/variant/f"stage-{stage}"/f"epoch-{int(epoch):03d}.json")
    keys = ("train_loss", "validation_loss", "successful_updates", "train_seconds",
            "mean_preclip_grad_norm", "max_preclip_grad_norm", "branch_grad_norm_last_batch")
    return {key: record[key] for key in keys if key in record}


def main():
    lock = (ROOT/"runs/watchdog.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    last_key, since = None,time.time()
    while True:
        try:
            state, detail = status()
            summary = epoch_summary(detail) if state == "running" else {}
        except Exception as error:
            state, detail, summary = "alert", str(error), {}
        now = time.time()
        if (state,detail) != last_key:
            since, last_key = now, (state,detail)
        # Native phases and residual fitting may run without a new epoch report.
        if state == "running" and now-since > (12 if detail == "Open-RFNet-Native" else 3)*3600:
            state,detail = "alert","Progress stale: " + detail
        obj = {"state":state,"detail":detail,"timestamp":int(now),"since":int(since),
               "epoch_metrics":summary}
        verified = ROOT/"runs/baseline-verification.json"
        if state == "complete" and verified.is_file():
            obj["verified_results"] = read(verified)
        path = ROOT/"runs/watchdog-status.json"
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(obj)+"\n")
        tmp.replace(path)
        if state == "complete":
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
