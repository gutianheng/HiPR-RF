<div align="center">

# HiPR-RF

### Hierarchical Predictive Reciprocal Learning for UAV RF Open-Set Recognition

<p>
  <a href="https://peaceful-yeot-0a3d2f.netlify.app/">Project Page</a>
  ·
  <a href="https://huggingface.co/gutianheng/HiPR-RF">Model Weights</a>
  ·
  <a href="https://github.com/gutianheng/HiPR-RF">Code</a>
</p>

<p>面向无人机射频开集识别的层级预测式互反学习</p>

</div>

---

## Overview

HiPR-RF is a hierarchical predictive reciprocal learning framework for open-set recognition of UAV radio-frequency signals. It combines semantic hierarchy, class-conditional latent prediction, and reciprocal geometry so that known classes can be classified while unfamiliar and near-unknown signals can be rejected.

The public repository contains the reproducible source code, experiment configuration, data-split protocol, benchmark entry points, and evaluation definitions. Raw DroneRFa recordings, downloaded archives, caches, and generated run directories are excluded.

An interactive explanation of the method is available on the [project page](https://peaceful-yeot-0a3d2f.netlify.app/).

## Contributions

| Component | Meaning | Role in HiPR-RF |
| --- | --- | --- |
| **Hi** · Hierarchical Learning | Coarse and fine semantic supervision | Encodes product-series and UAV-model information with dedicated representations |
| **P** · Predictive Learning | Class-Conditional JEPA | Measures whether a candidate class can predict the latent structure of a raw I/Q signal |
| **R** · Reciprocal Learning | Prediction-Aware Reciprocal Geometry | Uses prediction-aware compatibility features for closed-set classification and open-set rejection |

## Method

```mermaid
flowchart LR
    X[Raw I/Q signal] --> B[Open-RFNet Native backbone]
    B --> HC[Coarse branch]
    B --> HF[Fine branch]
    X --> J[Class-Conditional JEPA]
    HC --> F[Fused representation]
    HF --> F
    J --> F
    F --> A[ARPL reciprocal geometry]
    A --> Y[Known-class prediction and unknown rejection]
```

The final public implementation follows the staged training protocol.

1. Load the Open-RFNet-Native backbone checkpoint.
2. Train the coarse and fine semantic branches.
3. Train or load the raw I/Q JEPA Student, EMA Teacher, and Predictor.
4. Calibrate structured prediction residuals and train the reciprocal geometry module.
5. Joint fine-tuning is documented in the code, while its final checkpoint is excluded from the public release.

## Repository structure

```text
configs/          Reproducible experiment configuration
src/              HiPR-RF and benchmark implementations
scripts/          Training and evaluation entry points
docs/             Experiment protocol, split manifest, and ablation record
weights/          Public checkpoint metadata and loading notes
```

## Installation

The completed run used Python 3.11, PyTorch 2.7.1 with CUDA 12.6, NumPy 2.4.6, h5py 3.16.0, scikit-learn 1.9.1, and SciPy 1.17.1.

```bash
git clone https://github.com/gutianheng/HiPR-RF.git
cd HiPR-RF
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

For Windows PowerShell, use `\.venv\Scripts\Activate.ps1` and `$env:PYTHONPATH = "$PWD\src"`.

## Data preparation

DroneRFa recordings must be obtained separately under the dataset provider's terms. The audited recording-level split and continuous-window interfaces are documented in [record_splits.py](src/record_splits.py), [prepare_windows.py](src/prepare_windows.py), and [window_dataset.py](src/window_dataset.py).

The protocol uses recording-level separation of train, validation, and test data. The same manifest is shared by the proposed method, baselines, and ablations. Test recordings are never used for normalization, threshold calibration, or hyperparameter selection.

## Checkpoints

Stage-wise checkpoints are available in the [HiPR-RF model repository on Hugging Face](https://huggingface.co/gutianheng/HiPR-RF).

The public package contains:

- Stage 1A Open-RFNet-Native backbone
- Stage 1B hierarchical coarse/fine branches
- Stage 2/3 raw I/Q JEPA
- Stage 4 Gaussian residual and ARPL geometry

The final Stage 5 joint-finetuning checkpoint is intentionally excluded from the public weight release.

Each checkpoint is accompanied by its SHA-256 digest in the Hugging Face manifest.

## Reproduction

```bash
bash scripts/run_ours.sh
bash scripts/run_benchmark.sh
bash scripts/run_remaining_baselines.sh
```

The full protocol, metric definitions, checkpoint audit, and ablation settings are available in the [documentation](docs/).

## Baselines

The benchmark entry points include S3R, ARPL, MLS, and Open-RFNet-Native. Upstream implementations and licenses are acknowledged in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Baseline-specific preprocessing and training choices are recorded in the experiment documentation.

## Citation

If you use HiPR-RF, please cite the corresponding paper when the final bibliographic record is available.

## License

The HiPR-RF source code is released under the MIT License. Third-party implementations and the DroneRFa dataset remain subject to their original licenses and usage terms.
