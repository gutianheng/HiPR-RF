# DroneRFa Open-Set Recognition

This repository contains the reproducible implementation used for the DroneRFa open-set recognition experiments.

## Included methods

- Open-RFNet Native preprocessing and backbone
- Raw I/Q conditional JEPA
- Hierarchical coarse/fine supervision
- Structured residual compatibility embedding
- ARPL reciprocal-point open-set scoring
- S3R, ARPL, and MLS benchmark entry points

The repository contains source code and configuration only. Raw DroneRFa recordings, downloaded archives, caches, and generated run directories are excluded.

## Data layout

Prepare the recording-level DroneRFa files separately, then create the audited Seed 0 manifest and continuous-window table. The expected interfaces are documented in `src/record_splits.py`, `src/prepare_windows.py`, and `src/window_dataset.py`.

## Training stages

The published checkpoint package contains Stage 1A, Stage 1B, Stage 2/3 JEPA, and Stage 4 geometry checkpoints. The Stage 5 joint-finetuning checkpoint is intentionally excluded from the public weight release.

The stage order is:

1. Load the Open-RFNet-Native contrastive encoder.
2. Train the coarse and fine semantic branches.
3. Train the Raw I/Q JEPA Student and Predictor with EMA Teacher.
4. Train the candidate residual projection, joint projection, and reciprocal geometry.
5. Joint fine-tuning is described by the code but its final checkpoint is not included in the public weights.

## Environment

The completed run used Python 3.11, PyTorch 2.7.1 with CUDA 12.6, NumPy 2.4.6, h5py 3.16.0, scikit-learn 1.9.1, and SciPy 1.17.1. Install the project dependencies with `pip install -r requirements.txt` in an isolated environment and set `PYTHONPATH` to `src`.

## Reproducibility

The public configuration records the model dimensions and training interfaces. The final experiment record contains the Seed 0 manifest hash, checkpoint hashes, data split rules, validation calibration protocol, and metric definitions.

## Data and upstream code

DroneRFa is distributed by its data provider. Download and usage must follow the dataset terms. Open-RFNet, S3R, ARPL, and MLS upstream implementations retain their respective licenses and citations. This repository does not redistribute the original dataset.
