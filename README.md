# Certified machine unlearning: code

Code for two papers:

- `pilu-code/`: *Certified Per-Instance Unlearning Using Individual Sensitivity Bounds* ([arXiv:2602.15602](https://arxiv.org/abs/2602.15602))
- `cosu-code/`: *Counterfactual Certification for Sequential Unlearning with Long-Run Performance Guarantees* ([arXiv:2610.17993](https://arxiv.org/abs/2610.17993))

Each folder has its own `requirements.txt`, a script that reproduces the experiments, and a notebook.

## Quick start

    cd pilu-code
    pip install -r requirements.txt
    python pilu_experiments.py --smoke                                  # synthetic data, a few minutes
    python pilu_experiments.py --mat path/to/nyu_depth_v2_labeled.mat   # all figures

    cd cosu-code
    pip install -r requirements.txt
    python cosu_experiments.py --smoke   # synthetic data, a few minutes
    python cosu_experiments.py           # full experiments

## Data

- NYU-Depth V2: download `nyu_depth_v2_labeled.mat` and pass it with `--mat` on the first run (features are cached afterwards).
- CIFAR-10, DINOv2 and FEMNIST are downloaded automatically.
