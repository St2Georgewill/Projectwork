# Amazon Products Sales - Reproducible Training

Quick steps to reproduce training and evaluation artifacts.

Prerequisites

- Python 3.9+ (recommended)
- Create and activate a virtualenv and install packages:

```bash
python -m venv .venv
source .venv/bin/activate  # or .\.venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Run training

```bash
python train_model.py --config configs/default.yaml
```

What this produces

- `models/` — saved pipelines (joblib)
- `results/metrics_summary.csv` — metrics table
- `figures/` — plots (confusion, ROC, SHAP images if available)

Notes

- If `shap` is not installed or compatible, SHAP plots in the notebook may fail; install the version in `requirements.txt`.
- Use `configs/default.yaml` to adjust paths, random seed, or simple hyperparameters.
