# TabularBench AutoML — DataQuest 2027

**Team:** Itachi_rs  
**Builder:** Rhinkar Shah (`rhinkar.shah@iitgn.ac.in` · GitHub: `@RS-ITACHI`)  
**Hackathon:** DataQuest 2027 (Megalith, IIT Kharagpur — Unstop, ₹40,000 Pool)

## What It Does
- Runs a leak-free **StratifiedKFold CV benchmark** across **4 diverse model families** (Logistic Regression with median imputation & scaling, Random Forest, HistGradientBoosting, LightGBM).
- Builds an **AUC-weighted out-of-fold ensemble blend**.
- Computes **permutation feature importance** and writes a structured `benchmark_report.json`.

## Run Locally
```bash
pip install pandas numpy scikit-learn lightgbm pytest
python -m pytest -q
python pipeline.py
```
