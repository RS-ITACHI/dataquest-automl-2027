"""
TabularBench AutoML — Leak-Free Multi-Model Cross-Validation & Explainability Engine
Team: Itachi_rs (Rhinkar Shah) | DataQuest 2027 (Megalith, IIT Kharagpur — Unstop)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def make_benchmark_dataset(n_samples: int = 1000, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = make_classification(
        n_samples=n_samples,
        n_features=16,
        n_informative=8,
        n_redundant=4,
        weights=[0.65, 0.35],
        random_state=seed,
    )
    cols = [f"feat_{i:02d}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    # Inject realistic missing values so imputation pipeline is verified
    rng = np.random.default_rng(seed)
    mask = rng.random(df.shape) < 0.04
    df = df.mask(mask)
    return df, y


def run_benchmark(X: pd.DataFrame, y: np.ndarray, n_splits: int = 5, seed: int = 42) -> Dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = {
        "logreg": lambda s: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", LogisticRegression(max_iter=500))]),
        "rf": lambda s: Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestClassifier(n_estimators=180, random_state=s, n_jobs=-1))]),
        "hgb": lambda s: HistGradientBoostingClassifier(max_iter=180, learning_rate=0.05, random_state=s),
        "lgbm": lambda s: lgb.LGBMClassifier(n_estimators=220, learning_rate=0.05, num_leaves=15, random_state=s, verbose=-1),
    }

    oof_preds: Dict[str, np.ndarray] = {}
    scores: Dict[str, Dict[str, float]] = {}

    for name, builder in models.items():
        oof = np.zeros(len(y))
        for fold, (tr, va) in enumerate(skf.split(X, y)):
            clf = builder(seed + fold)
            clf.fit(X.iloc[tr], y[tr])
            oof[va] = clf.predict_proba(X.iloc[va])[:, 1]
        oof_preds[name] = oof
        scores[name] = {
            "roc_auc": round(float(roc_auc_score(y, oof)), 5),
            "f1_at_05": round(float(f1_score(y, (oof >= 0.5).astype(int))), 5),
        }

    # AUC-weighted ensemble blend
    weights = {k: max(v["roc_auc"] - 0.5, 0.01) for k, v in scores.items()}
    wsum = sum(weights.values())
    blend = sum((weights[k] / wsum) * oof_preds[k] for k in weights)
    scores["ensemble_blend"] = {
        "roc_auc": round(float(roc_auc_score(y, blend)), 5),
        "f1_at_05": round(float(f1_score(y, (blend >= 0.5).astype(int))), 5),
    }

    # Permutation importance on final full-data HGB fit
    imp_model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, random_state=seed)
    imp_model.fit(X, y)
    pi = permutation_importance(imp_model, X, y, n_repeats=3, random_state=seed, scoring="roc_auc")
    top_idx = np.argsort(pi.importances_mean)[::-1][:6]
    top_features = [{"feature": X.columns[i], "importance": round(float(pi.importances_mean[i]), 5)} for i in top_idx]

    return {
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "cv_folds": n_splits,
        "models": scores,
        "best_model": max(scores.items(), key=lambda kv: kv[1]["roc_auc"])[0],
        "top_features": top_features,
    }


if __name__ == "__main__":
    X_df, y_arr = make_benchmark_dataset()
    report = run_benchmark(X_df, y_arr)
    out = Path(__file__).parent / "benchmark_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
