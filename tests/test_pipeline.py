from pipeline import make_benchmark_dataset, run_benchmark


def test_benchmark_pipeline_runs_and_scores_well():
    X, y = make_benchmark_dataset(n_samples=400, seed=7)
    res = run_benchmark(X, y, n_splits=3, seed=7)
    assert res["models"]["ensemble_blend"]["roc_auc"] > 0.80
    assert res["models"]["lgbm"]["roc_auc"] > 0.75
    assert len(res["top_features"]) == 6
