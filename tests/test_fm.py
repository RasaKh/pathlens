"""pathlens/fm.py and scripts/analyse_p3.py leakage guards on synthetic data (no downloads)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pathlens import fm
from pathlens.evaluate import bootstrap_ci
from pathlens.probes import run_probe

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("analyse_p3", ROOT / "scripts" / "analyse_p3.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)


def world(n_per=400, d=12, seed=0):
    """5 hospitals x 4 slides; features carry a hospital offset plus a weaker tumour signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for h in range(5):
        for s in range(4):
            y = rng.integers(0, 2, n_per)
            X = rng.normal(size=(n_per, d)) + 3.0 * np.eye(d)[h % d] + 1.2 * y[:, None] * np.eye(d)[5]
            rows.append(pd.DataFrame(X).assign(label=y, hospital=h, patient=h * 4 + s, slide_key=f"h{h}s{s}"))
    df = pd.concat(rows, ignore_index=True)
    return df, df[list(range(d))].to_numpy(np.float32)


def test_hospital_projector_fits_on_training_rows_only():
    df, X = world()
    tr = (df["hospital"] != 2).to_numpy()
    a = fm.HospitalProjector().fit(X[tr], df["hospital"].to_numpy()[tr])
    X2 = X.copy()
    X2[~tr] = np.random.default_rng(9).normal(size=X2[~tr].shape) * 50          # change the test rows entirely
    b = fm.HospitalProjector().fit(X2[tr], df["hospital"].to_numpy()[tr])
    assert np.array_equal(a.basis, b.basis) and np.array_equal(a.scaler.mean_, b.scaler.mean_)
    assert a.basis.shape[1] <= 3
    assert np.allclose(a.basis.T @ a.basis, np.eye(a.basis.shape[1]), atol=1e-5)


def test_projection_removes_hospital_information():
    df, X = world()
    h = df["hospital"].to_numpy()
    P = fm.HospitalProjector().fit(X, h)
    before = run_probe(X, h, df["slide_key"].to_numpy(), n_folds=4).accuracy_mean
    after = run_probe(P.transform(X), h, df["slide_key"].to_numpy(), n_folds=4).accuracy_mean
    assert before > 0.9 and after < before - 0.3


def test_hospital_projector_binary_k2_keeps_separating_direction():
    df, X = world()
    sub = df["hospital"].isin([0, 1]).to_numpy()
    X2, h2, s2 = X[sub], df["hospital"].to_numpy()[sub], df["slide_key"].to_numpy()[sub]
    P = fm.HospitalProjector().fit(X2, h2)
    assert P.basis.shape == (X2.shape[1], 1)
    assert np.allclose(P.basis.T @ P.basis, np.eye(1), atol=1e-5)
    before = run_probe(X2, h2, s2, n_folds=4).accuracy_mean
    after = run_probe(P.transform(X2), h2, s2, n_folds=4).accuracy_mean
    assert before > 0.9 and after < before - 0.3


def test_threshold_for_sensitivity_bounds_and_edge_targets():
    y = np.array([0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    for bad in (0.0, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="target sensitivity"):
            fm.threshold_for_sensitivity(y, scores, target=bad)
    t_tiny = fm.threshold_for_sensitivity(y, scores, target=1e-12)
    assert t_tiny == pytest.approx(0.9)
    assert fm.sens_spec(y, scores, t_tiny)[0] >= 1e-12
    t_one = fm.threshold_for_sensitivity(y, scores, target=1.0)
    assert t_one == pytest.approx(0.3)
    assert fm.sens_spec(y, scores, t_one)[0] == 1.0


def test_threshold_gives_target_sensitivity_and_is_trainset_only():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    s = rng.normal(size=5000) + 1.5 * y
    thr = fm.threshold_for_sensitivity(y, s, 0.9)
    sens, _ = fm.sens_spec(y, s, thr)
    assert 0.9 <= sens < 0.9 + 0.005
    assert fm.sens_spec(y, s, thr + 1e-6)[0] < sens or (s[y == 1] >= thr + 1e-6).mean() == sens


def test_ece_known_answers():
    y = np.array([0, 1] * 500)
    assert fm.ece(y, np.full(1000, 0.5)) == pytest.approx(0.0)           # calibrated
    assert fm.ece(np.ones(100), np.full(100, 0.1)) == pytest.approx(0.9)  # confidently wrong
    assert sum(r["n"] for r in fm.reliability(y, np.random.default_rng(0).random(1000))) == 1000


def test_shuffled_label_probe_is_at_chance():
    df, X = world()
    h = np.random.default_rng(0).permutation(df["hospital"].to_numpy())
    assert abs(run_probe(X, h, df["slide_key"].to_numpy()).accuracy_mean - 0.2) < 0.06


def test_oof_scores_cover_every_row_without_sharing_slides():
    df, X = world(n_per=100)
    s = fm.oof_scores(X, df["label"].to_numpy(), df["slide_key"].to_numpy(), 1.0)
    assert np.isfinite(s).all() and len(s) == len(df)


def test_fit_one_levels_never_share_slides_and_score_each_row_once():
    df, X = world(n_per=150)
    t = df.assign(row=np.arange(len(df)), idx=np.arange(len(df)))
    t["fold_hospital"] = t["hospital"]
    sl = {k: i % 5 for i, k in enumerate(sorted(t["slide_key"].unique()))}
    t["fold_slide"] = t["slide_key"].map(sl)
    t["fold_patient"] = t["fold_slide"]
    t["fold_patch"] = np.random.default_rng(0).integers(0, 5, len(t))
    for level in an.LEVELS:
        got = [an.fit_one(X, t, level, k) for k in range(5)]
        idx = np.concatenate([g["idx"] for g in got])
        assert sorted(idx) == list(range(len(t)))
    h = [an.fit_one(X, t, "hospital", k) for k in range(5)]
    assert all("threshold" in g and "score_rq3" in g for g in h)
    with pytest.raises(AssertionError):
        an.check_split(t, np.arange(10), np.arange(5, 15), "patch")
    same = np.flatnonzero(t["slide_key"] == "h0s0")
    with pytest.raises(AssertionError):
        an.check_split(t, same[:5], same[5:10], "slide")
    s0 = np.flatnonzero(t["slide_key"] == "h0s0")
    s1 = np.flatnonzero(t["slide_key"] == "h0s1")
    t_pat = t.copy()
    t_pat.loc[s1, "patient"] = t_pat.loc[s0[0], "patient"]
    with pytest.raises(AssertionError, match="a patient is on both sides"):
        an.check_split(t_pat, s0[:5], s1[:5], "patient")


def test_cnn_scores_rejects_duplicate_rows(tmp_path):
    t = pd.DataFrame({"row": [0, 1, 2, 3]})
    for k in range(5):
        d = tmp_path / f"p2-slide-f{k}-plain-s0"
        d.mkdir()
        (d / "DONE").write_text('{"model_hash": "h"}')
        rows = [0, 1] if k == 0 else ([1, 2, 3] if k == 1 else [])
        pd.DataFrame({"row": rows, "p_tumour": [0.5] * len(rows)}).to_parquet(d / "predictions.parquet")
    with pytest.raises(AssertionError, match="duplicate rows"):
        an.cnn_scores(tmp_path, "slide", "plain", t)


def test_bootstrap_interval_covers_a_known_auroc():
    df, _ = world(n_per=300)
    df["score"] = df["label"] * 1.0 + np.random.default_rng(0).normal(size=len(df))          # AUROC about 0.76
    est, lo, hi = bootstrap_ci(df, lambda d: an._auroc(d), "slide_key", 200, np.random.default_rng(0))
    assert lo < est < hi and 0.70 < est < 0.82 and hi - lo < 0.1


def test_validate_p3_results_rejects_leakage_signal_and_missing_keys():
    import copy

    from pathlens.result_schemas import SchemaError, validate_p3_results

    def est_ci(est: float = 0.8) -> dict:
        return {"est": est, "ci": [est - 0.05, est + 0.05]}

    d = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "git_commit": None,
        "source_runs": [{"run_id": "p3-phikon", "model_hash": "deadbeef"}],
        "features_sha256": "0" * 64,
        "levels": [
            {"level": lv, "phikon": est_ci(0.9), "cnn": est_ci(0.85), "phikon_minus_cnn": est_ci(0.05)}
            for lv in ("patch", "slide", "patient", "hospital")
        ],
        "rq1_probe": {
            "accuracy_mean": 0.9,
            "balanced_accuracy_mean": 0.89,
            "shuffled_control_accuracy_mean": 0.2,
            "chance": 0.2,
        },
        "per_hospital": [
            {
                "hospital": h,
                "phikon": est_ci(0.9),
                "cnn": est_ci(0.8),
                "phikon_rq3": est_ci(0.88),
                "phikon_minus_cnn": est_ci(0.1),
                "rq3_minus_phikon": est_ci(-0.02),
                "aug_minus_plain_cnn": est_ci(0.05),
                "rq4": {
                    "threshold": 0.5,
                    "sens": est_ci(0.9),
                    "spec": est_ci(0.85),
                    "ece": est_ci(0.04),
                },
            }
            for h in range(5)
        ],
        "hospital_pooled": {
            "phikon_rq3": est_ci(0.88),
            "rq3_minus_phikon": est_ci(-0.02),
            "aug_minus_plain_cnn": est_ci(0.05),
        },
    }
    validate_p3_results(d)
    bad = copy.deepcopy(d)
    bad["rq1_probe"]["shuffled_control_accuracy_mean"] = 0.6
    with pytest.raises(SchemaError):
        validate_p3_results(bad)
    bad = copy.deepcopy(d)
    del bad["per_hospital"][0]["rq4"]["ece"]
    with pytest.raises(SchemaError):
        validate_p3_results(bad)
