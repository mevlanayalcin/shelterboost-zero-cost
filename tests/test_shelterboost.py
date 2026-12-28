"""ShelterBoost Zero-Cost — pytest suite for the zero-leakage pipeline.

Every test exercises real behaviour of ``src/shelterboost_pipeline.py`` and the
static app: grouped fold isolation, the in-fold text leakage scrubber, the
honest feature-set contract, nested-OOF QWK optimisation, Pawpularity clipping,
int8 ONNX export + parity, and the repository hygiene invariants.

Run with: pytest -q tests/test_shelterboost.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
WEB = ROOT / "web"
MODELS = ROOT / "models"
ARTIFACTS = ROOT / "artifacts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import shelterboost_pipeline as sb  # noqa: E402

ONNX_SIZE_CEILING = 12_000_000  # Both deployed graphs, decimal MB.


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def grouped():
    """Synthetic Kaggle-shaped frame with cluster groups and audited folds."""
    df = sb.make_synthetic_adoption(n_rows=420, n_rescuers=36, seed=13)
    y = np.asarray(df["AdoptionSpeed"], dtype=int)
    rescuer_ids = df["RescuerID"].astype(str).tolist()
    hashes = sb.parse_phash_column(df)
    clusters = sb.build_isolation_clusters(rescuer_ids, hashes)
    folds = sb.make_group_folds(y, clusters, n_splits=5, seed=13)
    audit = sb.audit_group_isolation(folds, rescuer_ids, clusters, hashes)
    return {
        "df": df,
        "y": y,
        "rescuer_ids": rescuer_ids,
        "hashes": hashes,
        "clusters": clusters,
        "folds": folds,
        "audit": audit,
    }


@pytest.fixture(scope="module")
def evaluated():
    """Small end-to-end evaluation of both honest feature sets."""
    df = sb.make_synthetic_adoption(n_rows=240, n_rescuers=24, seed=21)
    y = np.asarray(df["AdoptionSpeed"], dtype=int)
    rescuer_ids = df["RescuerID"].astype(str).tolist()
    hashes = sb.parse_phash_column(df)
    clusters = sb.build_isolation_clusters(rescuer_ids, hashes)
    folds = sb.make_group_folds(y, clusters, n_splits=3, seed=21)
    base = sb.build_intake_base(df)
    intake = sb.evaluate_feature_set(df, base, y, folds, "intake_only", with_full_extra=False, seed=21)
    full = sb.evaluate_feature_set(df, base, y, folds, "full_offline", with_full_extra=True, seed=21)
    return {"df": df, "y": y, "folds": folds, "intake": intake, "full": full}


# --------------------------------------------------------------------------- #
# Schema + synthetic generators
# --------------------------------------------------------------------------- #
def test_synthetic_adoption_matches_kaggle_schema():
    df = sb.make_synthetic_adoption(n_rows=120, n_rescuers=12, seed=3)
    for column in (
        "PetID",
        "RescuerID",
        "Description",
        *sb.INTAKE_COLS,
        *sb.FULL_EXTRA_COLS,
        "AdoptionSpeed",
        "pHash",
        *sb.PHOTO_FEATURE_COLS,
    ):
        assert column in df.columns, f"missing column {column}"
    assert df["AdoptionSpeed"].between(0, 4).all()
    assert df["pHash"].str.fullmatch(r"[0-9a-f]{16}").all()
    assert df["Description"].str.len().gt(0).all()
    assert df["PetID"].is_unique


def test_synthetic_pawpularity_matches_kaggle_schema():
    paw = sb.make_synthetic_pawpularity(n_rows=150, seed=4)
    for flag in sb.PAW_COMPOSITION_FLAGS:
        assert set(paw[flag].unique()) <= {0, 1}
    for column in sb.PHOTO_FEATURE_COLS:
        assert column in paw.columns
    assert paw["Pawpularity"].between(1, 100).all()
    assert paw["Id"].is_unique


# --------------------------------------------------------------------------- #
# pHash primitives + union-find clustering
# --------------------------------------------------------------------------- #
def test_perceptual_hash_of_identical_images_collides_and_different_images_do_not():
    gradient = np.tile(np.linspace(0.0, 255.0, 64), (64, 1))
    checker = np.indices((64, 64)).sum(axis=0) % 2 * 255.0

    hash_gradient = sb.phash_from_gray64(gradient)
    assert 0 <= hash_gradient < 2**64
    assert sb.phash_from_gray64(gradient.copy()) == hash_gradient
    assert sb.hamming64(hash_gradient, hash_gradient) == 0

    vertical = np.tile(np.linspace(0.0, 255.0, 64)[:, None], (1, 64))
    assert sb.hamming64(hash_gradient, sb.phash_from_gray64(np.flipud(gradient))) == 0, "row-flip is a no-op"
    assert sb.hamming64(hash_gradient, sb.phash_from_gray64(vertical)) > sb.PHASH_HAMMING_THRESHOLD
    assert sb.hamming64(hash_gradient, sb.phash_from_gray64(checker)) > sb.PHASH_HAMMING_THRESHOLD
    assert sb.phash_from_gray64(gradient.astype(np.uint8)) == sb.phash_from_gray64(
        gradient.astype(np.uint8).copy()
    )
    with pytest.raises(ValueError):
        sb.phash_from_gray64(np.zeros((32, 32)))


def test_hamming_and_popcount_helpers():
    assert sb.popcount64(0) == 0
    assert sb.popcount64((1 << 64) - 1) == 64
    assert sb.hamming64(0, 0b1011) == 3
    assert sb.hamming64(0xFFFFFFFFFFFFFFFF, 0) == 64


def test_phash_neighbor_pairs_matches_brute_force():
    rng = np.random.default_rng(3)
    hashes = [int(value) for value in rng.integers(0, 1 << 63, size=40, dtype=np.int64)]
    hashes.append(hashes[0] ^ 0b1111)
    hashes.append(hashes[1] ^ (1 << 40))
    hashes.append(hashes[2] ^ 0b11111111)

    fast = sb.phash_neighbor_pairs(hashes, threshold=8)
    brute = sorted(
        (i, j)
        for i in range(len(hashes))
        for j in range(i + 1, len(hashes))
        if sb.hamming64(hashes[i], hashes[j]) <= 8
    )
    assert fast == brute
    assert len(fast) >= 3
    assert sb.phash_neighbor_pairs(hashes, threshold=0) == sorted(
        (i, j)
        for i in range(len(hashes))
        for j in range(i + 1, len(hashes))
        if hashes[i] == hashes[j]
    )


def test_isolation_clusters_union_rescuers_and_near_duplicate_photos():
    rescuer_ids = ["R1", "R1", "R2", "R3", "R4"]
    hashes = [
        0x0000_0000_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF,  # same rescuer as row 0, far hash
        0x0000_0000_0000_00FF,  # different rescuer, 8 bits from row 0
        0xFFFF_0000_0000_0000,  # 32 bits from row 0 and 40 from row 2
        0xFFFF_0000_0000_0000,  # exact duplicate of row 3
    ]
    clusters = sb.build_isolation_clusters(rescuer_ids, hashes)
    assert clusters[0] == clusters[1] == clusters[2], "rescuer + near-duplicate pHash unite"
    assert clusters[3] == clusters[4]
    assert clusters[0] != clusters[3], "far hashes stay isolated"
    assert len(set(clusters.tolist())) == 2


def test_union_find_handles_transitive_merges():
    uf = sb.UnionFind(5)
    uf.union(0, 1)
    uf.union(1, 2)
    uf.union(3, 4)
    labels = uf.labels()
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4]
    assert labels[0] != labels[3]


# --------------------------------------------------------------------------- #
# Zero-leakage fold isolation
# --------------------------------------------------------------------------- #
def test_folds_have_zero_rescuer_and_zero_phash_overlap(grouped):
    audit = grouped["audit"]
    assert audit["group_leak_folds"] == 0
    assert audit["phash_leak_folds"] == 0
    assert audit["cross_fold_phash_pairs"] == 0
    assert audit["folds"] == len(grouped["folds"])
    assert len(audit["per_fold"]) == len(grouped["folds"])


def test_fold_isolation_holds_under_independent_brute_force_check(grouped):
    rescuer_ids = np.asarray(grouped["rescuer_ids"], dtype=object)
    hashes = grouped["hashes"]
    for train_idx, val_idx in grouped["folds"]:
        assert set(rescuer_ids[train_idx]) & set(rescuer_ids[val_idx]) == set()
        assert set(grouped["clusters"][train_idx].tolist()) & set(grouped["clusters"][val_idx].tolist()) == set()
        train_hashes = [hashes[i] for i in train_idx]
        for val_row in val_idx:
            for train_hash in train_hashes:
                assert sb.hamming64(hashes[val_row], train_hash) > sb.PHASH_HAMMING_THRESHOLD


def test_every_row_is_validated_exactly_once(grouped):
    seen = np.zeros(len(grouped["y"]), dtype=int)
    for _, val_idx in grouped["folds"]:
        seen[val_idx] += 1
    assert np.all(seen == 1)


def test_auditor_detects_deliberate_leakage(grouped):
    leaked = [(np.arange(0, 300), np.arange(0, 120))]
    audit = sb.audit_group_isolation(
        leaked, grouped["rescuer_ids"], grouped["clusters"], grouped["hashes"]
    )
    assert audit["group_leak_folds"] == 1
    assert audit["phash_leak_folds"] == 1
    assert audit["per_fold"][0]["rescuer_overlap"] > 0


def test_parse_phash_column_is_robust():
    frame = pd.DataFrame({"pHash": ["00000000000000ff", "FFFFFFFFFFFFFFFF", "nothex", None]})
    parsed = sb.parse_phash_column(frame)
    assert parsed == [0xFF, (1 << 64) - 1, 0, 0]
    assert sb.parse_phash_column(pd.DataFrame({"PetID": ["a", "b"]})) == [0, 0]


# --------------------------------------------------------------------------- #
# Text leakage scrubber
# --------------------------------------------------------------------------- #
def test_scrubber_strips_blocklist_terms_and_counts_rows():
    scrubber = sb.TextLeakScrubber()
    clean, flagged = scrubber.scrub_series(
        [
            "Luna is RESERVED and already found a home.",
            "Marlow is a calm dog who loves long walks.",
            "Urgent: two kittens need fostering out today.",
            None,
            float("nan"),
        ]
    )
    assert flagged.sum() == 2
    assert not re.search(r"reserved|already found", clean[0], re.IGNORECASE)
    assert clean[1] == "Marlow is a calm dog who loves long walks."
    assert "urgent" not in clean[2].lower()
    assert "fostered out" not in clean[2].lower()
    assert clean[3] == "" and clean[4] == ""
    assert scrubber.scrub("readopted home")[1] is False, "word boundaries respected"


def test_scrubber_report_is_populated():
    texts = ["adopted and happy", "gentle calm dog", "reserved pending"]
    scrubber = sb.TextLeakScrubber()
    scrubber.fit(texts, np.array([0, 2, 1]))
    report = scrubber.report()
    assert report["flagged_rows"] == 2
    assert report["blocklist_terms"] == list(sb.LEAK_BLOCKLIST)
    assert report["corr_threshold"] == sb.NGRAM_CORR_THRESHOLD
    assert isinstance(report["dropped_ngrams"], list)


def test_scrubber_drops_synthetically_injected_leaky_ngram():
    rng = np.random.default_rng(5)
    n = 240
    y = rng.integers(0, 5, n)
    filler = ["friendly", "calm", "gentle", "playful", "curious", "litter", "indoor"]
    texts = []
    for idx in range(n):
        tokens = list(rng.choice(filler, size=8))
        if y[idx] <= 1:
            tokens += ["kaggleleak"] * 3
        texts.append(" ".join(tokens))

    scrubber = sb.TextLeakScrubber(seed=1)
    scrubber.fit(texts, y)

    assert "kaggleleak" in scrubber.dropped_ngrams_
    assert abs(scrubber.dropped_correlations_["kaggleleak"]) > sb.NGRAM_CORR_THRESHOLD
    assert all(
        abs(corr) > sb.NGRAM_CORR_THRESHOLD for corr in scrubber.dropped_correlations_.values()
    ), "only |corr| > 0.15 n-grams are dropped"
    assert "kaggleleak" not in scrubber.vocab_
    report = scrubber.report()
    assert report["dropped_ngram_count"] >= 1
    assert "kaggleleak" in report["dropped_ngrams"][0]

    svd, stats = scrubber.transform(texts)
    assert svd.shape == (n, sb.SVD_COMPONENTS)
    assert stats.shape == (n, len(sb.DESC_STAT_COLS))
    assert np.all(np.isfinite(svd))


def test_scrubber_filter_is_fit_strictly_in_fold():
    rng = np.random.default_rng(9)
    words = ["gentle", "calm", "friendly", "playful", "curious", "litter"]
    train_texts = [" ".join(rng.choice(words, size=6)) for _ in range(120)]
    train_y = rng.integers(0, 5, 120)
    scrubber = sb.TextLeakScrubber(seed=1)
    scrubber.fit(train_texts, train_y)

    train_corpus = " ".join(train_texts)
    # Chance correlations inside a small training fold are legitimate and may be
    # dropped; what must never happen is a held-out token entering the filter.
    assert "leaktoken" not in scrubber.dropped_ngrams_
    assert "leaktoken" not in scrubber.vocab_
    assert all(token in train_corpus for token in scrubber.vocab_)
    for ngram, correlation in scrubber.dropped_correlations_.items():
        assert abs(correlation) > sb.NGRAM_CORR_THRESHOLD
        assert all(token in train_corpus for token in ngram.split())

    val_texts = ["leaktoken leaktoken gentle calm"] * 30
    svd, stats = scrubber.transform(val_texts)
    assert svd.shape[0] == 30
    assert stats.shape[0] == 30
    assert "leaktoken" not in scrubber.dropped_ngrams_, "held-out text never influences the filter"


def test_scrubber_survives_empty_and_tiny_folds():
    scrubber = sb.TextLeakScrubber()
    scrubber.fit([], [])
    svd, stats = scrubber.transform([])
    assert svd.shape == (0, sb.SVD_COMPONENTS)
    assert stats.shape == (0, len(sb.DESC_STAT_COLS))

    constant = sb.TextLeakScrubber()
    constant.fit(["same text"] * 10, [2] * 10)
    assert constant.dropped_ngrams_ == []
    assert constant.transform(["same text"] * 3)[0].shape == (3, sb.SVD_COMPONENTS)


# --------------------------------------------------------------------------- #
# Honest feature sets + ensemble evaluation
# --------------------------------------------------------------------------- #
def test_intake_only_excludes_every_post_outcome_column():
    intake = set(sb.intake_feature_names())
    for forbidden in ("Quantity", "Fee", "VideoAmt", "PhotoAmt"):
        assert forbidden not in intake, f"{forbidden} leaks post-outcome information"
        assert forbidden in sb.full_feature_names()
        assert forbidden not in sb.student_feature_names()
    assert set(sb.FORBIDDEN_INTAKE_COLS) == {"Quantity", "Fee", "VideoAmt", "PhotoAmt"}
    for column in sb.INTAKE_COLS + sb.DERIVED_COLS + sb.DESC_STAT_COLS + sb.PHOTO_FEATURE_COLS:
        assert column in intake
    assert len(sb.intake_feature_names()) == (
        len(sb.INTAKE_COLS) + len(sb.DERIVED_COLS) + sb.SVD_COMPONENTS + len(sb.DESC_STAT_COLS) + len(sb.PHOTO_FEATURE_COLS)
    )


def test_feature_set_evaluation_reports_both_views(evaluated):
    intake = evaluated["intake"]
    full = evaluated["full"]
    assert intake["tag"] == "intake_only"
    assert full["tag"] == "full_offline"
    assert intake["feature_names"] == sb.intake_feature_names()
    assert full["feature_names"] == sb.full_feature_names()
    assert intake["excluded_post_outcome"] == list(sb.FORBIDDEN_INTAKE_COLS)
    assert full["excluded_post_outcome"] == []
    assert full["n_features"] == intake["n_features"] + len(sb.FULL_EXTRA_COLS)

    names = {family["name"] for family in intake["families"]}
    assert {"lightgbm", "xgboost", "catboost", "ridge"} <= names
    assert any(family["has_classifier"] for family in intake["families"])

    for result in (intake, full):
        assert result["oof_cont"].shape == (len(evaluated["y"]),)
        assert np.all((result["oof_cont"] >= 0) & (result["oof_cont"] <= 4))
        assert -1.0 <= result["qwk_rounded_raw"] <= 1.0
        assert -1.0 <= result["qwk_oof_optimized"] <= 1.0
        assert -1.0 <= result["qwk_nested_oof"] <= 1.0
        assert 0.0 <= result["auc_wait_gt_30d"] <= 1.0
        assert 0.0 <= result["pr_auc_wait_gt_30d"] <= 1.0
        assert 0.0 <= result["brier_raw"] <= 1.0
        assert len(result["thresholds"]) == 4
        assert result["thresholds"] == sorted(result["thresholds"])
        assert result["text_leak_report"]["flagged_rows"] > 0
        assert result["text_leak_report"]["corr_threshold"] == sb.NGRAM_CORR_THRESHOLD
        assert np.isfinite(result["oof_mae"]) and np.isfinite(result["oof_rmse"])
        proba = result["oof_proba"]
        rows_with_proba = proba.sum(axis=1) > 0
        assert rows_with_proba.any()
        assert np.allclose(proba[rows_with_proba].sum(axis=1), 1.0, atol=1e-6)


def test_nested_oof_metrics_are_not_better_than_in_sample_fit(evaluated):
    intake = evaluated["intake"]
    nested = intake["nested_threshold_details"]
    total_rows = len(evaluated["y"])
    for fold, detail in zip(evaluated["folds"], nested):
        _, val_idx = fold
        assert detail["held_out_rows"] == len(val_idx)
        assert detail["threshold_fit_rows"] == total_rows - len(val_idx)
    assert intake["qwk_nested_oof"] <= intake["qwk_oof_optimized"] + 1e-9


# --------------------------------------------------------------------------- #
# QWK threshold optimisation
# --------------------------------------------------------------------------- #
def _signal_frame(n: int = 400, seed: int = 7):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 5, n)
    pred = np.clip(y + rng.normal(0.0, 0.6, n), 0.0, 4.0)
    folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(pred))
    return y, pred, folds


def test_threshold_optimizer_returns_sorted_cutpoints():
    y, pred, _ = _signal_frame()
    cuts = sb.fit_qwk_thresholds(y, pred, seed=7)
    assert cuts.shape == (4,)
    assert np.all(np.diff(cuts) >= 0)
    assert np.all(cuts >= -1.0) and np.all(cuts <= 5.0)

    baseline = sb.qwk_score(y, sb.apply_thresholds(pred, [0.5, 1.5, 2.5, 3.5]))
    optimised = sb.qwk_score(y, sb.apply_thresholds(pred, cuts))
    assert optimised >= baseline - 1e-9, "the rounded-cutpoint start is never worsened"


def test_apply_thresholds_maps_extremes_into_zero_to_four():
    labels = sb.apply_thresholds(np.array([-5.0, 0.0, 0.49, 0.5, 1.5, 2.5, 3.5, 9.0]), [0.5, 1.5, 2.5, 3.5])
    assert labels.tolist() == [0, 0, 0, 1, 2, 3, 4, 4]
    assert sb.qwk_score([], []) == 0.0


def test_nested_threshold_evaluation_uses_disjoint_folds_only():
    y, pred, folds = _signal_frame()
    score, nested, details = sb.nested_oof_threshold_evaluation(
        y, pred, folds, return_details=True
    )
    assert len(nested) == len(y)
    assert np.all(np.isin(nested, np.arange(5)))
    assert math.isfinite(score)
    all_rows = np.arange(len(y))
    for (train_idx, val_idx), detail in zip(folds, details):
        assert detail["held_out_rows"] == len(val_idx)
        assert detail["threshold_fit_rows"] == len(np.setdiff1d(all_rows, val_idx))
        assert np.all(np.isin(nested[val_idx], np.arange(5)))

    overlapping = [(np.arange(0, 200), np.arange(0, 50))]
    with pytest.raises(AssertionError):
        sb.nested_oof_threshold_evaluation(y, pred, overlapping)


def test_nested_qwk_beats_a_random_baseline():
    y, pred, folds = _signal_frame(seed=11)
    nested_score, _, _ = sb.nested_oof_threshold_evaluation(y, pred, folds, return_details=True)
    rng = np.random.default_rng(2024)
    random_score = sb.qwk_score(y, rng.integers(0, 5, len(y)))
    assert nested_score > 0.3
    assert abs(random_score) < 0.15
    assert nested_score > random_score + 0.2


def test_sigmoid_calibration_improves_or_matches_brier():
    y, pred, _ = _signal_frame(seed=17)
    binary = (y == 4).astype(int)
    scores = np.clip(pred / 4.0, 1e-6, 1 - 1e-6)
    a, b = sb.fit_sigmoid_calibration(scores, binary)
    calibrated = sb.apply_sigmoid_calibration(scores, a, b)
    assert np.all((calibrated >= 0) & (calibrated <= 1))
    raw_brier = float(np.mean((scores - binary) ** 2))
    calibrated_brier = float(np.mean((calibrated - binary) ** 2))
    assert calibrated_brier <= raw_brier + 0.02


# --------------------------------------------------------------------------- #
# Pawpularity pipeline
# --------------------------------------------------------------------------- #
def test_pawpularity_cv_clips_predictions_into_range():
    paw = sb.make_synthetic_pawpularity(n_rows=300, seed=5)
    result = sb.run_pawpularity_cv(paw, n_splits=4, seed=5)

    assert result["n_rows"] == 300
    assert result["n_folds"] == 4
    assert result["features"] == list(sb.PAW_FEATURE_COLS)
    assert result["target_range"] == [1.0, 100.0]
    assert result["oof"].shape == (300,)
    assert result["oof"].min() >= 1.0
    assert result["oof"].max() <= 100.0
    assert set(result["blend"]) == {"rmse", "mae", "spearman"}
    assert result["blend"]["rmse"] > 0
    assert result["blend"]["mae"] > 0
    assert result["blend"]["spearman"] > 0.2
    assert {"ridge", "lightgbm", "hist_gbr"} <= set(result["families"])


def test_pawpularity_family_predictions_are_all_clipped_in_metrics():
    paw = sb.make_synthetic_pawpularity(n_rows=120, seed=6)
    frame = paw.copy()
    frame.loc[:5, "Pawpularity"] = 1
    frame.loc[6:11, "Pawpularity"] = 100
    result = sb.run_pawpularity_cv(frame, n_splits=3, seed=6)
    assert result["oof"].min() >= 1.0
    assert result["oof"].max() <= 100.0
    assert math.isfinite(result["blend"]["spearman"])


# --------------------------------------------------------------------------- #
# Image metrics + cost model
# --------------------------------------------------------------------------- #
def test_image_metrics_from_rgb_reports_composition():
    black = sb.image_metrics_from_rgb(np.zeros((10, 20, 3)))
    assert black["photo_brightness"] == 0.0
    assert black["photo_contrast"] == 0.0
    assert black["photo_aspect_ratio"] == 2.0
    assert 0.0 <= black["photo_entropy"] <= 1.0

    gradient = np.tile(np.linspace(0.0, 1.0, 32), (16, 1))[:, :, None].repeat(3, axis=2)
    metrics = sb.image_metrics_from_rgb(gradient)
    assert 0.0 <= metrics["photo_brightness"] <= 1.0
    assert metrics["photo_contrast"] > 0.2
    assert metrics["photo_entropy"] > 0.3
    for column in sb.PHOTO_FEATURE_COLS:
        assert math.isfinite(metrics[column])
    with pytest.raises(ValueError):
        sb.image_metrics_from_rgb(np.zeros((4, 4)))


def test_cost_model_reports_zero_gpu_and_cheap_static_hosting():
    small = sb.compute_cost_model(1000, 18.0, 0.06)
    assert small["inferenceCostPer1k"] == 0.0
    assert small["inferenceCostPer1kUsers"] == 0.0
    assert small["dbCostPer1k"] == 0.0
    assert small["gpuInferenceUsd"] == 0.0
    assert small["apiKeyRequired"] is False
    assert small["fundsRaisedUsd"] == pytest.approx(1080.0)
    assert small["netMarginUsd"] == pytest.approx(1080.0)

    large = sb.compute_cost_model(100_000, 18.0, 0.05)
    assert large["cdnMonthlyUsd"] < 0.5
    assert large["costPer1kUsersUsd"] < 0.01
    assert sb.compute_cost_model(0, -5, 2)["fundsRaisedUsd"] == 0.0


# --------------------------------------------------------------------------- #
# int8 ONNX export
# --------------------------------------------------------------------------- #
def test_student_export_produces_checkable_int8_onnx_with_parity(tmp_path):
    import onnx
    import onnxruntime as ort

    df = sb.make_synthetic_adoption(n_rows=240, n_rescuers=24, seed=31)
    base = sb.build_intake_base(df)
    _, stats = sb.TextLeakScrubber(seed=31).transform(df["Description"].tolist())
    for index, column in enumerate(sb.DESC_STAT_COLS):
        base[column] = stats[:, index]
    X = sb.student_matrix(base)
    y = np.asarray(df["AdoptionSpeed"], dtype=float)

    pipe = sb.train_student(X, y, seed=31)
    fp32_path = tmp_path / "student_fp32.onnx"
    int8_path = tmp_path / "student_int8.onnx"
    export = sb.export_int8_student(pipe, X.shape[1], fp32_path, int8_path)

    assert fp32_path.is_file() and int8_path.is_file()
    assert export["int8_bytes"] < export["fp32_bytes"]
    assert export["int8_bytes"] < ONNX_SIZE_CEILING
    onnx.checker.check_model(str(int8_path))

    session = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    predictions = session.run(None, {input_name: X[:4].astype(np.float32)})
    assert predictions[0].shape[0] == 4

    parity = sb.verify_onnx_parity(fp32_path, int8_path, X[:64], seed=31)
    assert parity["parity_ok"] is True, parity
    assert parity["max_abs_diff"] < 0.05 or parity["spearman"] >= 0.99


def test_student_predictions_track_the_teacher_target(tmp_path):
    df = sb.make_synthetic_adoption(n_rows=320, n_rescuers=32, seed=37)
    base = sb.build_intake_base(df)
    _, stats = sb.TextLeakScrubber(seed=37).transform(df["Description"].tolist())
    for index, column in enumerate(sb.DESC_STAT_COLS):
        base[column] = stats[:, index]
    X = sb.student_matrix(base)
    y = np.asarray(df["AdoptionSpeed"], dtype=float)

    pipe = sb.train_student(X, y, seed=37)
    predictions = sb.predict_student(pipe, X)
    assert predictions.shape == y.shape
    assert np.all(np.isfinite(predictions))
    correlation = float(np.corrcoef(predictions, y)[0, 1])
    assert correlation > 0.2, correlation


@pytest.mark.parametrize(
    "parity, cv_spearman, expected",
    [
        ({"parity_ok": True, "max_abs_diff": 0.01, "spearman": 0.999}, 0.42, True),
        ({"parity_ok": True}, sb.PAW_ONNX_MIN_SPEARMAN, True),
        ({"parity_ok": True}, 0.2499, False),
        ({"parity_ok": True}, 0.0297, False),
        ({"parity_ok": False, "max_abs_diff": 0.22, "spearman": 0.98}, 0.90, False),
        ({"parity_ok": False}, 0.03, False),
        (None, 0.90, False),
        ({"parity_ok": True}, float("nan"), False),
    ],
)
def test_pawpularity_onnx_gate_requires_parity_and_a_spearman_floor(parity, cv_spearman, expected):
    gate = sb.pawpularity_onnx_gate(parity, cv_spearman)
    assert gate["min_cv_spearman"] == sb.PAW_ONNX_MIN_SPEARMAN == 0.25
    assert gate["enabled"] is expected
    assert gate["parity_ok"] is bool(parity is not None and parity.get("parity_ok") is True)
    assert gate["reason"]
    if expected:
        assert "shipping floor" in gate["reason"]
    else:
        assert "parity" in gate["reason"] or "Spearman" in gate["reason"]


def test_pawpularity_onnx_gate_reports_both_failed_conditions():
    gate = sb.pawpularity_onnx_gate({"parity_ok": False, "max_abs_diff": 0.22}, 0.0297)
    assert gate["enabled"] is False
    assert "int8 parity not cleared" in gate["reason"]
    assert "0.0297 < 0.25" in gate["reason"]


@pytest.mark.skipif(not (MODELS / "shelterboost_meta.json").is_file(), reason="models not generated yet")
def test_generated_models_contract_and_gated_parity():
    import onnx
    import onnxruntime as ort

    meta = json.loads((MODELS / "shelterboost_meta.json").read_text())
    assert meta["license"] == "MIT"
    assert meta["student_features"] == sb.student_feature_names()
    assert len(meta["feature_medians"]) == len(sb.STUDENT_FEATURE_COLS)
    assert set(meta["leak_blocklist"]) == set(sb.LEAK_BLOCKLIST)
    assert len(meta["thresholds"]) == 4
    assert meta["thresholds"] == sorted(meta["thresholds"])
    assert meta["cost_model"]["per_1k_users"]["inferenceCostPer1k"] == 0.0
    assert meta["cost_model"]["per_100k_users"]["cdnMonthlyUsd"] < 0.5
    assert meta["security"] == {"hardcoded_api_keys": 0, "scraping_calls": 0, "network_calls": 0}
    assert meta["adoption_student"]["parity"]["parity_ok"] is True
    assert meta["isolation_audit"]["folds"]["group_leak_folds"] == 0
    assert meta["isolation_audit"]["folds"]["phash_leak_folds"] == 0

    gate = meta["pawpularity_gate"]
    assert gate["min_cv_spearman"] == sb.PAW_ONNX_MIN_SPEARMAN == 0.25
    assert gate["enabled"] is meta["pawpularity_onnx_enabled"]
    assert gate["enabled"] is bool(gate["parity_ok"] and gate["cv_spearman"] >= sb.PAW_ONNX_MIN_SPEARMAN)
    assert isinstance(gate["reason"], str) and gate["reason"]
    student = meta["pawpularity_student"]
    assert set(student["parity"]) >= {"max_abs_diff", "spearman", "parity_ok", "n_samples"}
    assert student["features"] == list(sb.PAW_FEATURE_COLS)

    adoption = MODELS / "shelterboost_adoption_int8.onnx"
    assert adoption.is_file()
    onnx.checker.check_model(str(adoption))
    assert adoption.stat().st_size < ONNX_SIZE_CEILING
    assert meta["adoption_student"]["onnx"] == adoption.name

    adoption_parity = sb.verify_onnx_parity(
        ARTIFACTS / "adoption_student_fp32.onnx",
        adoption,
        np.zeros((8, len(sb.STUDENT_FEATURE_COLS)), dtype=np.float32),
        seed=meta["seed"],
    )
    assert adoption_parity["parity_ok"] is True, adoption_parity

    pawpularity = MODELS / "shelterboost_pawpularity_int8.onnx"
    if gate["enabled"]:
        assert pawpularity.is_file()
        assert student["enabled"] is True
        assert student["onnx"] == pawpularity.name
        assert (adoption.stat().st_size + pawpularity.stat().st_size) < ONNX_SIZE_CEILING
        onnx.checker.check_model(str(pawpularity))
        session = ort.InferenceSession(str(pawpularity), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        expected_shape = student.get("input_shape")
        if expected_shape and len(expected_shape) == 4:
            dummy_shape = (2, int(expected_shape[1]), int(expected_shape[2]), int(expected_shape[3]))
        else:
            dummy_shape = (2, len(sb.PAW_FEATURE_COLS))
        output = session.run(None, {input_name: np.zeros(dummy_shape, dtype=np.float32)})
        assert output[0].shape[0] == 2
    else:
        assert not pawpularity.is_file(), "a gated vision student must never be written into models/"
        assert student["enabled"] is False
        assert student["onnx"] is None


@pytest.mark.skipif(not (ARTIFACTS / "baseline_metrics.json").is_file(), reason="artifacts not generated yet")
def test_baseline_artifacts_record_zero_leaks():
    baseline = json.loads((ARTIFACTS / "baseline_metrics.json").read_text())
    assert baseline["isolation"]["group_leak_folds"] == 0
    assert baseline["isolation"]["phash_leak_folds"] == 0
    assert baseline["onnx_combined_int8_bytes"] < ONNX_SIZE_CEILING
    assert len(baseline["results"]) == 2
    assert baseline["text_leak_report"]["flagged_rows"] > 0
    assert baseline["student"]["adoption"]["parity"]["parity_ok"] is True

    paw_student = baseline["student"]["pawpularity"]
    if paw_student is not None:
        assert paw_student["export"]["int8_bytes"] > 0
        assert paw_student["enabled"] is paw_student["gate"]["enabled"]
        assert paw_student["enabled"] is bool(
            paw_student["gate"]["parity_ok"] and paw_student["gate"]["cv_spearman"] >= sb.PAW_ONNX_MIN_SPEARMAN
        )
        shipped = (MODELS / "shelterboost_pawpularity_int8.onnx").is_file()
        assert shipped is paw_student["enabled"]

    for name in ("oof_intake.npy", "oof_full.npy", "oof_y.npy"):
        array = np.load(ARTIFACTS / name)
        assert array.shape == (baseline["rows"],)
    oof_y = np.load(ARTIFACTS / "oof_y.npy")
    assert set(np.unique(oof_y)) <= {0, 1, 2, 3, 4}


# --------------------------------------------------------------------------- #
# Static app contract
# --------------------------------------------------------------------------- #
def test_web_core_mirrors_the_python_feature_schema():
    source = (WEB / "js" / "shelterboost-core.js").read_text(encoding="utf-8")
    for name in sb.student_feature_names():
        assert f'"{name}"' in source, f"web core is missing student feature {name}"
    for name in sb.PAW_COMPOSITION_FLAGS:
        assert f'"{name}"' in source
    for term in sb.LEAK_BLOCKLIST:
        assert f'"{term}"' in source


def test_web_models_ships_only_the_metadata_approved_students():
    web_models = WEB / "models"
    meta = json.loads((web_models / "shelterboost_meta.json").read_text(encoding="utf-8"))
    present = {path.name for path in web_models.iterdir() if path.is_file()}

    assert "shelterboost_meta.json" in present
    assert "shelterboost_adoption_int8.onnx" in present
    assert (web_models / "shelterboost_adoption_int8.onnx").stat().st_size > 0
    assert meta["adoption_student"]["parity"]["parity_ok"] is True
    assert meta["adoption_student"]["onnx"] == "shelterboost_adoption_int8.onnx"

    enabled = meta["pawpularity_onnx_enabled"]
    assert enabled is meta["pawpularity_gate"]["enabled"]
    assert enabled is bool(
        meta["pawpularity_gate"]["parity_ok"]
        and meta["pawpularity_gate"]["cv_spearman"] >= sb.PAW_ONNX_MIN_SPEARMAN
    )
    if enabled:
        assert "shelterboost_pawpularity_int8.onnx" in present
        assert meta["pawpularity_student"]["onnx"] == "shelterboost_pawpularity_int8.onnx"
        assert meta["pawpularity_student"]["parity"]["parity_ok"] is True
        assert present == {
            "shelterboost_adoption_int8.onnx",
            "shelterboost_meta.json",
            "shelterboost_pawpularity_int8.onnx",
        }, present
    else:
        assert "shelterboost_pawpularity_int8.onnx" not in present
        assert meta["pawpularity_student"]["onnx"] is None
        assert meta["pawpularity_student"]["enabled"] is False
        assert present == {"shelterboost_adoption_int8.onnx", "shelterboost_meta.json"}, present


def test_web_app_exposes_the_required_surface():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'class="skip-link" href="#main"' in html
    assert 'id="main"' in html
    assert 'role="tablist"' in html
    assert html.count('role="tab"') == 4
    assert html.count('role="tabpanel"') == 4
    assert 'aria-live="polite"' in html
    assert 'aria-describedby=' in html
    assert 'role="region"' in html
    assert re.search(r'tabindex="0"\s+role="region"', html)
    assert not re.search(r"\son[a-z]+\s*=", html, re.IGNORECASE), "no inline event handlers"

    controls = re.findall(r'aria-controls="(panel-[a-z]+)"', html)
    assert len(controls) == 4
    for panel in controls:
        assert f'id="{panel}"' in html

    css = (WEB / "styles.css").read_text(encoding="utf-8")
    assert "@container (max-width: 44rem)" in css
    assert "container-type: inline-size" in css
    assert "position: sticky" in css
    assert "prefers-reduced-motion: reduce" in css
    assert "prefers-color-scheme: dark" in css


def test_demo_listings_are_fictional_and_complete():
    payload = json.loads((WEB / "data" / "demo_listings.json").read_text(encoding="utf-8"))
    listings = payload["listings"]
    assert len(listings) == 12
    assert "fictional" in payload["notice"].lower()
    identifiers = set()
    for listing in listings:
        assert listing["id"] not in identifiers
        identifiers.add(listing["id"])
        for key in sb.INTAKE_COLS:
            assert key in listing, f"{listing['id']} missing {key}"
        assert set(listing["photo_metrics"]) == set(sb.PHOTO_FEATURE_COLS)
        assert set(listing["paw_flags"]) == set(sb.PAW_COMPOSITION_FLAGS)
        assert 0.0 <= listing["medicalNeed"] <= 1.0
        assert listing["intakeDays"] >= 0
        assert "http" not in json.dumps(listing).lower()
    assert sum(1 for listing in listings if sb.TextLeakScrubber().scrub(listing["Description"])[1]) >= 1


# --------------------------------------------------------------------------- #
# Repository hygiene
# --------------------------------------------------------------------------- #
SCANNED_SUFFIXES = {".py", ".js", ".mjs", ".html", ".css", ".json", ".sh"}
SECRET_PATTERNS = (
    r"KGAT_[A-Za-z0-9]{10,}",
    r"AIza[0-9A-Za-z_-]{20,}",
    r"sk-[A-Za-z0-9]{20,}",
    r"ghp_[A-Za-z0-9]{20,}",
)
SCRAPING_PATTERNS = (
    r"requests\.get\([^)\n]*petfinder\.my",
    r"urlopen\([^)\n]*petfinder\.my",
    r"fetch\([^)\n]*petfinder\.my",
    r"curl\s+[^\n]*petfinder\.my",
)


def _scanned_files() -> list[Path]:
    """Source files to scan, excluding this module (it names the patterns)."""
    files: list[Path] = []
    own_path = Path(__file__).resolve()
    for base in (SRC, WEB, ROOT / "tests"):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in SCANNED_SUFFIXES and path.resolve() != own_path:
                files.append(path)
    return files


def test_no_hardcoded_api_keys_or_scraping_calls():
    offenders: list[str] = []
    for path in _scanned_files():
        text = path.read_text(encoding="utf-8")
        for pattern in SECRET_PATTERNS + SCRAPING_PATTERNS:
            if re.search(pattern, text):
                offenders.append(f"{path.relative_to(ROOT)} :: {pattern}")
    assert offenders == [], f"security hygiene violations: {offenders}"


def test_no_stub_markers_anywhere_in_the_sources():
    offenders: list[str] = []
    for path in _scanned_files():
        text = path.read_text(encoding="utf-8")
        for marker in ("TODO", "FIXME", "XXX", "NotImplementedError", "PLACEHOLDER"):
            if marker in text:
                offenders.append(f"{path.relative_to(ROOT)} :: {marker}")
    assert offenders == [], f"stub markers found: {offenders}"


def test_repository_ships_license_readme_and_ignores_datasets():
    assert (ROOT / "LICENSE").is_file()
    assert "MIT License" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    readme = ROOT / "README.md"
    assert readme.is_file(), "README.md is required by verify.sh"
    content = readme.read_text(encoding="utf-8")
    assert "ShelterBoost" in content
    assert "verify.sh" in content
    assert "MIT" in content
    gitignore = ROOT / ".gitignore"
    if gitignore.is_file():
        assert "data/" in gitignore.read_text(encoding="utf-8")


def test_no_dataset_files_are_committed_into_the_repository():
    dataset_patterns = ("*.csv", "*.zip", "*.jpg", "*.jpeg", "*.png")
    for pattern in dataset_patterns:
        assert list(ROOT.glob(pattern)) == [], f"dataset artefact in repo root: {pattern}"
    for base in (SRC, WEB, ROOT / "tests"):
        for pattern in dataset_patterns:
            assert list(base.rglob(pattern)) == [], f"dataset artefact under {base.name}/: {pattern}"
