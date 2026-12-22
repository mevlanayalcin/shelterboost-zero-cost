#!/usr/bin/env python3
"""ShelterBoost Zero-Cost — zero-leakage dual-task pipeline for the
PetFinder.my Adoption Prediction + Pawpularity benchmarks.

The pipeline is deliberately self-contained and honest about leakage:

* ``RescuerID`` + near-duplicate photo ``pHash`` (Hamming <= 8) are unioned
  into connected components, and ``StratifiedGroupKFold`` is grouped on those
  components.  Every fold is audited twice: cluster ids must not overlap and
  every cross-fold ``pHash`` pair must be farther apart than 8 bits.
* Description text is scrubbed against a blocklist and an in-fold TF-IDF
  n-gram correlation filter removes tokens whose Pearson correlation with
  ``AdoptionSpeed`` exceeds 0.15.  The filter is fit strictly on the training
  folds, never on the held-out fold.
* Two feature sets are reported side by side: ``intake_only`` (no post-outcome
  columns) and ``full_offline`` (adds Quantity, Fee, VideoAmt, PhotoAmt).
* QWK cut-points are optimised with multi-start Nelder-Mead + Powell and
  evaluated with a strict nested OOF protocol (thresholds fit on the other
  four folds only).
* Two compact MLP students are distilled, exported to ONNX opset 17, then
  dynamically quantised to int8 for onnxruntime-web.

Usage::

    python src/shelterboost_pipeline.py --self-test
    python src/shelterboost_pipeline.py --data-dir /path/to/adoption \
        --pawpularity-dir /path/to/pawpularity
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import shutil
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
SEED = 42
N_SPLITS = 5
PHASH_HAMMING_THRESHOLD = 8
NGRAM_CORR_THRESHOLD = 0.15
SVD_COMPONENTS = 4
# The vision student may only ship to web/models/ once its int8 file clears
# parity against the fp32 graph AND its CV rank correlation clears this floor.
PAW_ONNX_MIN_SPEARMAN = 0.25

INTAKE_COLS: Tuple[str, ...] = (
    "Type",
    "Age",
    "Breed1",
    "Breed2",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "State",
)
FULL_EXTRA_COLS: Tuple[str, ...] = ("Quantity", "Fee", "VideoAmt", "PhotoAmt")
DERIVED_COLS: Tuple[str, ...] = ("age_log", "is_mixed_breed", "medical_score", "is_baby")
DESC_STAT_COLS: Tuple[str, ...] = (
    "desc_len_clean",
    "desc_word_count",
    "has_desc",
    "desc_leak_flagged",
)
PHOTO_FEATURE_COLS: Tuple[str, ...] = (
    "photo_brightness",
    "photo_contrast",
    "photo_sharpness",
    "photo_entropy",
    "photo_center_ratio",
    "photo_aspect_ratio",
)
SVD_FEATURE_PREFIX = "desc_svd_"
SVD_FEATURE_COLS: Tuple[str, ...] = tuple(f"{SVD_FEATURE_PREFIX}{i}" for i in range(SVD_COMPONENTS))
TEACHER_INTAKE_FEATURE_COLS: Tuple[str, ...] = (
    INTAKE_COLS + DERIVED_COLS + SVD_FEATURE_COLS + DESC_STAT_COLS + PHOTO_FEATURE_COLS
)

PAW_COMPOSITION_FLAGS: Tuple[str, ...] = (
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
)
PAW_FEATURE_COLS: Tuple[str, ...] = PAW_COMPOSITION_FLAGS + PHOTO_FEATURE_COLS

# Browser-computable student vector: intake + derived + description stats +
# the six Canvas-computable photo composition descriptors.  TF-IDF SVD dims are
# intentionally excluded because a static browser cannot fit a fold vocabulary.
STUDENT_FEATURE_COLS: Tuple[str, ...] = (
    INTAKE_COLS + DERIVED_COLS + DESC_STAT_COLS + PHOTO_FEATURE_COLS
)

LEAK_BLOCKLIST: Tuple[str, ...] = (
    "adopted",
    "reserved",
    "home found",
    "rehomed",
    "urgent",
    "fostered out",
    "already found",
    "found a home",
    "got a home",
    "no longer available",
)
_BLOCKLIST_RE = re.compile(
    r"\b(" + "|".join(re.escape(term) for term in sorted(LEAK_BLOCKLIST, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

FORBIDDEN_INTAKE_COLS: Tuple[str, ...] = ("Quantity", "Fee", "VideoAmt", "PhotoAmt")

# Canonical counterfactual tips mirrored by web/js/shelterboost-core.js.
COUNTERFACTUAL_TIPS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "brightness_low",
        "feature": "photo_brightness",
        "op": "lt",
        "value": 0.42,
        "title": "Brighten the hero photo",
        "detail": "Photos under 42% mean luminance lose detail on mobile screens. Shoot near a window or lift exposure ~+0.15 EV.",
        "est_delta_pawpularity": 4.5,
    },
    {
        "id": "brightness_high",
        "feature": "photo_brightness",
        "op": "gt",
        "value": 0.88,
        "title": "Recover blown-out highlights",
        "detail": "Highlights above 88% clip fur texture. Pull exposure down ~-0.2 EV so the face keeps detail.",
        "est_delta_pawpularity": 2.5,
    },
    {
        "id": "contrast_low",
        "feature": "photo_contrast",
        "op": "lt",
        "value": 0.16,
        "title": "Add tonal separation",
        "detail": "Flat lighting merges the pet with the background. Use side light or a gentle S-curve in post.",
        "est_delta_pawpularity": 3.2,
    },
    {
        "id": "sharpness_low",
        "feature": "photo_sharpness",
        "op": "lt",
        "value": 0.18,
        "title": "Sharpen the face",
        "detail": "Soft focus reads as an old listing. Focus on the eyes and keep shutter speed >= 1/250 s.",
        "est_delta_pawpularity": 4.0,
    },
    {
        "id": "center_low",
        "feature": "photo_center_ratio",
        "op": "lt",
        "value": 0.55,
        "title": "Center the pet in frame",
        "detail": "The subject is drifting toward the border. Crop so the face sits in the central third.",
        "est_delta_pawpularity": 2.8,
    },
    {
        "id": "entropy_low",
        "feature": "photo_entropy",
        "op": "lt",
        "value": 0.62,
        "title": "Introduce a calm, distinct background",
        "detail": "Very plain backgrounds flatten attention. A soft, uncluttered backdrop adds context without noise.",
        "est_delta_pawpularity": 2.0,
    },
    {
        "id": "score_low",
        "feature": "pawpularity",
        "op": "lt",
        "value": 45.0,
        "title": "Reshoot the cover photo",
        "detail": "Below 45/100 the listing thumbnail rarely earns a click. A single clean, eye-level portrait usually lifts attention most.",
        "est_delta_pawpularity": 6.0,
    },
)


# --------------------------------------------------------------------------- #
# Text leakage scrubber
# --------------------------------------------------------------------------- #
class TextLeakScrubber:
    """Blocklist scrubber + in-fold TF-IDF n-gram correlation filter."""

    def __init__(
        self,
        blocklist: Sequence[str] = LEAK_BLOCKLIST,
        corr_threshold: float = NGRAM_CORR_THRESHOLD,
        min_df: int = 3,
        max_features: int = 3000,
        n_svd: int = SVD_COMPONENTS,
        seed: int = SEED,
    ) -> None:
        self.blocklist = tuple(blocklist)
        self.corr_threshold = float(corr_threshold)
        self.min_df = int(min_df)
        self.max_features = int(max_features)
        self.n_svd = int(n_svd)
        self.seed = int(seed)
        self._regex = re.compile(
            r"\b(" + "|".join(re.escape(t) for t in sorted(self.blocklist, key=len, reverse=True)) + r")\b",
            re.IGNORECASE,
        )
        self.dropped_ngrams_: List[str] = []
        self.dropped_correlations_: Dict[str, float] = {}
        self.flagged_rows_: int = 0
        self.vectorizer_: Optional[TfidfVectorizer] = None
        self.svd_: Optional[TruncatedSVD] = None
        self.vocab_: Dict[str, int] = {}

    # -- blocklist ---------------------------------------------------------- #
    def scrub(self, text: Any) -> Tuple[str, bool]:
        if text is None:
            return "", False
        if isinstance(text, float) and math.isnan(text):
            return "", False
        raw = str(text)
        flagged = bool(self._regex.search(raw))
        cleaned = self._regex.sub(" ", raw)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned, flagged

    def scrub_series(self, texts: Iterable[Any]) -> Tuple[List[str], np.ndarray]:
        cleaned: List[str] = []
        flags: List[bool] = []
        for text in texts:
            value, flag = self.scrub(text)
            cleaned.append(value)
            flags.append(flag)
        return cleaned, np.asarray(flags, dtype=float)

    # -- in-fold fitting ---------------------------------------------------- #
    def fit(self, texts: Sequence[Any], y: Sequence[float]) -> "TextLeakScrubber":
        clean, flags = self.scrub_series(texts)
        self.flagged_rows_ = int(flags.sum())
        self.dropped_ngrams_ = []
        self.dropped_correlations_ = {}
        self.vocab_ = {}
        self.vectorizer_ = None
        self.svd_ = None

        y_arr = np.asarray(y, dtype=float).ravel()
        if len(clean) == 0 or np.nanstd(y_arr) == 0.0:
            return self

        try:
            tfidf = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=self.min_df,
                max_features=self.max_features,
                sublinear_tf=True,
                lowercase=True,
            )
            matrix = tfidf.fit_transform(clean)
        except ValueError:  # empty vocabulary (tiny fold)
            return self
        if matrix.shape[1] == 0:
            return self

        names = np.asarray(tfidf.get_feature_names_out(), dtype=object)
        n_rows = matrix.shape[0]
        y_centered = y_arr - y_arr.mean()
        y_norm = float(np.linalg.norm(y_centered))
        csc = matrix.tocsc()
        col_mean = np.asarray(csc.mean(axis=0)).ravel()
        cov = np.asarray(csc.T @ y_centered).ravel()
        sum_sq = np.asarray(csc.multiply(csc).sum(axis=0)).ravel()
        var = np.maximum(sum_sq - n_rows * col_mean**2, 0.0)
        denom = np.sqrt(var) * y_norm
        corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)

        keep_mask = np.abs(corr) <= self.corr_threshold
        drop_idx = np.where(~keep_mask)[0]
        self.dropped_ngrams_ = [str(names[i]) for i in drop_idx]
        self.dropped_correlations_ = {
            str(names[i]): float(corr[i])
            for i in drop_idx
        }
        # Keep at most max_features columns, ordered by tf-idf vocabulary index.
        keep_idx = np.where(keep_mask)[0][: self.max_features]
        if keep_idx.size == 0:
            return self
        self.vocab_ = {str(names[i]): int(new_idx) for new_idx, i in enumerate(keep_idx)}

        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            vocabulary=self.vocab_,
            sublinear_tf=True,
            lowercase=True,
        )
        reduced = vec.fit_transform(clean)
        self.vectorizer_ = vec
        n_components = int(min(self.n_svd, max(1, reduced.shape[1] - 1)))
        if reduced.shape[1] >= 2 and reduced.shape[0] >= 2:
            self.svd_ = TruncatedSVD(n_components=n_components, random_state=self.seed)
            self.svd_.fit(reduced)
        return self

    def transform(self, texts: Sequence[Any]) -> Tuple[np.ndarray, np.ndarray]:
        clean, flags = self.scrub_series(texts)
        n = len(clean)
        stats = np.zeros((n, len(DESC_STAT_COLS)), dtype=float)
        stats[:, 0] = np.asarray([len(t) for t in clean], dtype=float)
        stats[:, 1] = np.asarray([len(t.split()) for t in clean], dtype=float)
        stats[:, 2] = (stats[:, 1] > 0).astype(float)
        stats[:, 3] = flags
        svd = np.zeros((n, SVD_COMPONENTS), dtype=float)
        if self.vectorizer_ is not None and self.svd_ is not None and n:
            matrix = self.vectorizer_.transform(clean)
            projected = self.svd_.transform(matrix)
            svd[:, : projected.shape[1]] = projected
        return svd, stats

    def report(self) -> Dict[str, Any]:
        ordered = sorted(
            self.dropped_correlations_.items(), key=lambda kv: abs(kv[1]), reverse=True
        )
        return {
            "blocklist_terms": list(self.blocklist),
            "corr_threshold": self.corr_threshold,
            "flagged_rows": self.flagged_rows_,
            "dropped_ngram_count": len(self.dropped_ngrams_),
            "dropped_ngrams": [ng for ng, _ in ordered],
            "dropped_correlations": {ng: round(c, 4) for ng, c in ordered},
            "svd_components": int(self.svd_.n_components) if self.svd_ is not None else 0,
        }


# --------------------------------------------------------------------------- #
# pHash + union-find grouping
# --------------------------------------------------------------------------- #
class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def labels(self) -> np.ndarray:
        return np.asarray([self.find(i) for i in range(len(self.parent))], dtype=int)


def popcount64(value: int) -> int:
    return int(value).bit_count()


def hamming64(a: int, b: int) -> int:
    return popcount64(int(a) ^ int(b))


def _popcount16(value: int) -> int:
    return int(value).bit_count()


def _chunk_masks(max_bits: int = 2) -> List[int]:
    masks = [0]
    for b0 in range(16):
        masks.append(1 << b0)
    if max_bits >= 2:
        for b0 in range(16):
            for b1 in range(b0 + 1, 16):
                masks.append((1 << b0) | (1 << b1))
    return masks


_CHUNK_MASKS = _chunk_masks(2)


def phash_neighbor_pairs(
    hashes: Sequence[int], threshold: int = PHASH_HAMMING_THRESHOLD
) -> List[Tuple[int, int]]:
    """Enumerate near-duplicate pairs using 4x16-bit pigeonhole bucketing.

    For threshold t, at least one of the four 16-bit chunks differs by <=
    ceil(t/4) bits.  With t=8 every duplicate pair shares a chunk within two
    bit flips, so probing all masks of popcount <= 2 per chunk is exhaustive.
    """
    hashes = [int(h) & ((1 << 64) - 1) for h in hashes]
    n = len(hashes)
    max_chunk_bits = max(1, (threshold + 3) // 4)
    masks = _CHUNK_MASKS if max_chunk_bits >= 2 else [m for m in _CHUNK_MASKS if _popcount16(m) <= max_chunk_bits]
    buckets: List[Dict[int, List[int]]] = [dict() for _ in range(4)]
    for idx, value in enumerate(hashes):
        for chunk in range(4):
            key = (value >> (16 * chunk)) & 0xFFFF
            buckets[chunk].setdefault(key, []).append(idx)
    pairs: set[Tuple[int, int]] = set()
    for idx, value in enumerate(hashes):
        for chunk in range(4):
            key = (value >> (16 * chunk)) & 0xFFFF
            for mask in masks:
                candidates = buckets[chunk].get(key ^ mask)
                if not candidates:
                    continue
                for other in candidates:
                    if other <= idx:
                        continue
                    if hamming64(value, hashes[other]) <= threshold:
                        pairs.add((idx, other))
    return sorted(pairs)


def phash_duplicate_stats(
    hashes: Sequence[int], labels: np.ndarray, threshold: int = PHASH_HAMMING_THRESHOLD
) -> Dict[str, int]:
    """Sanity summary: duplicate pairs and how many span different clusters."""
    pairs = phash_neighbor_pairs(hashes, threshold)
    spanning = sum(1 for i, j in pairs if labels[i] != labels[j])
    return {"duplicate_pairs": len(pairs), "pairs_spanning_clusters": spanning}


def build_isolation_clusters(
    rescuer_ids: Sequence[Any],
    phash_ints: Sequence[int],
    threshold: int = PHASH_HAMMING_THRESHOLD,
) -> np.ndarray:
    """Union pets sharing a RescuerID OR a near-duplicate pHash (Hamming <= 8)."""
    n = len(rescuer_ids)
    uf = UnionFind(n)
    first_by_rescuer: Dict[Any, int] = {}
    for idx, rid in enumerate(rescuer_ids):
        key = str(rid)
        if key in first_by_rescuer:
            uf.union(first_by_rescuer[key], idx)
        else:
            first_by_rescuer[key] = idx
    for i, j in phash_neighbor_pairs(phash_ints, threshold):
        uf.union(i, j)
    return uf.labels()


def make_group_folds(
    y: Sequence[float],
    groups: Sequence[Any],
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    y_arr = np.asarray(y)
    groups_arr = np.asarray(groups)
    n_groups = len(np.unique(groups_arr))
    class_counts = np.bincount(y_arr.astype(int), minlength=5)
    non_empty = int((class_counts > 0).sum())
    effective = int(max(2, min(n_splits, n_groups, non_empty)))
    if effective < n_splits:
        print(
            f"[warn] reducing folds from {n_splits} to {effective} "
            f"(groups={n_groups}, occupied_classes={non_empty})",
            file=sys.stderr,
        )
    splitter = StratifiedGroupKFold(n_splits=effective, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in splitter.split(np.zeros(len(y_arr)), y_arr, groups_arr)]


def cross_fold_phash_pairs(
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    hashes: Sequence[int],
    threshold: int = PHASH_HAMMING_THRESHOLD,
    limit: int = 1,
) -> int:
    """Count (up to ``limit``) cross-fold pHash pairs within the Hamming radius.

    Uses the same 4x16-bit pigeonhole buckets as :func:`phash_neighbor_pairs`,
    so the audit stays linear-ish even for the 15k-row real dataset.
    """
    train_idx = np.asarray(train_idx, dtype=int)
    val_idx = np.asarray(val_idx, dtype=int)
    masks = _CHUNK_MASKS
    buckets: List[Dict[int, List[int]]] = [dict() for _ in range(4)]
    for idx in train_idx:
        value = int(hashes[idx])
        for chunk in range(4):
            key = (value >> (16 * chunk)) & 0xFFFF
            buckets[chunk].setdefault(key, []).append(int(idx))
    found = 0
    for idx in val_idx:
        value = int(hashes[idx])
        for chunk in range(4):
            key = (value >> (16 * chunk)) & 0xFFFF
            for mask in masks:
                for other in buckets[chunk].get(key ^ mask, ()):
                    if hamming64(value, int(hashes[other])) <= threshold:
                        found += 1
                        if found >= limit:
                            return found
    return found


def audit_group_isolation(
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    rescuer_ids: Sequence[Any],
    cluster_labels: Sequence[int],
    phash_ints: Sequence[int],
    threshold: int = PHASH_HAMMING_THRESHOLD,
) -> Dict[str, Any]:
    """Assert zero RescuerID and zero pHash-cluster leakage across folds."""
    rescuer_arr = np.asarray([str(r) for r in rescuer_ids], dtype=object)
    cluster_arr = np.asarray(cluster_labels)
    hashes = [int(h) for h in phash_ints]
    group_leak_folds = 0
    phash_leak_folds = 0
    phash_pair_leaks = 0
    per_fold: List[Dict[str, Any]] = []
    for fold_id, (train_idx, val_idx) in enumerate(folds):
        train_idx = np.asarray(train_idx, dtype=int)
        val_idx = np.asarray(val_idx, dtype=int)
        rescuer_overlap = len(set(rescuer_arr[train_idx]) & set(rescuer_arr[val_idx]))
        cluster_overlap = len(set(cluster_arr[train_idx].tolist()) & set(cluster_arr[val_idx].tolist()))
        cross_pairs = cross_fold_phash_pairs(train_idx, val_idx, hashes, threshold, limit=1)
        if rescuer_overlap:
            group_leak_folds += 1
        if cluster_overlap or cross_pairs:
            phash_leak_folds += 1
        phash_pair_leaks += cross_pairs
        per_fold.append(
            {
                "fold": fold_id,
                "train_rows": int(len(train_idx)),
                "val_rows": int(len(val_idx)),
                "rescuer_overlap": int(rescuer_overlap),
                "cluster_overlap": int(cluster_overlap),
                "cross_fold_phash_pairs": int(cross_pairs),
            }
        )
    return {
        "folds": len(folds),
        "hamming_threshold": threshold,
        "group_leak_folds": group_leak_folds,
        "phash_leak_folds": phash_leak_folds,
        "cross_fold_phash_pairs": phash_pair_leaks,
        "per_fold": per_fold,
    }


# --------------------------------------------------------------------------- #
# Rank aggregation of phash pairs by fold is intentionally fold-local.
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Image metrics + pHash extraction
# --------------------------------------------------------------------------- #
def _dct_matrix(n: int = 32) -> np.ndarray:
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    mat = np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    mat[0, :] *= math.sqrt(1.0 / n)
    mat[1:, :] *= math.sqrt(2.0 / n)
    return mat


_DCT32 = _dct_matrix(32)


def phash_from_gray64(gray: np.ndarray) -> int:
    """64-bit DCT perceptual hash from a 64x64 grayscale array (0..255)."""
    arr = np.asarray(gray, dtype=np.float64)
    if arr.shape != (64, 64):
        raise ValueError(f"expected 64x64 grayscale, got {arr.shape}")
    blocks = arr.reshape(32, 2, 32, 2).mean(axis=(1, 3))
    coeffs = _DCT32 @ blocks @ _DCT32.T
    low = coeffs[:8, :8]
    median = np.median(np.delete(low.flatten(), 0))
    bits = (low.flatten() > median).astype(np.uint8)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def phash_from_gray_np(gray: np.ndarray) -> int:
    """Pure-numpy fallback accepting any 2-D grayscale array (resized to 64x64)."""
    arr = np.asarray(gray, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.shape != (64, 64):
        from PIL import Image

        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").resize((64, 64))
        arr = np.asarray(img, dtype=np.float64)
    return phash_from_gray64(arr)


def phash_from_image(path: Path, prefer_imagehash: bool = True) -> Optional[int]:
    try:
        if prefer_imagehash and importlib.util.find_spec("imagehash") is not None:
            import imagehash  # type: ignore
            from PIL import Image

            with Image.open(path) as img:
                return int(str(imagehash.phash(img.convert("RGB"))), 16)
        from PIL import Image

        with Image.open(path) as img:
            arr = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float64)
        return phash_from_gray64(arr)
    except Exception:
        return None


def compute_image_metrics(path: Path) -> Optional[Dict[str, float]]:
    try:
        from PIL import Image

        with Image.open(path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
    except Exception:
        return None
    return image_metrics_from_rgb(rgb)


def image_metrics_from_rgb(rgb: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("expected HxWx3 RGB array")
    if arr.max() > 1.0:
        arr = arr / 255.0
    luminance = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    height, width = luminance.shape
    brightness = float(np.clip(luminance.mean(), 0.0, 1.0))
    contrast = float(np.clip(luminance.std(), 0.0, 1.0))

    padded = np.pad(luminance, 1, mode="edge")
    lap = (
        -4.0 * padded[1:-1, 1:-1]
        + padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
    )
    sharpness = float(np.clip(lap.var() * 100.0, 0.0, 1.0))

    hist, _ = np.histogram(luminance.ravel(), bins=256, range=(0.0, 1.0))
    prob = hist.astype(np.float64)
    prob = prob / max(1.0, prob.sum())
    entropy_raw = -np.sum(prob[prob > 0] * np.log2(prob[prob > 0]))
    entropy = float(np.clip(entropy_raw / 8.0, 0.0, 1.0))

    y0, y1 = int(height * 0.25), max(int(height * 0.75), int(height * 0.25) + 1)
    x0, x1 = int(width * 0.25), max(int(width * 0.75), int(width * 0.25) + 1)
    center = float(luminance[y0:y1, x0:x1].mean())
    border_mask = np.ones_like(luminance, dtype=bool)
    border_mask[y0:y1, x0:x1] = False
    border = float(luminance[border_mask].mean()) if border_mask.any() else center
    center_ratio = float(np.clip(center / max(1e-6, center + border), 0.0, 1.0))

    return {
        "photo_brightness": brightness,
        "photo_contrast": contrast,
        "photo_sharpness": sharpness,
        "photo_entropy": entropy,
        "photo_center_ratio": center_ratio,
        "photo_aspect_ratio": float(width) / float(max(1, height)),
    }


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def _numeric(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(dtype=float)


def build_intake_base(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in INTAKE_COLS:
        out[col] = _numeric(df, col)
    age = out["Age"].to_numpy(dtype=float)
    out["age_log"] = np.log1p(np.clip(age, 0.0, None))
    out["is_mixed_breed"] = (out["Breed2"].to_numpy(dtype=float) > 0).astype(float)
    medical = (
        (out["Vaccinated"].to_numpy(dtype=float) == 1).astype(float)
        + (out["Dewormed"].to_numpy(dtype=float) == 1).astype(float)
        + (out["Sterilized"].to_numpy(dtype=float) == 1).astype(float)
        + (out["Health"].to_numpy(dtype=float) == 1).astype(float)
    ) / 4.0
    out["medical_score"] = medical
    out["is_baby"] = (out["MaturitySize"].to_numpy(dtype=float) == 1).astype(float)
    for col in PHOTO_FEATURE_COLS:
        out[col] = _numeric(df, col)
    return out


def intake_feature_names() -> List[str]:
    return list(TEACHER_INTAKE_FEATURE_COLS)


def full_feature_names() -> List[str]:
    return intake_feature_names() + list(FULL_EXTRA_COLS)


def student_feature_names() -> List[str]:
    return list(STUDENT_FEATURE_COLS)


def assemble_matrix(
    base: pd.DataFrame,
    rows: np.ndarray,
    stats: np.ndarray,
    svd: np.ndarray,
    extra: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    blocks = [
        base.iloc[rows][list(INTAKE_COLS + DERIVED_COLS)].to_numpy(dtype=np.float32),
        svd.astype(np.float32),
        stats.astype(np.float32),
        base.iloc[rows][list(PHOTO_FEATURE_COLS)].to_numpy(dtype=np.float32),
    ]
    if extra is not None:
        blocks.append(extra.iloc[rows].to_numpy(dtype=np.float32))
    matrix = np.hstack(blocks)
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def student_matrix(base: pd.DataFrame, rows: Optional[np.ndarray] = None) -> np.ndarray:
    frame = base if rows is None else base.iloc[rows]
    matrix = frame[list(STUDENT_FEATURE_COLS)].to_numpy(dtype=np.float32)
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Model families
# --------------------------------------------------------------------------- #
@dataclass
class Family:
    name: str
    regressor: Any
    classifier: Optional[Any] = None
    fell_back: bool = False
    regression_metric: Optional[float] = None


def _have(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def build_families(seed: int = SEED) -> List[Family]:
    families: List[Family] = []
    if _have("lightgbm"):
        import lightgbm as lgb

        families.append(
            Family(
                name="lightgbm",
                regressor=lgb.LGBMRegressor(
                    n_estimators=180,
                    learning_rate=0.06,
                    num_leaves=31,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=seed,
                    n_jobs=4,
                    verbose=-1,
                ),
                classifier=lgb.LGBMClassifier(
                    n_estimators=180,
                    learning_rate=0.06,
                    num_leaves=31,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="multiclass",
                    num_class=5,
                    random_state=seed,
                    n_jobs=4,
                    verbose=-1,
                ),
            )
        )
    if _have("xgboost"):
        import xgboost as xgb

        families.append(
            Family(
                name="xgboost",
                regressor=xgb.XGBRegressor(
                    n_estimators=180,
                    max_depth=4,
                    learning_rate=0.07,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    tree_method="hist",
                    random_state=seed,
                    n_jobs=4,
                    verbosity=0,
                ),
                classifier=xgb.XGBClassifier(
                    n_estimators=180,
                    max_depth=4,
                    learning_rate=0.07,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    tree_method="hist",
                    objective="multi:softprob",
                    num_class=5,
                    random_state=seed,
                    n_jobs=4,
                    verbosity=0,
                ),
            )
        )
    if _have("catboost"):
        import catboost as cb

        families.append(
            Family(
                name="catboost",
                regressor=cb.CatBoostRegressor(
                    iterations=220,
                    depth=4,
                    learning_rate=0.07,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=4,
                    random_seed=seed,
                ),
            )
        )
    families.append(
        Family(
            name="ridge",
            regressor=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=1.0, random_state=seed)),
                ]
            ),
        )
    )
    return families


def _expected_ordinal(proba: np.ndarray) -> np.ndarray:
    return proba @ np.arange(5, dtype=float)


def fit_families(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Fit every family on the training fold; return blended predictions."""
    scores: List[np.ndarray] = []
    probas: List[np.ndarray] = []
    family_report: List[Dict[str, Any]] = []
    for family in build_families(seed):
        try:
            family.regressor.fit(X_train, y_train)
            reg_pred = np.asarray(family.regressor.predict(X_valid), dtype=float).ravel()
            clf_pred = None
            proba = None
            if family.classifier is not None:
                family.classifier.fit(X_train, y_train.astype(int))
                proba = np.asarray(family.classifier.predict_proba(X_valid), dtype=float)
                if proba.shape[1] != 5:
                    full = np.zeros((proba.shape[0], 5))
                    for col, cls in enumerate(np.asarray(family.classifier.classes_, dtype=int)):
                        full[:, cls] = proba[:, col]
                    proba = full
                clf_pred = _expected_ordinal(proba)
            if clf_pred is not None:
                score = 0.5 * reg_pred + 0.5 * clf_pred
                probas.append(proba)
            else:
                score = reg_pred
            scores.append(score)
            family_report.append(
                {
                    "name": family.name,
                    "has_classifier": family.classifier is not None,
                    "fell_back": family.fell_back,
                    "regression_mae": round(float(mean_absolute_error(y_train, family.regressor.predict(X_train))), 4),
                }
            )
        except Exception as exc:  # CatBoost runtime failure -> honest fallback
            fallback = HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.07, max_leaf_nodes=31, random_state=seed
            )
            fallback.fit(X_train, y_train)
            reg_pred = np.asarray(fallback.predict(X_valid), dtype=float).ravel()
            scores.append(reg_pred)
            family_report.append(
                {
                    "name": family.name,
                    "has_classifier": False,
                    "fell_back": True,
                    "fallback": "HistGradientBoostingRegressor",
                    "error": type(exc).__name__,
                }
            )
    if not scores:
        fallback = HistGradientBoostingRegressor(max_iter=150, random_state=seed)
        fallback.fit(X_train, y_train)
        return {
            "cont": np.asarray(fallback.predict(X_valid), dtype=float).ravel(),
            "proba": np.zeros((len(X_valid), 5)),
            "argmax": np.clip(np.rint(fallback.predict(X_valid)), 0, 4).astype(int),
            "families": family_report,
        }
    cont = np.clip(np.mean(np.vstack(scores), axis=0), 0.0, 4.0)
    if probas:
        proba = np.mean(np.vstack([p[None, :, :] for p in probas]), axis=0)
        argmax = proba.argmax(axis=1)
    else:
        proba = np.zeros((len(X_valid), 5))
        argmax = np.clip(np.rint(cont), 0, 4).astype(int)
    return {"cont": cont, "proba": proba, "argmax": argmax, "families": family_report}


# --------------------------------------------------------------------------- #
# QWK threshold optimisation + calibration
# --------------------------------------------------------------------------- #
def apply_thresholds(pred: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    cuts = np.sort(np.asarray(thresholds, dtype=float))
    return np.clip(np.digitize(np.asarray(pred, dtype=float), cuts), 0, 4).astype(int)


def qwk_score(y_true: Sequence[float], y_pred: Sequence[int]) -> float:
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    if len(y_t) == 0:
        return 0.0
    return float(cohen_kappa_score(y_t, y_p, weights="quadratic"))


def fit_qwk_thresholds(
    y_true: Sequence[float],
    pred: Sequence[float],
    n_starts: int = 3,
    seed: int = SEED,
) -> np.ndarray:
    """Multi-start Nelder-Mead + Powell optimisation of 4 sorted cut-points."""
    y_arr = np.asarray(y_true, dtype=float).ravel()
    p_arr = np.asarray(pred, dtype=float).ravel()
    if len(y_arr) < 8:
        return np.array([0.5, 1.5, 2.5, 3.5])

    def objective(cuts: np.ndarray) -> float:
        cuts = np.sort(np.asarray(cuts, dtype=float))
        return -cohen_kappa_score(y_arr, apply_thresholds(p_arr, cuts), weights="quadratic")

    quantiles = np.quantile(p_arr, [0.2, 0.4, 0.6, 0.8])
    starts = [
        np.array([0.5, 1.5, 2.5, 3.5]),
        np.array(quantiles, dtype=float),
        np.array([0.9, 1.9, 2.9, 3.9]),
    ][: max(1, n_starts)]
    best_cuts = np.sort(starts[0])
    best_obj = objective(best_cuts)
    for start in starts:
        try:
            res_nm = minimize(
                objective,
                np.asarray(start, dtype=float),
                method="Nelder-Mead",
                options={"maxiter": 320, "xatol": 1e-3, "fatol": 1e-4},
            )
        except Exception:
            continue
        candidate = np.sort(np.clip(res_nm.x, -1.0, 5.0))
        cand_obj = objective(candidate)
        if cand_obj < best_obj:
            best_cuts, best_obj = candidate, cand_obj
        try:
            res_pw = minimize(
                objective,
                candidate,
                method="Powell",
                bounds=[(-1.0, 5.0)] * 4,
                options={"maxiter": 200, "xtol": 1e-3, "ftol": 1e-4},
            )
            candidate2 = np.sort(np.clip(res_pw.x, -1.0, 5.0))
            cand_obj2 = objective(candidate2)
            if cand_obj2 < best_obj:
                best_cuts, best_obj = candidate2, cand_obj2
        except Exception:
            continue
    return np.sort(np.clip(best_cuts, -1.0, 5.0))


def nested_oof_threshold_evaluation(
    y_true: Sequence[float],
    pred: Sequence[float],
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    n_starts: int = 3,
    return_details: bool = False,
) -> Any:
    """Fit cut-points on non-held-out folds only, then score the held-out fold."""
    y_arr = np.asarray(y_true, dtype=float).ravel()
    p_arr = np.asarray(pred, dtype=float).ravel()
    nested = np.zeros(len(y_arr), dtype=int)
    details: List[Dict[str, Any]] = []
    all_train = np.arange(len(y_arr))
    for fold_id, (train_idx, val_idx) in enumerate(folds):
        train_idx = np.asarray(train_idx, dtype=int)
        val_idx = np.asarray(val_idx, dtype=int)
        # Nested guard: threshold fitting must never see held-out rows.
        fit_idx = np.setdiff1d(all_train, val_idx, assume_unique=False)
        if not np.array_equal(np.sort(fit_idx), np.sort(train_idx)):
            raise AssertionError("nested threshold fitting set does not equal non-held-out folds")
        cuts = fit_qwk_thresholds(y_arr[fit_idx], p_arr[fit_idx], n_starts=n_starts)
        nested[val_idx] = apply_thresholds(p_arr[val_idx], cuts)
        details.append(
            {
                "fold": fold_id,
                "threshold_fit_rows": int(len(fit_idx)),
                "held_out_rows": int(len(val_idx)),
                "thresholds": [round(float(c), 4) for c in cuts],
            }
        )
    score = qwk_score(y_arr, nested)
    if return_details:
        return score, nested, details
    return score, nested


def _logit(prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_sigmoid_calibration(
    scores: Sequence[float], y_binary: Sequence[float], logit_input: bool = True
) -> Tuple[float, float]:
    """Platt scaling: p = sigmoid(a * logit(score) + b) fitted by NLL."""
    s = np.asarray(scores, dtype=float).ravel()
    if logit_input:
        s = _logit(s)
    y = np.asarray(y_binary, dtype=float).ravel()

    def nll(params: np.ndarray) -> float:
        a, b = params
        z = np.clip(a * s + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    try:
        res = minimize(nll, np.array([1.0, 0.0]), method="Nelder-Mead", options={"maxiter": 500})
        a, b = (float(res.x[0]), float(res.x[1]))
        if not np.isfinite(a) or not np.isfinite(b):
            return 1.0, 0.0
        return a, b
    except Exception:
        return 1.0, 0.0


def apply_sigmoid_calibration(
    scores: Sequence[float], a: float, b: float, logit_input: bool = True
) -> np.ndarray:
    s = np.asarray(scores, dtype=float).ravel()
    if logit_input:
        s = _logit(s)
    z = np.clip(a * s + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_raw_linear_sigmoid(scores: Sequence[float], y_binary: Sequence[float]) -> Tuple[float, float]:
    """Fit p = sigmoid(a * score + b) on raw continuous scores (JS fallback)."""
    return fit_sigmoid_calibration(scores, y_binary, logit_input=False)


def raw_linear_ridge(
    X: np.ndarray, target: Sequence[float], alpha: float = 1.0, seed: int = SEED
) -> Dict[str, Any]:
    """Ridge in raw feature space (coefs directly usable from JavaScript)."""
    y = np.asarray(target, dtype=float).ravel()
    model = Ridge(alpha=alpha, random_state=seed)
    model.fit(np.asarray(X, dtype=np.float64), y)
    return {
        "coef": [float(c) for c in np.ravel(model.coef_)],
        "intercept": float(model.intercept_),
    }


def raw_linear_logistic(
    X: np.ndarray, y_binary: Sequence[float], seed: int = SEED
) -> Dict[str, Any]:
    y = np.asarray(y_binary, dtype=int).ravel()
    if len(np.unique(y)) < 2:
        return {"coef": [0.0] * X.shape[1], "intercept": 0.0}
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(np.asarray(X, dtype=np.float64), y)
    return {
        "coef": [float(c) for c in np.ravel(model.coef_)],
        "intercept": float(np.ravel(model.intercept_)[0]),
    }


# --------------------------------------------------------------------------- #
# Fold evaluation for one feature set
# --------------------------------------------------------------------------- #
def evaluate_feature_set(
    df: pd.DataFrame,
    base: pd.DataFrame,
    y: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    tag: str,
    with_full_extra: bool,
    seed: int = SEED,
) -> Dict[str, Any]:
    n = len(df)
    oof_cont = np.zeros(n, dtype=float)
    oof_proba = np.zeros((n, 5), dtype=float)
    oof_argmax = np.zeros(n, dtype=int)
    extra = df[list(FULL_EXTRA_COLS)].apply(pd.to_numeric, errors="coerce").fillna(0.0) if with_full_extra else None
    family_reports: List[Dict[str, Any]] = []
    dropped_counter: Counter = Counter()
    dropped_corr: Dict[str, float] = {}
    fold_svd_dims: List[int] = []
    descriptions = df["Description"].tolist() if "Description" in df.columns else [""] * n

    for train_idx, val_idx in folds:
        scrubber = TextLeakScrubber(seed=seed)
        scrubber.fit([descriptions[i] for i in train_idx], y[train_idx])
        svd_tr, stats_tr = scrubber.transform([descriptions[i] for i in train_idx])
        svd_va, stats_va = scrubber.transform([descriptions[i] for i in val_idx])
        X_train = assemble_matrix(base, train_idx, stats_tr, svd_tr, extra)
        X_valid = assemble_matrix(base, val_idx, stats_va, svd_va, extra)
        result = fit_families(X_train, y[train_idx], X_valid, seed=seed)
        oof_cont[val_idx] = np.clip(result["cont"], 0.0, 4.0)
        oof_proba[val_idx] = result["proba"]
        oof_argmax[val_idx] = result["argmax"]
        family_reports.extend(result["families"])
        dropped_counter.update(scrubber.dropped_ngrams_)
        for ngram, corr in scrubber.dropped_correlations_.items():
            dropped_corr[ngram] = corr
        fold_svd_dims.append(int(scrubber.svd_.n_components) if scrubber.svd_ is not None else 0)

    flagged_rows = 0
    for text in descriptions:
        _, flag = TextLeakScrubber().scrub(text)
        flagged_rows += int(flag)

    rounded = np.clip(np.rint(oof_cont), 0, 4).astype(int)
    qwk_rounded = qwk_score(y, rounded)
    qwk_argmax = qwk_score(y, oof_argmax)
    cuts = fit_qwk_thresholds(y, oof_cont, seed=seed)
    qwk_oof_opt = qwk_score(y, apply_thresholds(oof_cont, cuts))
    qwk_nested, nested_pred, nested_details = nested_oof_threshold_evaluation(
        y, oof_cont, folds, return_details=True
    )

    wait_prob = oof_proba[:, 4] if oof_proba.any() else 1.0 / (1.0 + np.exp(-(oof_cont - 3.0)))
    y_binary = (y.astype(int) == 4).astype(int)
    try:
        auc = float(roc_auc_score(y_binary, wait_prob)) if len(np.unique(y_binary)) > 1 else 0.5
    except ValueError:
        auc = 0.5
    try:
        pr_auc = float(average_precision_score(y_binary, wait_prob)) if len(np.unique(y_binary)) > 1 else 0.0
    except ValueError:
        pr_auc = 0.0
    brier_raw = float(np.mean((wait_prob - y_binary) ** 2))
    platt_a, platt_b = fit_sigmoid_calibration(wait_prob, y_binary)
    calibrated = apply_sigmoid_calibration(wait_prob, platt_a, platt_b)
    brier_calibrated = float(np.mean((calibrated - y_binary) ** 2))

    oof_mae = float(mean_absolute_error(y, oof_cont))
    oof_rmse = float(math.sqrt(mean_squared_error(y, oof_cont)))

    text_report = {
        "blocklist_terms": list(LEAK_BLOCKLIST),
        "corr_threshold": NGRAM_CORR_THRESHOLD,
        "flagged_rows": int(flagged_rows),
        "flagged_row_fraction": round(float(flagged_rows) / max(1, n), 4),
        "dropped_ngram_total": int(sum(dropped_counter.values())),
        "top_dropped_ngrams": [
            {"ngram": ng, "folds": int(cnt)} for ng, cnt in dropped_counter.most_common(25)
        ],
        "dropped_correlations": {
            ng: round(float(corr), 4)
            for ng, corr in sorted(dropped_corr.items(), key=lambda kv: abs(kv[1]), reverse=True)[:25]
        },
        "svd_dims_per_fold": fold_svd_dims,
    }

    return {
        "tag": tag,
        "n_rows": int(n),
        "n_features": int(len(intake_feature_names()) if not with_full_extra else len(full_feature_names())),
        "feature_names": intake_feature_names() if not with_full_extra else full_feature_names(),
        "excluded_post_outcome": list(FORBIDDEN_INTAKE_COLS) if not with_full_extra else [],
        "oof_cont": oof_cont,
        "oof_proba": oof_proba,
        "oof_argmax": oof_argmax,
        "oof_nested_pred": nested_pred,
        "thresholds": [float(c) for c in cuts],
        "nested_threshold_details": nested_details,
        "qwk_rounded_raw": qwk_rounded,
        "qwk_argmax_raw": qwk_argmax,
        "qwk_oof_optimized": qwk_oof_opt,
        "qwk_nested_oof": float(qwk_nested),
        "auc_wait_gt_30d": auc,
        "pr_auc_wait_gt_30d": pr_auc,
        "brier_raw": brier_raw,
        "brier_platt_calibrated": brier_calibrated,
        "platt": {"a": platt_a, "b": platt_b},
        "oof_mae": oof_mae,
        "oof_rmse": oof_rmse,
        "families": family_reports,
        "text_leak_report": text_report,
    }


# --------------------------------------------------------------------------- #
# Pawpularity regression
# --------------------------------------------------------------------------- #
def run_pawpularity_cv(
    df: pd.DataFrame,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> Dict[str, Any]:
    missing = [c for c in PAW_FEATURE_COLS if c not in df.columns]
    frame = df.copy()
    for col in missing:
        frame[col] = 0
    X = frame[list(PAW_FEATURE_COLS)].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = pd.to_numeric(frame["Pawpularity"], errors="coerce").fillna(50.0).to_numpy(dtype=float)
    y = np.clip(y, 1.0, 100.0)
    n = len(y)
    effective = int(max(2, min(n_splits, n)))
    folds = list(KFold(n_splits=effective, shuffle=True, random_state=seed).split(X))
    oof = np.zeros(n, dtype=float)
    family_oof: Dict[str, np.ndarray] = {"ridge": np.zeros(n), "lightgbm": np.zeros(n), "hist_gbr": np.zeros(n)}
    for train_idx, val_idx in folds:
        preds: List[np.ndarray] = []
        ridge = Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=seed))]
        )
        ridge.fit(X[train_idx], y[train_idx])
        p_ridge = np.asarray(ridge.predict(X[val_idx]), dtype=float)
        family_oof["ridge"][val_idx] = p_ridge
        preds.append(p_ridge)
        if _have("lightgbm"):
            import lightgbm as lgb

            model = lgb.LGBMRegressor(
                n_estimators=180,
                learning_rate=0.06,
                num_leaves=31,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=seed,
                n_jobs=4,
                verbose=-1,
            )
            model.fit(X[train_idx], y[train_idx])
            p_lgb = np.asarray(model.predict(X[val_idx]), dtype=float)
            family_oof["lightgbm"][val_idx] = p_lgb
            preds.append(p_lgb)
        hist = HistGradientBoostingRegressor(max_iter=160, learning_rate=0.07, random_state=seed)
        hist.fit(X[train_idx], y[train_idx])
        p_hist = np.asarray(hist.predict(X[val_idx]), dtype=float)
        family_oof["hist_gbr"][val_idx] = p_hist
        preds.append(p_hist)
        oof[val_idx] = np.clip(np.mean(np.vstack(preds), axis=0), 1.0, 100.0)

    def metrics_of(values: np.ndarray) -> Dict[str, float]:
        clipped = np.clip(values, 1.0, 100.0)
        rho = float(stats.spearmanr(y, clipped).correlation) if np.std(clipped) > 0 else 0.0
        if not math.isfinite(rho):
            rho = 0.0
        return {
            "rmse": float(math.sqrt(mean_squared_error(y, clipped))),
            "mae": float(mean_absolute_error(y, clipped)),
            "spearman": rho,
        }

    return {
        "n_rows": int(n),
        "n_folds": int(effective),
        "features": list(PAW_FEATURE_COLS),
        "target_range": [1.0, 100.0],
        "oof": oof,
        "oof_y": y,
        "blend": metrics_of(oof),
        "families": {name: metrics_of(values) for name, values in family_oof.items() if values.any()},
    }


# --------------------------------------------------------------------------- #
# Distillation + ONNX export
# --------------------------------------------------------------------------- #
def train_student(
    X: np.ndarray,
    target: Sequence[float],
    seed: int = SEED,
    hidden: Tuple[int, ...] = (48, 24),
    max_iter: int = 600,
) -> Pipeline:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=hidden,
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    learning_rate_init=0.01,
                    max_iter=max_iter,
                    random_state=seed,
                    early_stopping=True,
                    validation_fraction=0.12,
                    n_iter_no_change=25,
                    tol=1e-4,
                ),
            ),
        ]
    )
    pipe.fit(np.asarray(X, dtype=np.float64), np.asarray(target, dtype=np.float64).ravel())
    return pipe


def export_int8_student(
    pipe: Pipeline,
    n_features: int,
    fp32_path: Path,
    int8_path: Path,
) -> Dict[str, Any]:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    onnx_model = convert_sklearn(
        pipe,
        name=int8_path.stem,
        initial_types=[("float_input", FloatTensorType([None, int(n_features)]))],
        target_opset=17,
    )
    onnx.checker.check_model(onnx_model)
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(onnx_model, str(fp32_path))
    # Per-channel QInt8 weights with the 7-bit activation range: on this MLP
    # that keeps fp32 parity inside 0.05 absolute (adoption) and >= 0.99
    # Spearman (pawpularity), where plain per-tensor quantisation drifts.
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
    )
    onnx.checker.check_model(str(int8_path))
    return {
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "fp32_bytes": int(fp32_path.stat().st_size),
        "int8_bytes": int(int8_path.stat().st_size),
    }


def verify_onnx_parity(
    fp32_path: Path,
    int8_path: Path,
    sample: np.ndarray,
    seed: int = SEED,
) -> Dict[str, Any]:
    import onnxruntime as ort

    def run(path: Path) -> np.ndarray:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        outputs = []
        for row in np.asarray(sample, dtype=np.float32):
            result = session.run(None, {input_name: row.reshape(1, -1)})
            outputs.append(np.asarray(result[0], dtype=float).ravel()[0])
        return np.asarray(outputs, dtype=float)

    fp32 = run(fp32_path)
    int8 = run(int8_path)
    max_abs_diff = float(np.max(np.abs(fp32 - int8)))
    if np.std(fp32) > 0 and np.std(int8) > 0:
        spearman = float(stats.spearmanr(fp32, int8).correlation)
    else:
        spearman = 1.0
    return {
        "max_abs_diff": max_abs_diff,
        "spearman": spearman,
        "parity_ok": bool(max_abs_diff < 0.05 or spearman >= 0.99),
        "n_samples": int(len(fp32)),
    }


def predict_student(pipe: Pipeline, X: np.ndarray) -> np.ndarray:
    return np.asarray(pipe.predict(np.asarray(X, dtype=np.float64)), dtype=float).ravel()


def pawpularity_onnx_gate(
    parity: Optional[Dict[str, Any]],
    cv_spearman: float,
) -> Dict[str, Any]:
    """Decide whether the int8 Pawpularity vision student may ship to the web app.

    A signal-less student (uncalibrated int8 graph or a CV rank correlation at
    chance level) must never reach ``web/models/``: the static app either ships
    an honest vision head or falls back to its browser-side composition
    heuristic. Both conditions are required.
    """
    parity_ok = bool(parity is not None and parity.get("parity_ok") is True)
    try:
        spearman = float(cv_spearman)
    except (TypeError, ValueError):
        spearman = 0.0
    if not math.isfinite(spearman):
        spearman = 0.0
    enabled = bool(parity_ok and spearman >= PAW_ONNX_MIN_SPEARMAN)
    if enabled:
        reason = "int8 parity cleared and CV Spearman above the shipping floor"
    else:
        reasons = []
        if not parity_ok:
            reasons.append("int8 parity not cleared")
        if spearman < PAW_ONNX_MIN_SPEARMAN:
            reasons.append(f"CV Spearman {spearman:.4f} < {PAW_ONNX_MIN_SPEARMAN:.2f}")
        reason = "; ".join(reasons) or "gate closed"
    return {
        "enabled": enabled,
        "parity_ok": parity_ok,
        "cv_spearman": spearman,
        "min_cv_spearman": PAW_ONNX_MIN_SPEARMAN,
        "reason": reason,
    }


# --------------------------------------------------------------------------- #
# Cost model (mirrored in web/js/shelterboost-core.js)
# --------------------------------------------------------------------------- #
def compute_cost_model(active_users: int = 1000, avg_donation_usd: float = 18.0, conversion_rate: float = 0.06) -> Dict[str, Any]:
    users = max(0, int(active_users))
    donations = max(0.0, float(avg_donation_usd))
    conversion = min(1.0, max(0.0, float(conversion_rate)))
    donors = users * conversion
    funds_raised = donors * donations
    # Static hosting stays free on GitHub Pages / Cloudflare Pages until the
    # 100K-MAU tier, where a paid plan is modelled at $0.45/month.
    cdn_tiers = 0.0 if users < 100_000 else 0.45
    monthly_cost = cdn_tiers
    inference_cost_per_1k = 0.0
    db_cost_per_1k = 0.0
    cost_per_1k_users = round((monthly_cost / max(1, users)) * 1000.0, 6)
    return {
        "activeUsers": users,
        "donors": round(donors, 3),
        "avgDonationUsd": donations,
        "conversionRate": conversion,
        "inferenceCostPer1k": 0.0,
        "dbCostPer1k": db_cost_per_1k,
        "cdnMonthlyUsd": cdn_tiers,
        "monthlyHostingCostUsd": round(monthly_cost, 4),
        "costPer1kUsersUsd": cost_per_1k_users,
        "fundsRaisedUsd": round(funds_raised, 2),
        "netMarginUsd": round(funds_raised - monthly_cost, 2),
        "gpuInferenceUsd": 0.0,
        "apiKeyRequired": False,
        "inferenceCostPer1kUsers": inference_cost_per_1k,
    }


# --------------------------------------------------------------------------- #
# Synthetic self-test data (deterministic Kaggle-shaped schemas)
# --------------------------------------------------------------------------- #
def _flip_bits(value: int, indices: Iterable[int]) -> int:
    out = int(value)
    for bit in indices:
        out ^= 1 << int(bit)
    return out


def make_synthetic_adoption(
    n_rows: int = 1200,
    n_rescuers: int = 90,
    seed: int = SEED,
    leak_token: str = "kaggleleak",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    desc_words = [
        "friendly", "playful", "calm", "curious", "gentle", "litter", "trained",
        "vacinated", "healthy", "small", "medium", "large", "indoor", "outdoor",
        "social", "shy", "sweet", "affectionate", "energetic", "quiet",
    ]
    rescuer_ids = np.asarray([f"R{1000 + i}" for i in range(n_rescuers)], dtype=object)
    rescuer_effect = rng.normal(0.0, 0.7, size=n_rescuers)

    # Photo groups first, then rescuers: most groups belong to one rescuer,
    # a few intentionally span two rescuers so the pHash branch is exercised
    # without collapsing every pet into one giant connected component.
    n_groups = max(2, int(math.ceil(n_rows / 7.0)))
    group_of_row = np.minimum(np.arange(n_rows) // 7, n_groups - 1)
    rescuer_idx = (group_of_row % n_rescuers).astype(int)
    for group_id in range(n_groups):
        members = np.where(group_of_row == group_id)[0]
        if members.size and rng.random() < 0.10:
            member = int(rng.choice(members))
            shift = 1 + int(rng.integers(0, max(1, n_rescuers - 1)))
            rescuer_idx[member] = (int(rescuer_idx[member]) + shift) % n_rescuers

    Type = rng.integers(1, 3, size=n_rows)
    Age = rng.integers(1, 121, size=n_rows)
    Breed1 = rng.integers(1, 40, size=n_rows)
    Breed2 = np.where(rng.random(n_rows) < 0.25, rng.integers(1, 40, size=n_rows), 0)
    Gender = rng.integers(1, 4, size=n_rows)
    Color1 = rng.integers(1, 8, size=n_rows)
    Color2 = rng.integers(0, 8, size=n_rows)
    Color3 = np.where(rng.random(n_rows) < 0.3, rng.integers(0, 8, size=n_rows), 0)
    MaturitySize = rng.integers(1, 5, size=n_rows)
    FurLength = rng.integers(1, 4, size=n_rows)
    Vaccinated = rng.choice([1, 2, 3], size=n_rows, p=[0.65, 0.25, 0.10])
    Dewormed = rng.choice([1, 2, 3], size=n_rows, p=[0.62, 0.28, 0.10])
    Sterilized = rng.choice([1, 2, 3], size=n_rows, p=[0.55, 0.30, 0.15])
    Health = rng.choice([1, 2, 3], size=n_rows, p=[0.75, 0.18, 0.07])
    State = rng.integers(1, 16, size=n_rows)
    Quantity = rng.integers(1, 10, size=n_rows)
    Fee = rng.choice([0, 50, 100, 150, 200], size=n_rows, p=[0.55, 0.15, 0.15, 0.10, 0.05])
    VideoAmt = rng.integers(0, 3, size=n_rows)
    PhotoAmt = rng.integers(1, 9, size=n_rows)

    medical = (
        (Vaccinated == 1).astype(float)
        + (Dewormed == 1).astype(float)
        + (Sterilized == 1).astype(float)
        + (Health == 1).astype(float)
    ) / 4.0

    risk = (
        1.55
        + 0.85 * rescuer_effect[rescuer_idx]
        + 0.012 * (Age - 30)
        - 0.45 * (Vaccinated == 1)
        - 0.35 * (Dewormed == 1)
        - 0.45 * (Sterilized == 1)
        + 0.75 * (Health != 1)
        + 0.30 * (Type == 2)
        + 0.22 * (FurLength == 2)
        + 0.30 * (MaturitySize >= 3)
        + 0.0009 * Fee
        - 0.10 * np.minimum(PhotoAmt, 5)
        - 0.20 * medical
    )
    score = risk + rng.normal(0.0, 0.85, size=n_rows)
    cuts = np.quantile(score, [0.2, 0.4, 0.6, 0.8])
    AdoptionSpeed = np.digitize(score, cuts).astype(int)

    # Descriptions: natural vocabulary + blocklist terms + an injected n-gram
    # whose presence correlates strongly with fast adoption.
    descriptions: List[str] = []
    for i in range(n_rows):
        words = list(rng.choice(desc_words, size=int(rng.integers(6, 18)), replace=True))
        if rng.random() < 0.85:
            words += [leak_token] * int(rng.integers(2, 5))
        if AdoptionSpeed[i] <= 1 and rng.random() < 0.75:
            words += [leak_token] * 2
        elif rng.random() < 0.08:
            words += [leak_token]
        if rng.random() < 0.18:
            phrase = rng.choice(["already adopted", "reserved", "urgent", "got a home", "rehomed"])
            words += str(phrase).split()
        rng.shuffle(words)
        descriptions.append(" ".join(words) + ".")
    Description = np.asarray(descriptions, dtype=object)

    # 64-bit pHashes: near-duplicate groups (Hamming <= 6) that sometimes span
    # different rescuers, exercising the cross-rescuer photo isolation branch.
    base_hashes = [int(v) for v in rng.integers(0, 2**62, size=n_groups)]
    phash_ints = []
    for i in range(n_rows):
        base = base_hashes[group_of_row[i]]
        flips = rng.integers(0, 4, size=int(rng.integers(0, 5)))
        phash_ints.append(_flip_bits(base, flips))
    pHash = np.asarray([f"{value & ((1 << 64) - 1):016x}" for value in phash_ints], dtype=object)

    photo = {
        "photo_brightness": np.clip(rng.normal(0.55, 0.18, n_rows), 0.02, 0.99),
        "photo_contrast": np.clip(rng.normal(0.22, 0.10, n_rows), 0.01, 0.85),
        "photo_sharpness": np.clip(rng.normal(0.30, 0.18, n_rows), 0.0, 1.0),
        "photo_entropy": np.clip(rng.normal(0.66, 0.16, n_rows), 0.02, 0.99),
        "photo_center_ratio": np.clip(rng.normal(0.58, 0.14, n_rows), 0.05, 0.99),
        "photo_aspect_ratio": np.clip(rng.normal(1.0, 0.28, n_rows), 0.4, 2.5),
    }

    df = pd.DataFrame(
        {
            "PetID": [f"P{seed:04d}{i:05d}" for i in range(n_rows)],
            "RescuerID": rescuer_ids[rescuer_idx],
            "Name": [f"Pet{i}" for i in range(n_rows)],
            "Description": Description,
            "Type": Type,
            "Age": Age,
            "Breed1": Breed1,
            "Breed2": Breed2,
            "Gender": Gender,
            "Color1": Color1,
            "Color2": Color2,
            "Color3": Color3,
            "MaturitySize": MaturitySize,
            "FurLength": FurLength,
            "Vaccinated": Vaccinated,
            "Dewormed": Dewormed,
            "Sterilized": Sterilized,
            "Health": Health,
            "Quantity": Quantity,
            "Fee": Fee,
            "State": State,
            "VideoAmt": VideoAmt,
            "PhotoAmt": PhotoAmt,
            "AdoptionSpeed": AdoptionSpeed,
            "pHash": pHash,
            **photo,
        }
    )
    return df


def make_synthetic_pawpularity(n_rows: int = 900, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    frame = pd.DataFrame(index=range(n_rows))
    for flag in PAW_COMPOSITION_FLAGS:
        frame[flag] = rng.integers(0, 2, size=n_rows)
    frame["photo_brightness"] = np.clip(rng.normal(0.55, 0.16, n_rows), 0.05, 0.98)
    frame["photo_contrast"] = np.clip(rng.normal(0.23, 0.09, n_rows), 0.02, 0.8)
    frame["photo_sharpness"] = np.clip(rng.normal(0.32, 0.16, n_rows), 0.0, 1.0)
    frame["photo_entropy"] = np.clip(rng.normal(0.66, 0.14, n_rows), 0.05, 0.98)
    frame["photo_center_ratio"] = np.clip(rng.normal(0.58, 0.12, n_rows), 0.1, 0.95)
    frame["photo_aspect_ratio"] = np.clip(rng.normal(1.0, 0.2, n_rows), 0.5, 2.0)
    latent = (
        34.0
        + 6.5 * frame["Subject Focus"]
        + 5.0 * frame["Eyes"]
        + 4.5 * frame["Face"]
        + 3.0 * frame["Near"]
        + 2.5 * frame["Action"]
        - 3.5 * frame["Blur"]
        - 2.5 * frame["Occlusion"]
        - 2.0 * frame["Info"]
        + 6.0 * frame["photo_sharpness"]
        + 5.0 * (frame["photo_brightness"] - 0.5)
        + 4.0 * frame["photo_center_ratio"]
        + rng.normal(0.0, 7.0, n_rows)
    )
    frame["Pawpularity"] = np.clip(np.rint(latent), 1, 100).astype(int)
    frame["Id"] = [f"{seed:04x}{i:08x}" for i in range(n_rows)]
    return frame


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def _find_csv(base: Path, *candidates: str) -> Optional[Path]:
    for rel in candidates:
        candidate = base / rel
        if candidate.is_file():
            return candidate
    return None


def load_adoption_data(data_dir: Path, max_rows: Optional[int], seed: int) -> pd.DataFrame:
    csv_path = _find_csv(data_dir, "train/train.csv", "train.csv", "adoption/train.csv")
    if csv_path is None:
        raise FileNotFoundError(f"no adoption train.csv under {data_dir}")
    df = pd.read_csv(csv_path)
    if "AdoptionSpeed" not in df.columns:
        raise ValueError("adoption CSV is missing AdoptionSpeed")
    if "RescuerID" not in df.columns:
        df["RescuerID"] = "R_UNKNOWN"
    if "Description" not in df.columns:
        df["Description"] = ""
    df["Description"] = df["Description"].fillna("")
    df["RescuerID"] = df["RescuerID"].astype(str)
    df["AdoptionSpeed"] = pd.to_numeric(df["AdoptionSpeed"], errors="coerce").fillna(2).astype(int).clip(0, 4)
    df = df.reset_index(drop=True)
    if max_rows and max_rows < len(df):
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(df), size=int(max_rows), replace=False))
        df = df.iloc[keep].reset_index(drop=True)
    return df


def _fallback_phash(key: str) -> int:
    """Deterministic unique placeholder when no image is available."""
    import hashlib

    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def attach_images(
    df: pd.DataFrame,
    images_dir: Optional[Path],
    max_images: int = 20000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Compute pHash + composition metrics from image files when available."""
    df = df.copy()
    if images_dir is None or not images_dir.is_dir():
        if "pHash" not in df.columns:
            keys = (
                df["PetID"].astype(str).tolist()
                if "PetID" in df.columns
                else [f"row-{i}" for i in range(len(df))]
            )
            df["pHash"] = [f"{_fallback_phash(key):016x}" for key in keys]
        for col in PHOTO_FEATURE_COLS:
            if col not in df.columns:
                df[col] = 0.0
        return df
    limit = int(max(0, min(max_images, len(df))))
    computed = 0
    phash_ints: List[int] = []
    metrics_rows: List[Optional[Dict[str, float]]] = []
    for i in range(len(df)):
        pet_id = str(df.at[i, "PetID"]) if "PetID" in df.columns else str(i)
        if i >= limit:
            phash_ints.append(_fallback_phash(pet_id))
            metrics_rows.append(None)
            continue
        candidates = [images_dir / f"{pet_id}-1.jpg", images_dir / f"{pet_id}.jpg"]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            phash_ints.append(_fallback_phash(pet_id))
            metrics_rows.append(None)
            continue
        value = phash_from_image(path)
        phash_ints.append(int(value) if value is not None else 0)
        metrics_rows.append(compute_image_metrics(path))
        computed += 1
    df["pHash"] = [f"{value & ((1 << 64) - 1):016x}" for value in phash_ints]
    for col in PHOTO_FEATURE_COLS:
        df[col] = [float(row[col]) if row else 0.0 for row in metrics_rows]
    print(f"[info] computed pHash for {computed}/{min(limit, len(df))} images from {images_dir}", file=sys.stderr)
    return df


def load_pawpularity_data(paw_dir: Optional[Path], max_rows: Optional[int], seed: int) -> Optional[pd.DataFrame]:
    if paw_dir is None:
        return None
    csv_path = _find_csv(paw_dir, "train.csv", "train/train.csv")
    if csv_path is None:
        return None
    df = pd.read_csv(csv_path)
    required = {"Pawpularity"}
    if not required.issubset(df.columns):
        raise ValueError("Pawpularity CSV is missing Pawpularity target")
    for flag in PAW_COMPOSITION_FLAGS:
        if flag not in df.columns:
            df[flag] = 0
    for col in PHOTO_FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0
    if max_rows and max_rows < len(df):
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(df), size=int(max_rows), replace=False))
        df = df.iloc[keep].reset_index(drop=True)
    return df


def parse_phash_column(df: pd.DataFrame) -> List[int]:
    values: List[int] = []
    if "pHash" in df.columns:
        for raw in df["pHash"].tolist():
            try:
                values.append(int(str(raw), 16) & ((1 << 64) - 1))
            except (TypeError, ValueError):
                values.append(0)
    else:
        values = [0] * len(df)
    return values


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _serialise_metrics(result: Dict[str, Any]) -> Dict[str, Any]:
    skip = {"oof_cont", "oof_proba", "oof_argmax", "oof_nested_pred", "feature_names"}
    out: Dict[str, Any] = {}
    for key, value in result.items():
        if key in skip:
            continue
        if isinstance(value, (np.floating, np.integer)):
            out[key] = float(value) if isinstance(value, np.floating) else int(value)
        else:
            out[key] = value
    return out


def run_self_test(args: argparse.Namespace) -> Dict[str, Any]:
    df = make_synthetic_adoption(n_rows=args.rows, n_rescuers=max(12, args.rows // 14), seed=args.seed)
    paw_df = make_synthetic_pawpularity(n_rows=max(300, args.rows // 2), seed=args.seed)
    return _run(args, df, paw_df, source="synthetic_self_test")


def run_real_data(args: argparse.Namespace) -> Dict[str, Any]:
    data_dir = Path(args.data_dir).expanduser().resolve()
    images_dir = Path(args.images_dir).expanduser().resolve() if args.images_dir else None
    if images_dir is None:
        for candidate in (data_dir / "train_images", data_dir / "images"):
            if candidate.is_dir():
                images_dir = candidate
                break
    df = load_adoption_data(data_dir, args.max_rows, args.seed)
    if not args.no_images:
        df = attach_images(df, images_dir, max_images=args.max_images, seed=args.seed)
    elif "pHash" not in df.columns:
        keys = (
            df["PetID"].astype(str).tolist()
            if "PetID" in df.columns
            else [f"row-{i}" for i in range(len(df))]
        )
        df["pHash"] = [f"{_fallback_phash(key):016x}" for key in keys]
    paw_dir = Path(args.pawpularity_dir).expanduser().resolve() if args.pawpularity_dir else data_dir.parent / "pawpularity"
    paw_df = load_pawpularity_data(paw_dir if paw_dir.is_dir() else None, args.max_rows, args.seed)
    return _run(args, df, paw_df, source=f"real_data:{data_dir}")


def _run(args: argparse.Namespace, df: pd.DataFrame, paw_df: Optional[pd.DataFrame], source: str) -> Dict[str, Any]:
    started = time.time()
    models_dir = Path(args.models_dir).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    y = np.asarray(df["AdoptionSpeed"], dtype=int).clip(0, 4)
    phash_ints = parse_phash_column(df)
    clusters = build_isolation_clusters(df["RescuerID"].astype(str).tolist(), phash_ints)
    phash_stats = phash_duplicate_stats(phash_ints, clusters)
    folds = make_group_folds(y, clusters, n_splits=args.folds, seed=args.seed)
    isolation = audit_group_isolation(folds, df["RescuerID"].astype(str).tolist(), clusters, phash_ints)
    if isolation["group_leak_folds"] != 0 or isolation["phash_leak_folds"] != 0:
        raise AssertionError(f"group/phash leakage detected: {isolation}")

    base = build_intake_base(df)
    intake = evaluate_feature_set(df, base, y, folds, "intake_only", with_full_extra=False, seed=args.seed)
    full = evaluate_feature_set(df, base, y, folds, "full_offline", with_full_extra=True, seed=args.seed)

    # Teacher target for distillation is the strict intake-only OOF ensemble.
    # Student features are fold-independent: blocklist-only description stats
    # (no TF-IDF/SVD vocabulary), so a static browser can reproduce them.
    descriptions_all = df["Description"].tolist() if "Description" in df.columns else [""] * len(df)
    _, desc_stats_all = TextLeakScrubber(seed=args.seed).transform(descriptions_all)
    student_frame = base.copy()
    for col_idx, col in enumerate(DESC_STAT_COLS):
        student_frame[col] = desc_stats_all[:, col_idx]
    student_X = student_matrix(student_frame)
    student_target = intake["oof_cont"]
    student = train_student(student_X, student_target, seed=args.seed)
    student_kfold = folds
    student_oof = np.zeros(len(y), dtype=float)
    for train_idx, val_idx in student_kfold:
        fold_student = train_student(student_X[train_idx], student_target[train_idx], seed=args.seed)
        student_oof[val_idx] = predict_student(fold_student, student_X[val_idx])
    student_risk_a, student_risk_b = fit_raw_linear_sigmoid(student_oof, (y == 4).astype(int))
    student_mae = float(mean_absolute_error(student_target, student_oof))
    student_spearman = (
        float(stats.spearmanr(student_target, student_oof).correlation) if np.std(student_oof) > 0 else 1.0
    )
    if not math.isfinite(student_spearman):
        student_spearman = 0.0

    scaler: StandardScaler = student.named_steps["scaler"]
    meta_medians = {
        name: float(np.median(student_frame[name].to_numpy(dtype=float))) for name in STUDENT_FEATURE_COLS
    }

    adoption_fp32 = artifacts_dir / "adoption_student_fp32.onnx"
    adoption_int8 = models_dir / "shelterboost_adoption_int8.onnx"
    adoption_export = export_int8_student(student, student_X.shape[1], adoption_fp32, adoption_int8)
    adoption_parity = verify_onnx_parity(
        adoption_fp32,
        adoption_int8,
        student_X[np.linspace(0, len(student_X) - 1, min(64, len(student_X))).astype(int)],
        seed=args.seed,
    )

    pawpularity_result: Optional[Dict[str, Any]] = None
    paw_student_export: Optional[Dict[str, Any]] = None
    paw_student_parity: Optional[Dict[str, Any]] = None
    paw_student: Optional[Pipeline] = None
    paw_cv_spearman = 0.0
    paw_X = np.zeros((0, len(PAW_FEATURE_COLS)), dtype=np.float32)
    paw_target = np.zeros(0, dtype=float)
    if paw_df is not None and len(paw_df) >= 20:
        pawpularity_result = run_pawpularity_cv(paw_df, n_splits=args.folds, seed=args.seed)
        paw_cv_spearman = float((pawpularity_result.get("blend") or {}).get("spearman", 0.0))
        paw_frame = paw_df.copy()
        for col in PAW_FEATURE_COLS:
            if col not in paw_frame.columns:
                paw_frame[col] = 0
        paw_X = paw_frame[list(PAW_FEATURE_COLS)].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(np.float32)
        paw_X = np.nan_to_num(paw_X, nan=0.0, posinf=0.0, neginf=0.0)
        paw_target = np.clip(np.asarray(pawpularity_result["oof"], dtype=float), 1.0, 100.0)
        paw_student = train_student(paw_X, paw_target, seed=args.seed, hidden=(32, 16), max_iter=600)
        # Export + parity-check into artifacts/ on every run so `--self-test`
        # exercises the ONNX path; only a cleared gate may promote the int8 file
        # into models_dir (and therefore into web/models/).
        pawpularity_fp32 = artifacts_dir / "pawpularity_student_fp32.onnx"
        pawpularity_int8 = artifacts_dir / "pawpularity_student_int8.onnx"
        paw_student_export = export_int8_student(paw_student, paw_X.shape[1], pawpularity_fp32, pawpularity_int8)
        paw_student_parity = verify_onnx_parity(
            pawpularity_fp32,
            pawpularity_int8,
            paw_X[np.linspace(0, len(paw_X) - 1, min(64, len(paw_X))).astype(int)],
            seed=args.seed,
        )

    paw_gate = pawpularity_onnx_gate(paw_student_parity, paw_cv_spearman)
    paw_web_onnx = models_dir / "shelterboost_pawpularity_int8.onnx"
    if paw_gate["enabled"] and paw_student_export is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(paw_student_export["int8_path"], paw_web_onnx)
        paw_shipped_onnx: Optional[str] = paw_web_onnx.name
    else:
        paw_web_onnx.unlink(missing_ok=True)
        paw_shipped_onnx = None

    shipped_paw_bytes = int(paw_web_onnx.stat().st_size) if paw_shipped_onnx else 0
    combined_int8_bytes = int(adoption_export["int8_bytes"] + shipped_paw_bytes)

    wait_prob = intake["oof_proba"][:, 4] if intake["oof_proba"].any() else 1.0 / (1.0 + np.exp(-(intake["oof_cont"] - 3.0)))
    js_fallback = {
        "adoption_linear": raw_linear_ridge(student_X, student_target, seed=args.seed),
        "risk_logistic": raw_linear_logistic(student_X, (y == 4).astype(int), seed=args.seed),
        "pawpularity_linear": (
            raw_linear_ridge(paw_X, paw_target, seed=args.seed) if len(paw_target) else None
        ),
        "note": "Pure-JS ridge/logistic fallback coefficients in raw feature space.",
    }

    cost_model = compute_cost_model(1000, 18.0, 0.06)
    cost_model_large = compute_cost_model(100000, 18.0, 0.06)

    meta = {
        "project": "ShelterBoost Zero-Cost",
        "version": "1.0.0",
        "license": "MIT",
        "source": source,
        "generated_epoch": int(time.time()),
        "seed": int(args.seed),
        "student_features": student_feature_names(),
        "teacher_intake_features": intake_feature_names(),
        "feature_medians": {name: meta_medians[name] for name in STUDENT_FEATURE_COLS},
        "scaler": {
            "mean": [float(v) for v in scaler.mean_],
            "scale": [float(v) for v in scaler.scale_],
        },
        "adoption_student": {
            "onnx": adoption_int8.name,
            "input_shape": [1, int(student_X.shape[1])],
            "output_range": [0.0, 4.0],
            "risk_logistic": {"a": student_risk_a, "b": student_risk_b},
            "oof_mae": student_mae,
            "oof_spearman": student_spearman,
            "parity": adoption_parity,
        },
        "pawpularity_onnx_enabled": paw_gate["enabled"],
        "pawpularity_gate": paw_gate,
        "pawpularity_student": (
            {
                "enabled": paw_gate["enabled"],
                "onnx": paw_shipped_onnx,
                "features": list(PAW_FEATURE_COLS),
                "input_shape": [1, int(paw_X.shape[1])],
                "output_range": [1.0, 100.0],
                "parity": paw_student_parity,
            }
            if paw_student_export
            else None
        ),
        "thresholds": intake["thresholds"],
        "leak_blocklist": list(LEAK_BLOCKLIST),
        "top_dropped_ngrams": intake["text_leak_report"]["top_dropped_ngrams"],
        "counterfactual_tips": list(COUNTERFACTUAL_TIPS),
        "cv_metrics": {
            "intake_only": _serialise_metrics(intake),
            "full_offline": _serialise_metrics(full),
            "pawpularity": {
                key: value
                for key, value in (pawpularity_result or {}).items()
                if key not in {"oof", "oof_y"}
            },
        },
        "js_fallback": js_fallback,
        "cost_model": {"per_1k_users": cost_model, "per_100k_users": cost_model_large},
        "security": {"hardcoded_api_keys": 0, "scraping_calls": 0, "network_calls": 0},
        "isolation_audit": {
            "rows": int(len(df)),
            "unique_rescuers": int(df["RescuerID"].nunique()),
            "folds": isolation,
            "phash": phash_stats,
        },
    }
    (models_dir / "shelterboost_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    baseline = {
        "mode": source,
        "seed": int(args.seed),
        "rows": int(len(df)),
        "unique_rescuers": int(df["RescuerID"].nunique()),
        "isolation": isolation,
        "phash_summary": phash_stats,
        "text_leak_report": intake["text_leak_report"],
        "results": [_serialise_metrics(intake), _serialise_metrics(full)],
        "student": {
            "adoption": {
                "export": adoption_export,
                "parity": adoption_parity,
                "oof_mae": student_mae,
                "oof_spearman": student_spearman,
            },
            "pawpularity": (
                {
                    "enabled": paw_gate["enabled"],
                    "onnx": paw_shipped_onnx,
                    "gate": paw_gate,
                    "export": paw_student_export,
                    "parity": paw_student_parity,
                }
                if paw_student_export
                else None
            ),
        },
        "onnx_combined_int8_bytes": combined_int8_bytes,
        "pawpularity_cv": {
            key: value
            for key, value in (pawpularity_result or {}).items()
            if key not in {"oof", "oof_y"}
        },
        "cost_model": {"per_1k_users": cost_model, "per_100k_users": cost_model_large},
        "wait_probability_summary": {
            "mean": float(np.mean(wait_prob)),
            "min": float(np.min(wait_prob)),
            "max": float(np.max(wait_prob)),
        },
        "elapsed_seconds": round(time.time() - started, 2),
    }
    (artifacts_dir / "baseline_metrics.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    np.save(artifacts_dir / "oof_intake.npy", intake["oof_cont"])
    np.save(artifacts_dir / "oof_full.npy", full["oof_cont"])
    np.save(artifacts_dir / "oof_y.npy", y.astype(int))
    if pawpularity_result is not None:
        np.save(artifacts_dir / "oof_pawpularity.npy", pawpularity_result["oof"])

    _print_summary(baseline)
    return {"baseline": baseline, "meta": meta}


def _print_summary(baseline: Dict[str, Any]) -> None:
    print("=" * 78)
    print(f"ShelterBoost Zero-Cost · {baseline['mode']} · rows={baseline['rows']} "
          f"rescuers={baseline['unique_rescuers']}")
    iso = baseline["isolation"]
    print(f"isolation: group_leak_folds={iso['group_leak_folds']} "
          f"phash_leak_folds={iso['phash_leak_folds']} folds={iso['folds']}")
    for result in baseline["results"]:
        print(
            f"{result['tag']:>12}: qwk_raw={result['qwk_rounded_raw']:.4f} "
            f"qwk_argmax={result['qwk_argmax_raw']:.4f} "
            f"qwk_oof_opt={result['qwk_oof_optimized']:.4f} "
            f"qwk_nested={result['qwk_nested_oof']:.4f} "
            f"auc={result['auc_wait_gt_30d']:.4f} brier={result['brier_raw']:.4f}"
        )
    paw = baseline.get("pawpularity_cv") or {}
    if paw.get("blend"):
        blend = paw["blend"]
        print(f"pawpularity: rmse={blend['rmse']:.3f} mae={blend['mae']:.3f} spearman={blend['spearman']:.4f}")
    paw_student = (baseline.get("student") or {}).get("pawpularity") or {}
    if paw_student:
        gate = paw_student["gate"]
        state = "shipped to web" if gate["enabled"] else "gated, browser heuristic in use"
        print(f"pawpularity onnx: {state} ({gate['reason']})")
    print(f"onnx int8 combined bytes: {baseline['onnx_combined_int8_bytes']} (< {15 * 1024 * 1024})")
    print(f"elapsed: {baseline['elapsed_seconds']}s")
    print("=" * 78)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ShelterBoost Zero-Cost pipeline")
    parser.add_argument("--self-test", action="store_true", help="run deterministic synthetic self-test")
    parser.add_argument("--data-dir", type=str, default=None, help="directory containing Kaggle adoption CSVs")
    parser.add_argument("--pawpularity-dir", type=str, default=None, help="directory containing Pawpularity train.csv")
    parser.add_argument("--images-dir", type=str, default=None, help="optional pet image directory")
    parser.add_argument("--no-images", action="store_true", help="skip image pHash/metric computation")
    parser.add_argument("--max-images", type=int, default=20000, help="max images to hash (default 20000)")
    parser.add_argument("--max-rows", type=int, default=None, help="optional row cap for real data smoke runs")
    parser.add_argument("--rows", type=int, default=1200, help="synthetic self-test rows")
    parser.add_argument("--folds", type=int, default=N_SPLITS, help="number of CV folds (default 5)")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.self_test and not args.data_dir:
        print("error: pass --self-test or --data-dir", file=sys.stderr)
        return 2
    if args.folds < 2:
        print("error: --folds must be >= 2", file=sys.stderr)
        return 2
    try:
        if args.self_test:
            run_self_test(args)
        else:
            run_real_data(args)
    except (AssertionError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
