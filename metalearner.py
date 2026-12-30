import os
import sys
import json
import time
import shutil
import random
import inspect
import argparse
import itertools
from math import sqrt

import joblib
import optuna
import pandas as pd
import numpy as _np  # alias to avoid shadowing pennylane.numpy
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
from optuna.samplers import BaseSampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize

# Import the centralized logger
from logging_utils import log
from utils.metrics_utils import compute_metrics

# Import both gated and non-gated DR model types from qml_models.py
from qml_models import (
    MulticlassQuantumClassifierDR,
    MulticlassQuantumClassifierDataReuploadingDR,
    GatedMulticlassQuantumClassifierDR,
    GatedMulticlassQuantumClassifierDataReuploadingDR,
)

MODEL_REGISTRY = {
    'gated_standard': (GatedMulticlassQuantumClassifierDR, True),
    'gated_reuploading': (GatedMulticlassQuantumClassifierDataReuploadingDR, True),
    'standard': (MulticlassQuantumClassifierDR, False),
    'reuploading': (MulticlassQuantumClassifierDataReuploadingDR, False),
}


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    _np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    log.info(f"Random seed set to {seed}")


def _flag_passed(flag: str) -> bool:
    """Return True if a CLI flag was explicitly provided (supports '--flag val' and '--flag=val')."""
    return any(a == flag or a.startswith(flag + '=') for a in sys.argv[1:])


def _to_json_safe(obj):
    """Recursively convert NumPy scalars/arrays and nested containers into JSON-safe Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, _np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, (_np.floating, float)):
        return float(obj)
    if isinstance(obj, (_np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (_np.bool_, bool)):
        return bool(obj)
    return obj


def _dist_values(dist):
    """Enumerate discrete values for a distribution, or return None if continuous."""
    if isinstance(dist, CategoricalDistribution):
        return list(dist.choices)
    if isinstance(dist, IntDistribution):
        return list(range(dist.low, dist.high + 1, dist.step))
    if isinstance(dist, FloatDistribution) and dist.step is not None:
        n = int(round((dist.high - dist.low) / dist.step))
        return [round(dist.low + i * dist.step, 12) for i in range(n + 1)]
    return None


class UniqueAdaptiveSampler(BaseSampler):
    """Wrap an adaptive Optuna sampler (e.g., TPESampler) to skip already-evaluated configs."""

    def __init__(self, inner_sampler, search_space, max_retries=30, seed=42):
        self._inner = inner_sampler
        self._search_space = dict(search_space)
        self._max_retries = int(max_retries)
        self._rng = random.Random(seed)
        self._keys = list(self._search_space.keys())
        self._grid_vals = [_dist_values(self._search_space[k]) for k in self._keys]
        self._all_discrete = all(v is not None for v in self._grid_vals)

    def _key(self, params):
        return tuple(
            round(float(params[k]), 12) if isinstance(params[k], float) else params[k]
            for k in self._keys
        )

    def infer_relative_search_space(self, study, trial):
        return self._search_space

    def sample_relative(self, study, trial, search_space):
        seen = {
            self._key(t.params)
            for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.RUNNING))
            if t.number != trial.number and all(k in t.params for k in self._keys)
        }

        rel_space = self._inner.infer_relative_search_space(study, trial)
        cand = {}
        for _ in range(self._max_retries):
            cand = dict(self._inner.sample_relative(study, trial, rel_space))
            for name, dist in search_space.items():
                if name not in cand:
                    cand[name] = self._inner.sample_independent(study, trial, name, dist)
            if self._key(cand) not in seen:
                return cand

        if self._all_discrete:
            unseen = [
                combo for combo in itertools.product(*self._grid_vals)
                if self._key(dict(zip(self._keys, combo))) not in seen
            ]
            if not unseen:
                study.stop()
                raise RuntimeError("All unique combinations in search_space have been evaluated.")
            picked = dict(zip(self._keys, self._rng.choice(unseen)))
            log.info(f"Adaptive sampler hit {self._max_retries} duplicates; picked random unseen config: {picked}")
            return picked

        return cand

    def sample_independent(self, study, trial, param_name, param_distribution):
        return self._inner.sample_independent(study, trial, param_name, param_distribution)

    def reseed_rng(self):
        self._rng = random.Random()
        self._inner.reseed_rng()

    def before_trial(self, study, trial):
        self._inner.before_trial(study, trial)

    def after_trial(self, study, trial, state, values):
        self._inner.after_trial(study, trial, state, values)


# Environment-configurable directories
ENCODER_DIR = os.environ.get('ENCODER_DIR', 'master_label_encoder')
OUTPUT_DIR = os.environ.get('OUTPUT_DIR', 'final_model_and_predictions')
TUNING_JOURNAL_FILE = os.environ.get('TUNING_JOURNAL_FILE', 'tuning_journal.log')
RANDOM_STATE = int(os.environ.get('RANDOM_STATE', 42))

# Initialize random seeds for reproducibility
set_seed(RANDOM_STATE)


def _wilson_ci(k, n, z=1.959963984540054):
    """Compute Wilson 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    d = 1.0 + z**2 / n
    c = (p + z**2 / (2.0 * n)) / d
    h = z * sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n) / d
    return float(c - h), float(c + h)


def _per_class_specificity(cm_arr):
    """Compute per-class specificity from confusion matrix."""
    K = cm_arr.shape[0]
    speci = _np.zeros(K, dtype=float)
    total = cm_arr.sum()
    for i in range(K):
        TP = cm_arr[i, i]
        FP = cm_arr[:, i].sum() - TP
        FN = cm_arr[i, :].sum() - TP
        TN = total - (TP + FP + FN)
        denom = TN + FP
        speci[i] = float(TN / denom) if denom > 0 else 0.0
    return speci


def _ece_mce_uniform(corr_or_bin, conf, n_bins=10):
    edges = _np.linspace(0.0, 1.0, n_bins + 1)
    edges[-1] = 1.0 + 1e-9
    n = len(conf)
    ece, mce = 0.0, 0.0
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        m = (conf >= lo) & (conf <= hi) if bi == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs(float(corr_or_bin[m].mean()) - float(conf[m].mean()))
            ece += (int(m.sum()) / n) * gap
            mce = max(mce, gap)
    return float(ece), float(mce)


def _ece_mce_quantile(corr, conf, n_bins=5):
    edges = _np.unique(_np.quantile(conf, _np.linspace(0.0, 1.0, n_bins + 1)))
    edges[0], edges[-1] = -1e-9, 1.0 + 1e-9
    n = len(conf)
    ece, mce = 0.0, 0.0
    for bi, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf >= lo) & (conf <= hi) if bi == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs(float(corr[m].mean()) - float(conf[m].mean()))
            ece += (int(m.sum()) / n) * gap
            mce = max(mce, gap)
    return float(ece), float(mce)


def _compute_prob_metrics(y_true, probs, n_classes):
    """Compute calibration (NLL, Brier, ECE/MCE) and ranking (ROC-AUC, AP) metrics."""
    probs = _np.asarray(probs, dtype=_np.float64)
    probs = _np.clip(probs, 1e-12, None)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_true = _np.asarray(y_true, dtype=int)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    if y_bin.shape[1] == 1 and n_classes == 2:
        y_bin = _np.hstack([1 - y_bin, y_bin])

    nll = float(log_loss(y_true, probs, labels=list(range(n_classes))))
    brier = float(_np.mean(_np.sum((y_bin - probs) ** 2, axis=1)))
    conf = probs.max(axis=1)
    corr = (probs.argmax(axis=1) == y_true).astype(float)
    ece_10u, mce_10u = _ece_mce_uniform(corr, conf, n_bins=10)
    ece_5q, mce_5q = _ece_mce_quantile(corr, conf, n_bins=5)
    ece_ovr_10u, mce_ovr_10u = _ece_mce_uniform(y_bin.ravel(), probs.ravel(), n_bins=10)

    out = {
        'nll': nll,
        'exp_neg_nll': float(_np.exp(-nll)),
        'brier_multiclass_0_to_2': brier,
        'ece_top_label_10_uniform': ece_10u,
        'mce_top_label_10_uniform': mce_10u,
        'ece_top_label_5_quantile': ece_5q,
        'mce_top_label_5_quantile': mce_5q,
        'ece_ovr_micro_10_uniform': ece_ovr_10u,
        'mce_ovr_micro_10_uniform': mce_ovr_10u,
    }
    try:
        out['roc_auc_micro'] = float(roc_auc_score(y_bin, probs, average='micro', multi_class='ovr'))
        out['roc_auc_macro_ovr'] = float(roc_auc_score(y_bin, probs, average='macro', multi_class='ovr'))
        out['ap_micro'] = float(average_precision_score(y_bin, probs, average='micro'))
        out['ap_macro'] = float(average_precision_score(y_bin, probs, average='macro'))
    except Exception as e:
        log.warning(f"Could not compute ROC-AUC/AP metrics: {e}")
    return out


def is_db_writable(db_path):
    """Check if a database file is writable."""
    if not os.path.exists(db_path):
        parent_dir = os.path.dirname(db_path) or '.'
        return os.access(parent_dir, os.W_OK)
    return os.access(db_path, os.W_OK)


def ensure_writable_db(db_path):
    """Ensure the database is writable. If read-only, copy it to a writable location."""
    if is_db_writable(db_path):
        log.info(f"Database at {db_path} is writable.")
        return db_path

    log.warning(f"Database at {db_path} is read-only. Copying to a writable location...")
    import tempfile
    candidate_paths = [
        os.path.join(os.getcwd(), 'tuning_journal_working.log'),
        os.path.join(tempfile.gettempdir(), 'tuning_journal_working.log'),
    ]

    writable_path = None
    for candidate in candidate_paths:
        if os.path.exists(candidate):
            if is_db_writable(candidate):
                writable_path = candidate
                break
        else:
            parent_dir = os.path.dirname(candidate) or '.'
            if os.access(parent_dir, os.W_OK):
                writable_path = candidate
                break

    if writable_path is None:
        raise RuntimeError("Could not find a writable location for the database copy")

    if os.path.exists(db_path):
        try:
            shutil.copy2(db_path, writable_path)
            os.chmod(writable_path, 0o644)
            log.info(f"Copied database to {writable_path}")
        except (IOError, OSError) as e:
            raise RuntimeError(f"Failed to copy database to {writable_path}: {e}")
    else:
        log.info(f"Source database does not exist yet. Will create new database at {writable_path}")

    return writable_path


def ensure_writable_results_dir(results_dir):
    """Ensure the results directory is writable. If not, create a fallback in cwd."""
    try:
        os.makedirs(results_dir, exist_ok=True)
    except (OSError, PermissionError):
        pass

    if os.path.exists(results_dir) and os.access(results_dir, os.W_OK):
        log.info(f"Results directory '{results_dir}' is writable.")
        return results_dir

    log.warning(f"Results directory '{results_dir}' is not writable. Creating fallback directory...")
    fallback_dir = os.path.join(os.getcwd(), os.path.basename(results_dir.rstrip('/')))
    try:
        os.makedirs(fallback_dir, exist_ok=True)
        if os.access(fallback_dir, os.W_OK):
            log.info(f"Using fallback results directory: '{fallback_dir}'")
            if os.path.exists(results_dir):
                for filename in os.listdir(results_dir):
                    src = os.path.join(results_dir, filename)
                    dst = os.path.join(fallback_dir, filename)
                    try:
                        if os.path.isfile(src):
                            shutil.copy2(src, dst)
                    except Exception as e:
                        log.warning(f"Could not copy {filename}: {e}")
            return fallback_dir
    except Exception as e:
        log.error(f"Could not create fallback directory '{fallback_dir}': {e}")

    log.warning("No writable results directory available. Results may not be saved.")
    return results_dir


def assemble_meta_data(preds_dirs, indicator_file):
    """Loads and combines base learner predictions from multiple directories."""
    log.info(f"--- Assembling data from: {preds_dirs} ---")

    # Load master label encoder
    try:
        encoder_path = os.path.join(ENCODER_DIR, 'label_encoder.joblib')
        le = joblib.load(encoder_path)
        log.info(f"Master label encoder loaded from '{encoder_path}'")
    except FileNotFoundError:
        log.critical(f"Master label encoder not found in '{ENCODER_DIR}'.")
        return None, None, None, None, None, None

    # Load indicator features and encode labels
    try:
        indicators = pd.read_parquet(indicator_file)
        indicators.set_index('case_id', inplace=True)
        indicators.index = indicators.index.astype(str)
    except FileNotFoundError:
        log.error(f"Indicator file not found at {indicator_file}")
        return None, None, None, None, None, None

    labels_categorical = indicators['class']
    labels = pd.Series(le.transform(labels_categorical), index=labels_categorical.index)
    indicators = indicators.drop(columns=['class'])

    # Keep strictly binary 'is_missing_*' columns; drop summary cols (e.g., 'missing_score')
    # BEFORE inverting and joining so they do not leak into base prediction features or qubits.
    indicator_cols = sorted([c for c in indicators.columns if str(c).startswith('is_missing_')])
    dropped_non_ind = [c for c in indicators.columns if c not in indicator_cols]
    if dropped_non_ind:
        log.info(f"Dropping non-indicator columns from indicator file: {dropped_non_ind}")
    indicators = indicators[indicator_cols].copy()

    # Invert missingness (1 == missing) to inclusion mask (1 == present, 0 == missing)
    try:
        indicators = indicators.fillna(0)
        indicators = 1.0 - indicators.astype(float)
        indicators = indicators.clip(0.0, 1.0)
    except Exception:
        log.warning("Failed to convert indicator missingness to inclusion masks; leaving original values")

    oof_preds_list = []
    test_preds_list = []

    for preds_dir in preds_dirs:
        log.info(f"  - Loading predictions from '{preds_dir}'...")
        try:
            all_files = sorted(os.listdir(preds_dir))
            oof_files = [f for f in all_files if f.startswith('train_oof_preds_') and f.endswith('.csv')]
            test_files = [f for f in all_files if f.startswith('test_preds_') and f.endswith('.csv')]

            if not oof_files and not test_files:
                log.warning(f"No prediction files found in '{preds_dir}'. Skipping.")
                continue

            def _load_pred_file(path):
                df = pd.read_csv(path)
                if 'case_id' in df.columns:
                    df = df.set_index('case_id')
                else:
                    first_col = df.columns[0]
                    if first_col.lower() in ('case_id', 'caseid', 'id') or first_col.startswith('Unnamed:'):
                        df = df.set_index(first_col)
                df.index = df.index.astype(str)
                df.index.name = 'case_id'

                if 'case_id' in df.columns:
                    df = df.drop(columns=['case_id'])
                if df.index.duplicated().any():
                    log.warning(f"Duplicate case_id values found in {path}; keeping first occurrence")
                    df = df[~df.index.duplicated(keep='first')]
                return df

            for f in oof_files:
                p = os.path.join(preds_dir, f)
                try:
                    log.info(f"    OOF: {f}")
                    oof_preds_list.append(_load_pred_file(p))
                except Exception as e:
                    log.error(f"Failed to read OOF predictions from {p}: {e}")
            for f in test_files:
                p = os.path.join(preds_dir, f)
                try:
                    log.info(f"    Test: {f}")
                    test_preds_list.append(_load_pred_file(p))
                except Exception as e:
                    log.error(f"Failed to read test predictions from {p}: {e}")
        except FileNotFoundError:
            log.error(f"Prediction directory not found: '{preds_dir}'. Skipping.")
            continue

    if not oof_preds_list:
        log.error("No out-of-fold prediction files found in any of the provided directories.")
        return None, None, None, None, None, None

    X_meta_train_preds = pd.concat(oof_preds_list, axis=1, join='outer')
    X_meta_test_preds = pd.concat(test_preds_list, axis=1, join='outer') if test_preds_list else pd.DataFrame()

    # Guard against duplicate prediction columns (e.g., raw + *_cal CSVs in same folder)
    for split_name, df_preds in (('train', X_meta_train_preds), ('test', X_meta_test_preds)):
        if not df_preds.empty and df_preds.columns.duplicated().any():
            dups = list(df_preds.columns[df_preds.columns.duplicated()].unique())
            raise ValueError(
                f"Duplicate prediction columns found in {split_name} split: {dups}. "
                "Keep only one CSV per base learner (e.g., raw OR *_cal) inside preds_dir."
            )

    pred_prefix = 'pred_'
    reduced_pred_cols = None
    if not X_meta_train_preds.empty:
        pred_cols = [c for c in X_meta_train_preds.columns if str(c).startswith(pred_prefix)]
        if pred_cols:
            def _drop_one_per_base(pred_cols_list, encoder_last_class=None):
                """Drop one redundant class column per base learner (full-rank representation)."""
                by_dt = {}
                for c in pred_cols_list:
                    rem = c[len(pred_prefix):] if c.startswith(pred_prefix) else c
                    dt = rem.split('_', 1)[0]
                    by_dt.setdefault(dt, []).append(c)
                keep = []
                dropped_map = {}
                for dt in sorted(by_dt.keys()):
                    cols_sorted = sorted(by_dt[dt])
                    if len(cols_sorted) <= 1:
                        keep.extend(cols_sorted)
                        dropped_map[dt] = None
                        continue

                    chosen_drop = None
                    if encoder_last_class is not None:
                        for c in cols_sorted:
                            rem = c[len(pred_prefix):] if c.startswith(pred_prefix) else c
                            parts = rem.split('_')
                            cls_part = '_'.join(parts[1:]) if len(parts) > 1 else ''
                            if str(cls_part) == str(encoder_last_class):
                                chosen_drop = c
                                break
                    if chosen_drop is None:
                        chosen_drop = cols_sorted[-1]

                    dropped_map[dt] = chosen_drop
                    for c in cols_sorted:
                        if c != chosen_drop:
                            keep.append(c)
                return keep, dropped_map

            encoder_last = le.classes_[-1] if hasattr(le, 'classes_') and len(le.classes_) > 0 else None
            reduced_pred_cols, dropped_map = _drop_one_per_base(pred_cols, encoder_last)
            dropped_cols = [v for v in dropped_map.values() if v]
            if dropped_cols:
                log.info(f"Dropped one redundant class column per base-learner: {dropped_cols}")
            X_meta_train_preds = X_meta_train_preds[reduced_pred_cols]

            try:
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                mapping_path = os.path.join(OUTPUT_DIR, 'dropped_pred_columns.json')
                with open(mapping_path, 'w') as mf:
                    json.dump(dropped_map, mf, indent=2)
                log.info(f"Saved dropped-columns mapping to {mapping_path}")
            except Exception as e:
                log.warning(f"Failed to persist dropped-columns mapping to {OUTPUT_DIR}: {e}")

    if not X_meta_test_preds.empty:
        pred_cols_test = [c for c in X_meta_test_preds.columns if str(c).startswith(pred_prefix)]
        if pred_cols_test:
            if reduced_pred_cols is not None:
                missing_in_test = [c for c in reduced_pred_cols if c not in X_meta_test_preds.columns]
                if missing_in_test:
                    log.warning(f"Test set missing prediction columns (filling 0.0): {missing_in_test}")
                X_meta_test_preds = X_meta_test_preds.reindex(columns=reduced_pred_cols).fillna(0.0)
            else:
                X_meta_test_preds = X_meta_test_preds[pred_cols_test]

    if not X_meta_train_preds.empty:
        X_meta_train_preds.index.name = 'case_id'
    if not X_meta_test_preds.empty:
        X_meta_test_preds.index.name = 'case_id'

    original_train_count = len(X_meta_train_preds) if not X_meta_train_preds.empty else 0
    X_meta_train = X_meta_train_preds.join(indicators, how='inner') if not X_meta_train_preds.empty else pd.DataFrame()
    X_meta_test = X_meta_test_preds.join(indicators, how='inner') if not X_meta_test_preds.empty else pd.DataFrame()
    if original_train_count > 0 and len(X_meta_train) < int(0.9 * original_train_count):
        pct = (len(X_meta_train) / original_train_count) * 100.0
        log.warning(
            f"Meta-join alignment reduced training samples significantly: "
            f"{len(X_meta_train)}/{original_train_count} ({pct:.1f}%)."
        )

    if not X_meta_train.empty:
        X_meta_train = X_meta_train.fillna(0.0)
    if not X_meta_test.empty:
        X_meta_test = X_meta_test.fillna(0.0)

    if X_meta_train.empty:
        log.error("Assembled meta-training set is empty after joining predictions and indicators.")
        return None, None, None, None, None, None

    if X_meta_test.empty:
        log.warning("Assembled meta-test set is empty after joining predictions and indicators.")

    for df_name, df in (('train', X_meta_train), ('test', X_meta_test)):
        if df is not None and not df.empty:
            df.index.name = 'case_id'
            if df.index.duplicated().any():
                dup_count = df.index.duplicated().sum()
                log.warning(f"{dup_count} duplicated case_id(s) found in meta-{df_name}; keeping first occurrence")
                df = df[~df.index.duplicated(keep='first')]
            if df_name == 'train':
                X_meta_train = df
            else:
                X_meta_test = df

    y_meta_train = labels.reindex(X_meta_train.index)
    if y_meta_train.isna().any():
        missing = int(y_meta_train.isna().sum())
        log.warning(f"Dropping {missing} meta-train sample(s) with missing labels after reindexing")
        keep_idx = y_meta_train.dropna().index
        X_meta_train = X_meta_train.loc[keep_idx]
        y_meta_train = y_meta_train.loc[keep_idx]
    y_meta_train = y_meta_train.astype(int)

    if not X_meta_test.empty:
        y_meta_test = labels.reindex(X_meta_test.index)
        if y_meta_test.isna().any():
            missing = int(y_meta_test.isna().sum())
            log.warning(f"Dropping {missing} meta-test sample(s) with missing labels after reindexing")
            keep_idx = y_meta_test.dropna().index
            X_meta_test = X_meta_test.loc[keep_idx]
            y_meta_test = y_meta_test.loc[keep_idx]
        y_meta_test = y_meta_test.astype(int)
    else:
        y_meta_test = pd.Series(dtype=int)

    # Sort deterministically by case_id
    X_meta_train = X_meta_train.sort_index()
    y_meta_train = y_meta_train.reindex(X_meta_train.index)
    if not X_meta_test.empty:
        X_meta_test = X_meta_test.sort_index()
        y_meta_test = y_meta_test.reindex(X_meta_test.index)
        overlap = set(X_meta_train.index).intersection(set(X_meta_test.index))
        if overlap:
            raise ValueError(f"Data leakage detected: {len(overlap)} overlapping case_id(s) between train and test!")

    log.info(f"Meta-training data shape: {X_meta_train.shape}")
    log.info(f"Meta-test data shape: {X_meta_test.shape}")

    # Select base prediction columns strictly by 'pred_' prefix
    base_cols_train = [c for c in X_meta_train.columns if str(c).startswith(pred_prefix)]
    if not base_cols_train:
        raise ValueError("No base prediction columns ('pred_*') found in assembled meta-train dataset.")

    # Sanity-check mask alignment and log real missingness per selected base column
    mask_check_tr = _build_mask_from_indicators(X_meta_train, base_cols_train, indicator_cols)
    if mask_check_tr.shape != (len(X_meta_train), len(base_cols_train)):
        raise ValueError(
            f"Assembled meta-train base_preds shape {(len(X_meta_train), len(base_cols_train))} "
            f"does not match mask shape {mask_check_tr.shape}"
        )
    missing_counts_tr = {
        c: int((mask_check_tr[:, i] == 0.0).sum()) for i, c in enumerate(base_cols_train)
    }
    log.info(f"Missing-entry counts in train mask (0=missing): {missing_counts_tr}")
    if not X_meta_test.empty:
        mask_check_te = _build_mask_from_indicators(X_meta_test, base_cols_train, indicator_cols)
        missing_counts_te = {
            c: int((mask_check_te[:, i] == 0.0).sum()) for i, c in enumerate(base_cols_train)
        }
        log.info(f"Missing-entry counts in test mask  (0=missing): {missing_counts_te}")

    try:
        feats_path = os.path.join(OUTPUT_DIR, 'meta_train_feature_columns.json')
        with open(feats_path, 'w') as fh:
            json.dump(
                {'base_prediction_columns': base_cols_train, 'indicator_columns': indicator_cols},
                fh,
                indent=2,
            )
        log.info(f"Saved meta-train feature columns to {feats_path}")
    except Exception:
        pass

    return X_meta_train, y_meta_train, X_meta_test, y_meta_test, le, indicator_cols


def _build_mask_from_indicators(df, base_cols, indicator_cols):
    """Expand per-datatype inclusion masks (1=present, 0=missing) to align with base_cols."""
    if len(indicator_cols) == 0:
        return _np.ones((len(df), len(base_cols)), dtype=float)

    indicator_map = {}
    for ic in indicator_cols:
        key = ic.replace('is_missing_', '').strip('_').lower()
        indicator_map[key] = ic

    mask_columns = []
    indicators_df = df[indicator_cols].copy() if all(c in df.columns for c in indicator_cols) else None

    for col in base_cols:
        rem = col[len('pred_'):] if col.startswith('pred_') else col
        datatype = rem.split('_', 1)[0].lower()

        ind_col = indicator_map.get(datatype)
        if ind_col is None:
            for k, v in indicator_map.items():
                if datatype in k or k in datatype:
                    ind_col = v
                    break

        if indicators_df is None or ind_col is None or ind_col not in indicators_df.columns:
            # No matching indicator (e.g., 'Transformer' fusion model) -> treat as present (1.0)
            mask_columns.append(_np.ones(len(df), dtype=float))
        else:
            mask_columns.append(indicators_df[ind_col].astype(float).values)

    if mask_columns:
        return _np.column_stack(mask_columns)
    return _np.empty((len(df), 0))


def _resolve_model_spec(model_name):
    """Resolve model name to (class, is_gated)."""
    name = str(model_name)
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown qml_model '{name}'. Valid choices: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name]


def _prepare_model_inputs(df, base_cols, indicator_cols, is_gated, include_indicators_as_qubits=False):
    """Prepare estimator inputs for either gated tuple or non-gated 2D array models."""
    if is_gated:
        X_base = df[base_cols].values.astype(_np.float64)
        X_mask = _build_mask_from_indicators(df, base_cols, indicator_cols)
        if X_base.shape != X_mask.shape:
            raise ValueError(f"Shape mismatch: base_preds {X_base.shape} vs mask {X_mask.shape}")
        return (X_base, X_mask), base_cols
    input_cols = base_cols + (indicator_cols if include_indicators_as_qubits else [])
    X_arr = df[input_cols].values.astype(_np.float64)
    return X_arr, input_cols


def objective(
    trial,
    params,
    X_train,
    y_train,
    X_val,
    y_val,
    n_classes,
    args,
    indicator_cols=None,
    fold_idx=0,
    n_splits=4,
):
    """Run one CV fold evaluation using paired per-fold RNG seeds across configs."""
    fold_seed = int(RANDOM_STATE + fold_idx)
    set_seed(fold_seed)

    log.info(
        f"--- Trial {trial.number} | fold={fold_idx + 1}/{n_splits} "
        f"| seed={fold_seed} | params={json.dumps(params)} ---"
    )

    X_train_df = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train)
    X_val_df = X_val if isinstance(X_val, pd.DataFrame) else pd.DataFrame(X_val)

    model_cls, is_gated = _resolve_model_spec(params['qml_model'])
    base_cols = [c for c in X_train_df.columns if str(c).startswith('pred_')]
    X_fit, input_cols = _prepare_model_inputs(
        X_train_df, base_cols, indicator_cols or [], is_gated, args.include_indicators_as_qubits
    )
    X_eval, _ = _prepare_model_inputs(
        X_val_df, base_cols, indicator_cols or [], is_gated, args.include_indicators_as_qubits
    )
    n_qubits_effective = len(input_cols)

    wandb_name = args.wandb_run_name
    if args.use_wandb and not wandb_name:
        wandb_name = (
            f"meta_{params['qml_model']}_q{n_qubits_effective}_l{params['n_layers']}"
            f"_lr{params['learning_rate']:.4g}_wd{params['weight_decay']:.4g}"
            f"_h{params['hidden_size']}_f{fold_idx}"
        )

    model_params = {
        'n_qubits': n_qubits_effective,
        'n_layers': int(params['n_layers']),
        'learning_rate': float(params['learning_rate']),
        'steps': int(params['steps']),
        'n_classes': n_classes,
        'hidden_size': int(params['hidden_size']),
        'weight_decay': float(params['weight_decay']),
        'verbose': args.verbose,
        'validation_frac': args.validation_frac,
        'validation_frequency': args.validation_frequency,
        'patience': args.patience,
        'use_wandb': args.use_wandb,
        'wandb_project': args.wandb_project,
        'wandb_run_name': wandb_name,
    }

    log.info(
        f"Trial {trial.number} (fold {fold_idx + 1}/{n_splits}): "
        f"model={params['qml_model']} (gated={is_gated}), n_qubits={n_qubits_effective}, "
        f"L={params['n_layers']}, lr={params['learning_rate']}, "
        f"wd={params['weight_decay']}, hidden={params['hidden_size']}"
    )
    model = model_cls(**model_params)
    model.fit(X_fit, y_train.values)

    predictions = model.predict(X_eval)
    metrics = compute_metrics(y_val.values, predictions, n_classes)
    metrics_out = _to_json_safe(metrics)
    log.info(
        f"Trial {trial.number} (fold {fold_idx + 1}/{n_splits}): "
        f"f1_weighted={float(metrics_out['f1_weighted']):.4f}, acc={float(metrics_out['accuracy']):.4f}"
    )

    trial_dir = os.path.join(OUTPUT_DIR, f"trial_{trial.number}")
    os.makedirs(trial_dir, exist_ok=True)
    with open(os.path.join(trial_dir, f"fold_{fold_idx}_metrics.json"), 'w') as fh:
        json.dump({'fold': int(fold_idx), 'seed': fold_seed, **metrics_out}, fh, indent=2)

    return metrics_out


def main():
    parser = argparse.ArgumentParser(
        description="Train or adaptively tune QML meta-learners with zero duplicate configs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  # 12-hour safe adaptive unique tuning (~8.5-9.7h tune + ~0.6-0.9h final train)
  python metalearner.py --mode tune --preds_dir /kaggle/input/datasets/vimalathithand/metain5f \\
      --indicator_file indicator_features.parquet \\
      --tune_models gated_reuploading --minlayers 2 --maxlayers 3 \\
      --lr_choices 0.1 0.25 0.5 --wd_choices 0.0 0.001 0.01 --hidden_choices 8 16 \\
      --n_trials 9 --n_startup_trials 4 --max_tune_hours 8.5 \\
      --steps 61 --validation_frac 0.2 --validation_frequency 15

  # Final train: inherits ALL 5 tuned hyperparameters from best_metalearner_params.json
  python metalearner.py --mode train --preds_dir /kaggle/input/datasets/vimalathithand/metain5f \\
      --indicator_file indicator_features.parquet \\
      --steps 150 --validation_frac 0.2 --validation_frequency 20
        """,
    )

    required = parser.add_argument_group('required arguments')
    required.add_argument('--preds_dir', nargs='+', required=True,
                          help='Directories with base learner predictions (can specify multiple)')
    required.add_argument('--indicator_file', type=str, required=True,
                          help='Parquet file with indicator features and labels')

    mode_args = parser.add_argument_group('operation mode')
    mode_args.add_argument('--mode', type=str, default='train', choices=['train', 'tune'],
                           help='Mode: train final model or tune hyperparameters (default: train)')
    mode_args.add_argument('--n_trials', type=int, default=9,
                           help='Number of unique Optuna trials for tuning; capped to total grid size (default: 9)')
    mode_args.add_argument('--tune_models', nargs='+',
                           choices=list(MODEL_REGISTRY.keys()),
                           default=['gated_standard', 'gated_reuploading'],
                           help='Candidate models to search in tune mode')
    mode_args.add_argument('--skip_cross_validation', action='store_true',
                           help='Reserved flag (4-fold stratified CV is used in tune mode)')

    model_args = parser.add_argument_group('model parameters (override tuned values only when explicitly passed)')
    model_args.add_argument('--meta_model_type', type=str,
                            choices=list(MODEL_REGISTRY.keys()), default=None,
                            help='Meta-learner type: gated_standard, gated_reuploading, standard, or reuploading')
    model_args.add_argument('--meta_n_qubits', type=int, default=None,
                            help='Force number of qubits (default: len(input_cols) = 9 for 3 base learners)')
    model_args.add_argument('--meta_n_layers', type=int, default=None,
                            help='Force number of circuit layers')
    model_args.add_argument('--learning_rate', type=float, default=0.5,
                            help='Learning rate for train mode when not overridden by tuned JSON (default: 0.5)')
    model_args.add_argument('--steps', type=int, default=None,
                            help='Training steps (default: 100)')
    model_args.add_argument('--hidden_size', type=int, default=16,
                            help='Hidden layer size in classical readout (default: 16)')
    model_args.add_argument('--weight_decay', type=float, default=0.0,
                            help='L2 weight decay applied to loss in qml_models.py (default: 0.0)')
    model_args.add_argument('--include_indicators_as_qubits', action='store_true',
                            help='For non-gated models only: encode is_missing_* columns as extra qubits (slow: 2^n statevector)')

    tuning_args = parser.add_argument_group('adaptive unique tuning search space')
    tuning_args.add_argument('--minlayers', type=int, default=2,
                             help='Min circuit layers for tuning search space (default: 2)')
    tuning_args.add_argument('--maxlayers', type=int, default=3,
                             help='Max circuit layers for tuning search space (default: 3)')
    tuning_args.add_argument('--lr_choices', nargs='+', type=float, default=[0.1, 0.25, 0.5],
                             help='Discrete learning_rate choices for tuning (default: 0.1 0.25 0.5)')
    tuning_args.add_argument('--wd_choices', nargs='+', type=float, default=[0.0, 1e-3, 1e-2],
                             help='Discrete weight_decay choices for tuning (default: 0.0 0.001 0.01)')
    tuning_args.add_argument('--hidden_choices', nargs='+', type=int, default=[8, 16],
                             help='Discrete hidden_size choices for tuning (default: 8 16)')
    tuning_args.add_argument('--n_startup_trials', type=int, default=4,
                             help='Random exploration trials before TPE guides sampling (default: 4)')
    tuning_args.add_argument('--max_tune_hours', type=float, default=None,
                             help='Soft tuning wall-clock timeout in hours (checked between trials; e.g., 8.5 for 12h Kaggle cap)')

    train_args = parser.add_argument_group('training configuration')
    train_args.add_argument('--max_training_time', type=float, default=None,
                            help='Max training hours per model fit (overrides --steps)')
    train_args.add_argument('--validation_frequency', type=int, default=25,
                            help='Validation frequency in steps (default: 25)')
    train_args.add_argument('--validation_frac', type=float, default=0.1,
                            help='Fraction of training data for internal validation during QML training (default: 0.1)')
    train_args.add_argument('--patience', type=int, default=None,
                            help='Early stopping patience in validation checks (default: None)')

    checkpoint_args = parser.add_argument_group('checkpointing')
    checkpoint_args.add_argument('--checkpoint_frequency', type=int, default=50,
                                 help='Checkpoint frequency in steps (default: 50)')
    checkpoint_args.add_argument('--keep_last_n', type=int, default=3,
                                 help='Checkpoints to keep (default: 3)')
    checkpoint_args.add_argument('--checkpoint_fallback_dir', type=str, default=None,
                                 help='Alternative checkpoint directory')
    checkpoint_args.add_argument('--resume', type=str, default=None,
                                 choices=['best', 'latest', 'auto'],
                                 help='Resume from checkpoint: best, latest, or auto')

    log_args = parser.add_argument_group('logging')
    log_args.add_argument('--verbose', action='store_true',
                          help='Enable detailed training logs')
    log_args.add_argument('--use_wandb', action='store_true',
                          help='Enable W&B experiment tracking')
    log_args.add_argument('--wandb_project', type=str, default=None,
                          help='W&B project name')
    log_args.add_argument('--wandb_run_name', type=str, default=None,
                          help='W&B run name')

    args = parser.parse_args()

    # Ensure OUTPUT_DIR is writable before assemble_meta_data writes traceability JSONs
    global OUTPUT_DIR
    OUTPUT_DIR = ensure_writable_results_dir(OUTPUT_DIR)
    log.info(f"Using output directory: {OUTPUT_DIR}")

    X_meta_train, y_meta_train, X_meta_test, y_meta_test, le, indicator_cols = assemble_meta_data(
        args.preds_dir, args.indicator_file
    )
    if X_meta_train is None:
        log.critical("Failed to assemble meta-dataset. Exiting.")
        return

    n_classes = len(le.classes_)
    log.info(f"Meta-learner will be trained on {n_classes} classes: {list(le.classes_)}")

    try:
        train_feats_file = os.path.join(OUTPUT_DIR, 'meta_features_train.csv')
        test_feats_file = os.path.join(OUTPUT_DIR, 'meta_features_test.csv')
        X_meta_train.to_csv(train_feats_file, index=True)
        X_meta_test.to_csv(test_feats_file, index=True)
        log.info(f"Saved assembled meta features to '{train_feats_file}' and '{test_feats_file}'")
        log.info(f"Meta-train shape: {X_meta_train.shape}; columns: {list(X_meta_train.columns)}")
    except Exception as e:
        log.error(f"Failed to save assembled meta-features: {e}")

    if args.mode == 'tune':
        candidate_models = list(dict.fromkeys(args.tune_models or ['gated_standard', 'gated_reuploading']))
        min_layers = max(1, int(args.minlayers))
        max_layers = max(min_layers, int(args.maxlayers))
        layer_values = list(range(min_layers, max_layers + 1))
        lr_choices = list(dict.fromkeys(float(x) for x in args.lr_choices))
        wd_choices = list(dict.fromkeys(float(x) for x in args.wd_choices))
        hidden_choices = list(dict.fromkeys(int(x) for x in args.hidden_choices))
        tune_steps = int(args.steps) if args.steps is not None else 100
        n_splits = 4

        search_space = {
            'qml_model': CategoricalDistribution(candidate_models),
            'n_layers': IntDistribution(min_layers, max_layers),
            'learning_rate': CategoricalDistribution(lr_choices),
            'weight_decay': CategoricalDistribution(wd_choices),
            'hidden_size': CategoricalDistribution(hidden_choices),
        }
        total_unique = (
            len(candidate_models)
            * len(layer_values)
            * len(lr_choices)
            * len(wd_choices)
            * len(hidden_choices)
        )
        n_startup = max(1, min(int(args.n_startup_trials), total_unique))

        study_name = 'qml_metalearner_tuning'
        writable_journal_path = ensure_writable_db(TUNING_JOURNAL_FILE)
        log.info(f"Using journal file: {writable_journal_path}")

        tpe_kwargs = {'n_startup_trials': n_startup, 'seed': RANDOM_STATE}
        if 'multivariate' in inspect.signature(optuna.samplers.TPESampler.__init__).parameters:
            tpe_kwargs['multivariate'] = True
        inner_sampler = optuna.samplers.TPESampler(**tpe_kwargs)
        sampler = UniqueAdaptiveSampler(inner_sampler, search_space, max_retries=30, seed=RANDOM_STATE)

        storage = JournalStorage(JournalFileBackend(lock_obj=None, file_path=writable_journal_path))
        study = optuna.create_study(
            direction='maximize',
            study_name=study_name,
            storage=storage,
            sampler=sampler,
            load_if_exists=True,
        )

        # Count unique completed configs inside the current search space
        def _config_key(p):
            return (
                str(p.get('qml_model')),
                int(p.get('n_layers')),
                round(float(p.get('learning_rate')), 12),
                round(float(p.get('weight_decay')), 12),
                int(p.get('hidden_size')),
            )

        required_keys = set(search_space.keys())
        completed_keys = {
            _config_key(t.params)
            for t in study.trials
            if t.state == TrialState.COMPLETE and required_keys.issubset(t.params.keys())
        }
        remaining_unique = max(0, total_unique - len(completed_keys))
        n_to_run = min(int(args.n_trials), remaining_unique)
        timeout_sec = (float(args.max_tune_hours) * 3600.0) if args.max_tune_hours is not None else None

        log.info(
            f"--- Starting Unique Adaptive CV Tuning (TPE + dedup wrapper) ---\n"
            f"  models={candidate_models} | n_layers={layer_values} | lr={lr_choices} | "
            f"wd={wd_choices} | hidden={hidden_choices}\n"
            f"  total_unique_combos={total_unique} | already_done={len(completed_keys)} | "
            f"n_to_run={n_to_run} | n_startup_trials={n_startup} | steps={tune_steps} | "
            f"max_tune_hours={args.max_tune_hours}"
        )
        if int(args.n_trials) > remaining_unique:
            log.info(f"Capping trials from --n_trials={args.n_trials} to {remaining_unique} remaining unique config(s).")

        def cv_objective(trial):
            params = {
                'qml_model': trial.suggest_categorical('qml_model', candidate_models),
                'n_layers': trial.suggest_int('n_layers', min_layers, max_layers),
                'learning_rate': trial.suggest_categorical('learning_rate', lr_choices),
                'weight_decay': trial.suggest_categorical('weight_decay', wd_choices),
                'hidden_size': trial.suggest_categorical('hidden_size', hidden_choices),
                'steps': tune_steps,
            }

            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
            fold_metrics_list = []
            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_meta_train, y_meta_train)):
                fm = objective(
                    trial,
                    params,
                    X_meta_train.iloc[train_idx],
                    y_meta_train.iloc[train_idx],
                    X_meta_train.iloc[val_idx],
                    y_meta_train.iloc[val_idx],
                    n_classes,
                    args,
                    indicator_cols,
                    fold_idx=fold_idx,
                    n_splits=n_splits,
                )
                fold_metrics_list.append({'fold': int(fold_idx), **fm})

            f1_vals = [float(m['f1_weighted']) for m in fold_metrics_list]
            acc_vals = [float(m['accuracy']) for m in fold_metrics_list]
            mean_f1w = float(_np.mean(f1_vals))
            std_f1w = float(_np.std(f1_vals, ddof=1)) if len(f1_vals) > 1 else 0.0
            mean_acc = float(_np.mean(acc_vals))
            std_acc = float(_np.std(acc_vals, ddof=1)) if len(acc_vals) > 1 else 0.0

            cv_summary = {
                'trial_number': int(trial.number),
                'params': params,
                'n_splits': int(n_splits),
                'cv_f1_weighted_mean': mean_f1w,
                'cv_f1_weighted_std': std_f1w,
                'cv_accuracy_mean': mean_acc,
                'cv_accuracy_std': std_acc,
                'folds': fold_metrics_list,
            }
            trial.set_user_attr('cv_summary', _to_json_safe(cv_summary))

            trial_dir = os.path.join(OUTPUT_DIR, f"trial_{trial.number}")
            os.makedirs(trial_dir, exist_ok=True)
            with open(os.path.join(trial_dir, 'metrics.json'), 'w') as fh:
                json.dump(_to_json_safe(cv_summary), fh, indent=2)

            log.info(
                f"=== Trial {trial.number} Complete | {params['qml_model']} L={params['n_layers']} "
                f"lr={params['learning_rate']} wd={params['weight_decay']} h={params['hidden_size']} "
                f"| CV f1_weighted={mean_f1w:.4f} +/- {std_f1w:.4f} "
                f"| CV acc={mean_acc:.4f} +/- {std_acc:.4f} ==="
            )
            return mean_f1w

        if n_to_run > 0:
            t_tune_start = time.time()
            study.optimize(cv_objective, n_trials=n_to_run, timeout=timeout_sec)
            log.info(f"Optimization loop finished in {(time.time() - t_tune_start) / 3600.0:.2f} hrs.")
        else:
            log.warning("No remaining unique configs to run in this search space.")

        # Collect completed trials strictly matching the current search space
        trial_rows = []
        for t in study.trials:
            if t.state != TrialState.COMPLETE or t.value is None:
                continue
            if not required_keys.issubset(t.params.keys()):
                continue
            qm = str(t.params['qml_model'])
            nl = int(t.params['n_layers'])
            lr = float(t.params['learning_rate'])
            wd = float(t.params['weight_decay'])
            hs = int(t.params['hidden_size'])
            if (
                qm not in candidate_models
                or nl not in layer_values
                or round(lr, 12) not in {round(x, 12) for x in lr_choices}
                or round(wd, 12) not in {round(x, 12) for x in wd_choices}
                or hs not in hidden_choices
            ):
                continue
            cv_sum = t.user_attrs.get('cv_summary', {})
            trial_rows.append({
                'trial_number': int(t.number),
                'qml_model': qm,
                'n_layers': nl,
                'learning_rate': lr,
                'weight_decay': wd,
                'hidden_size': hs,
                'cv_f1_weighted': float(t.value),
                'cv_f1_weighted_fold_std': float(cv_sum.get('cv_f1_weighted_std', float('nan'))),
                'cv_accuracy': float(cv_sum.get('cv_accuracy_mean', float('nan'))),
                'cv_accuracy_fold_std': float(cv_sum.get('cv_accuracy_std', float('nan'))),
            })

        if not trial_rows:
            raise RuntimeError(
                f"No completed trials match the requested search space in {writable_journal_path}."
            )

        trials_df = (
            pd.DataFrame(trial_rows)
            .sort_values(
                by=['cv_f1_weighted', 'cv_f1_weighted_fold_std', 'n_layers'],
                ascending=[False, True, True],
                na_position='last',
            )
            .reset_index(drop=True)
        )
        trials_csv = os.path.join(OUTPUT_DIR, 'tuning_trials.csv')
        trials_df.to_csv(trials_csv, index=False)

        best_row = trials_df.iloc[0]
        best_params = {
            'qml_model': str(best_row['qml_model']),
            'n_layers': int(best_row['n_layers']),
            'learning_rate': float(best_row['learning_rate']),
            'weight_decay': float(best_row['weight_decay']),
            'hidden_size': int(best_row['hidden_size']),
        }
        best_score = float(best_row['cv_f1_weighted'])

        log.info("--- Tuning Complete ---")
        log.info("Leaderboard (sorted by CV f1_weighted desc, lower fold std, shallower L):\n" + trials_df.round(4).to_string(index=False))
        log.info(
            f"Best unique config (trial {int(best_row['trial_number'])}): "
            f"{best_params} | CV f1_weighted={best_score:.4f}"
        )

        tuning_meta = {
            'sampler': 'UniqueAdaptiveSampler(TPESampler)',
            'tpe_kwargs': tpe_kwargs,
            'selected_trial_number': int(best_row['trial_number']),
            'selected_params': best_params,
            'selected_cv_f1_weighted': best_score,
            'search_space': {
                'qml_model': candidate_models,
                'n_layers': layer_values,
                'learning_rate': lr_choices,
                'weight_decay': wd_choices,
                'hidden_size': hidden_choices,
            },
            'total_unique_combos': total_unique,
            'n_completed_in_space': int(len(trials_df)),
            'n_splits': n_splits,
            'steps': tune_steps,
            'validation_frac': float(args.validation_frac),
            'validation_frequency': int(args.validation_frequency),
            'max_tune_hours': args.max_tune_hours,
            'random_state': int(RANDOM_STATE),
            'journal_file': str(writable_journal_path),
            'study_name': study_name,
        }
        summary_json_path = os.path.join(OUTPUT_DIR, 'tuning_summary.json')
        with open(summary_json_path, 'w') as fh:
            json.dump(tuning_meta, fh, indent=2)

        params_file = os.path.join(OUTPUT_DIR, 'best_metalearner_params.json')
        with open(params_file, 'w') as f:
            json.dump(best_params, f, indent=4)
        log.info(f"Saved best meta-learner parameters to '{params_file}'")
        log.info(f"Saved leaderboard to '{trials_csv}' and tuning summary to '{summary_json_path}'")

    elif args.mode == 'train':
        log.info("--- Training Final Meta-Learner ---")
        params_path = os.path.join(OUTPUT_DIR, 'best_metalearner_params.json')
        defaults = {
            'qml_model': 'gated_reuploading',
            'n_layers': 3,
            'learning_rate': float(args.learning_rate),
            'weight_decay': float(args.weight_decay),
            'hidden_size': int(args.hidden_size),
            'steps': 100,
        }
        try:
            with open(params_path, 'r') as f:
                loaded = json.load(f)
            params = {**defaults, **loaded}
            log.info(f"Loaded best parameters from '{params_path}': {json.dumps(loaded, indent=2)}")
        except FileNotFoundError:
            log.info(f"No '{params_path}' found; using CLI/default parameters directly.")
            params = dict(defaults)

        # Apply CLI overrides ONLY when the user explicitly passed that flag
        if _flag_passed('--steps') and args.steps is not None:
            params['steps'] = int(args.steps)
        if _flag_passed('--meta_model_type') and args.meta_model_type is not None:
            params['qml_model'] = str(args.meta_model_type)
        if _flag_passed('--meta_n_layers') and args.meta_n_layers is not None:
            params['n_layers'] = int(args.meta_n_layers)
        if _flag_passed('--learning_rate'):
            params['learning_rate'] = float(args.learning_rate)
        if _flag_passed('--weight_decay'):
            params['weight_decay'] = float(args.weight_decay)
        if _flag_passed('--hidden_size'):
            params['hidden_size'] = int(args.hidden_size)

        # Preserve exact choice (do not overwrite non-gated 'standard'/'reuploading')
        model_cls, is_gated = _resolve_model_spec(params['qml_model'])

        base_cols = [c for c in X_meta_train.columns if str(c).startswith('pred_')]
        X_fit, input_cols = _prepare_model_inputs(
            X_meta_train, base_cols, indicator_cols, is_gated, args.include_indicators_as_qubits
        )
        n_qubits = args.meta_n_qubits if args.meta_n_qubits is not None else len(input_cols)
        if not is_gated and args.include_indicators_as_qubits and n_qubits > 12:
            log.warning(
                f"Non-gated model with indicators uses {n_qubits} qubits (statevector size 2^{n_qubits} = {2**n_qubits:,}), "
                "which will likely be very slow on default.qubit CPU simulation."
            )

        checkpoint_dir = (
            os.path.join(OUTPUT_DIR, 'checkpoints_metalearner')
            if (args.max_training_time or args.resume)
            else None
        )
        model_params = {
            'n_qubits': n_qubits,
            'n_layers': int(params['n_layers']),
            'learning_rate': float(params['learning_rate']),
            'steps': int(params['steps']),
            'n_classes': n_classes,
            'hidden_size': int(params['hidden_size']),
            'weight_decay': float(params['weight_decay']),
            'verbose': True,
            'checkpoint_dir': checkpoint_dir,
            'checkpoint_fallback_dir': args.checkpoint_fallback_dir,
            'checkpoint_frequency': args.checkpoint_frequency,
            'keep_last_n': args.keep_last_n,
            'max_training_time': args.max_training_time,
            'validation_frequency': args.validation_frequency,
            'validation_frac': args.validation_frac,
            'patience': args.patience,
            'use_wandb': args.use_wandb,
            'wandb_project': args.wandb_project,
            'wandb_run_name': args.wandb_run_name or (
                f"meta_train_{params['qml_model']}_q{n_qubits}"
                f"_l{params['n_layers']}_lr{params['learning_rate']:.4g}"
                f"_wd{params['weight_decay']:.4g}_h{params['hidden_size']}"
            ),
            'resume': args.resume,
        }

        final_model = model_cls(**model_params)
        log.info(
            f"Training final {params['qml_model']} (class={model_cls.__name__}, gated={is_gated}) "
            f"with {n_qubits} qubits, input_cols={input_cols}"
        )
        log.info(f"Model params: {json.dumps(model_params, indent=2)}")

        t0 = time.time()
        final_model.fit(X_fit, y_meta_train.values)
        elapsed_sec = time.time() - t0

        if hasattr(final_model, 'best_step'):
            best_metric = getattr(final_model, 'best_metric', None)
            best_loss = getattr(final_model, 'best_loss', None)
            loss_note = f", best_loss={best_loss:.4f}" if (best_loss is not None and _np.isfinite(best_loss)) else ""
            # qml_models.py stores the 5-metric average (f1_w, acc, prec_w, rec_w, spec_w)/5 in best_metric
            log.info(
                f"  - Best weights selected at step {final_model.best_step} "
                f"(composite_5metric_val_score={best_metric:.4f}{loss_note}; elapsed={elapsed_sec:.1f}s)"
            )

        model_path = os.path.join(OUTPUT_DIR, 'meta_learner_final.joblib')
        joblib.dump(final_model, model_path)
        log.info(f"Final meta-learner model saved to '{model_path}'")

        columns_path = os.path.join(OUTPUT_DIR, 'meta_learner_columns.json')
        all_columns = list(X_meta_train.columns)
        with open(columns_path, 'w') as fh:
            json.dump(all_columns, fh, indent=2)
        log.info(f"Saved meta-learner column order to '{columns_path}'")

        cfg_path = os.path.join(OUTPUT_DIR, 'meta_model_config.json')
        config_out = {
            'qml_model': params['qml_model'],
            'model_class': model_cls.__name__,
            'is_gated': is_gated,
            'include_indicators_as_qubits': bool(args.include_indicators_as_qubits),
            'n_qubits': n_qubits,
            'n_layers': int(params['n_layers']),
            'learning_rate': float(params['learning_rate']),
            'steps': int(params['steps']),
            'hidden_size': int(params['hidden_size']),
            'weight_decay': float(params['weight_decay']),
            'validation_frac': float(args.validation_frac),
            'validation_frequency': int(args.validation_frequency),
            'random_state': int(RANDOM_STATE),
            'best_step': int(getattr(final_model, 'best_step', 0)),
            'best_composite_5metric_val_score': float(getattr(final_model, 'best_metric', float('nan'))),
            'elapsed_seconds': float(elapsed_sec),
            'preds_dir': list(args.preds_dir),
            'indicator_file': str(args.indicator_file),
            'base_prediction_columns': base_cols,
            'indicator_columns': indicator_cols,
            'model_input_columns': input_cols,
        }
        with open(cfg_path, 'w') as fh:
            json.dump(config_out, fh, indent=2)
        log.info(f"Saved run provenance config to '{cfg_path}'")

        if not X_meta_test.empty:
            log.info("--- Evaluating on Test Set ---")
            X_meta_test_aligned = X_meta_test.reindex(columns=all_columns, fill_value=0.0)
            X_eval_test, _ = _prepare_model_inputs(
                X_meta_test_aligned, base_cols, indicator_cols, is_gated, args.include_indicators_as_qubits
            )

            test_probabilities = _np.asarray(final_model.predict_proba(X_eval_test), dtype=_np.float64)
            test_probabilities = _np.clip(test_probabilities, 1e-12, None)
            test_probabilities = test_probabilities / test_probabilities.sum(axis=1, keepdims=True)
            test_predictions = _np.argmax(test_probabilities, axis=1)

            n_te = len(y_meta_test)
            n_correct = int((test_predictions == y_meta_test.values).sum())
            w_low, w_high = _wilson_ci(n_correct, n_te)
            metrics = compute_metrics(y_meta_test.values, test_predictions, n_classes)
            prob_metrics = _compute_prob_metrics(y_meta_test.values, test_probabilities, n_classes)

            log.info(f"Final Test Accuracy: {metrics['accuracy']:.4f} ({n_correct}/{n_te}) | Wilson 95% CI [{w_low:.4f}, {w_high:.4f}]")
            log.info("Comprehensive Metrics:")
            log.info(f"  Precision (w/m):    {metrics['precision_weighted']:.4f} / {metrics['precision_macro']:.4f}")
            log.info(f"  Recall (w/m):       {metrics['recall_weighted']:.4f} / {metrics['recall_macro']:.4f}")
            log.info(f"  F1 (w/m):           {metrics['f1_weighted']:.4f} / {metrics['f1_macro']:.4f}")
            log.info(f"  Specificity (w/m):  {metrics['specificity_weighted']:.4f} / {metrics['specificity_macro']:.4f}")
            log.info(
                f"  NLL: {prob_metrics['nll']:.4f} (exp(-NLL)={prob_metrics['exp_neg_nll']*100:.1f}%) | "
                f"Brier[0-2]: {prob_metrics['brier_multiclass_0_to_2']:.4f} | "
                f"ECE_5q: {prob_metrics['ece_top_label_5_quantile']:.4f} | "
                f"ECE_10u: {prob_metrics['ece_top_label_10_uniform']:.4f} | "
                f"OvR_ECE_10u: {prob_metrics['ece_ovr_micro_10_uniform']:.4f}"
            )
            if 'roc_auc_micro' in prob_metrics:
                log.info(
                    f"  ROC-AUC micro/macro_ovr: {prob_metrics['roc_auc_micro']:.4f} / {prob_metrics['roc_auc_macro_ovr']:.4f} | "
                    f"AP micro/macro: {prob_metrics['ap_micro']:.4f} / {prob_metrics['ap_macro']:.4f}"
                )

            report = classification_report(
                y_meta_test.values,
                test_predictions,
                labels=list(range(n_classes)),
                target_names=le.classes_,
            )
            log.info("Classification Report:\n" + report)

            import matplotlib.pyplot as plt
            import seaborn as sns

            cm = confusion_matrix(y_meta_test.values, test_predictions, labels=list(range(n_classes)))
            pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(
                os.path.join(OUTPUT_DIR, 'confusion_matrix_raw.csv')
            )
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_norm = _np.divide(
                cm.astype(float), row_sums, out=_np.zeros_like(cm, dtype=float), where=(row_sums != 0)
            )
            pd.DataFrame(cm_norm, index=le.classes_, columns=le.classes_).to_csv(
                os.path.join(OUTPUT_DIR, 'confusion_matrix_normalized.csv')
            )

            for fname, data, fmt, title in [
                ('test_confusion_matrix.png', cm, 'd', f"Test Confusion Matrix ({params['qml_model']})"),
                ('test_confusion_matrix_normalized.png', cm_norm, '.2f', f"Normalized Confusion Matrix ({params['qml_model']})"),
            ]:
                plt.figure(figsize=(10, 8))
                sns.heatmap(data, annot=True, fmt=fmt, cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
                plt.title(title)
                plt.xlabel('Predicted Label')
                plt.ylabel('True Label')
                plt.tight_layout()
                cm_path = os.path.join(OUTPUT_DIR, fname)
                plt.savefig(cm_path)
                plt.close()
                log.info(f"Saved confusion matrix diagram to {cm_path}")

            metrics_json = {
                'qml_model': params['qml_model'],
                'model_class': model_cls.__name__,
                'is_gated': is_gated,
                'n_qubits': n_qubits,
                'n_layers': int(params['n_layers']),
                'learning_rate': float(params['learning_rate']),
                'weight_decay': float(params['weight_decay']),
                'hidden_size': int(params['hidden_size']),
                'n_test': n_te,
                'n_correct': n_correct,
                'accuracy': float(metrics['accuracy']),
                'accuracy_wilson_ci95': [w_low, w_high],
                'precision_macro': float(metrics['precision_macro']),
                'precision_weighted': float(metrics['precision_weighted']),
                'recall_macro': float(metrics['recall_macro']),
                'recall_weighted': float(metrics['recall_weighted']),
                'f1_macro': float(metrics['f1_macro']),
                'f1_weighted': float(metrics['f1_weighted']),
                'specificity_macro': float(metrics['specificity_macro']),
                'specificity_weighted': float(metrics['specificity_weighted']),
                **prob_metrics,
            }
            metrics_path = os.path.join(OUTPUT_DIR, 'test_metrics.json')
            with open(metrics_path, 'w') as f:
                json.dump(metrics_json, f, indent=2)
            log.info(f"Saved comprehensive metrics to {metrics_path}")

            preds_df = pd.DataFrame({
                'case_id': X_meta_test_aligned.index,
                'true_class': le.inverse_transform(y_meta_test.values),
                'predicted_class': le.inverse_transform(test_predictions),
            })
            preds_file = os.path.join(OUTPUT_DIR, 'final_predictions.csv')
            preds_df.to_csv(preds_file, index=False)
            log.info(f"Final predictions saved to '{preds_file}'")

            probs_df = preds_df.copy()
            for class_idx, class_name in enumerate(le.classes_):
                probs_df[f'prob_{class_name}'] = test_probabilities[:, class_idx]
            probs_file = os.path.join(OUTPUT_DIR, 'final_probabilities.csv')
            probs_df.to_csv(probs_file, index=False)
            log.info(f"Final probabilities saved to '{probs_file}'")
        else:
            log.info("--- Skipping Evaluation: Testing is delegated to inference.py ---")


if __name__ == "__main__":
    main()
