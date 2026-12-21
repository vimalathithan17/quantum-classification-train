#!/usr/bin/env python3
"""
Leak-free 5-Fold Stratified CV training and ensemble evaluation for
Multimodal Transformer Fusion (TCGA glioma subtype classification).

Key fixes vs. earlier scripts:
  1. Drops SNV by default (96%+ missingness) while allowing explicit --modalities.
  2. Column-mean imputation + StandardScaler are fit strictly on each fold's
     training split (never on val or global_test).
  3. Saves both best_f1.pt (primary/tie-broken by val_loss) and best_loss.pt
     per fold, plus a leak-free fold-level config.json.
  4. Produces true out-of-fold probabilities for all global_train samples
     (train_oof_preds_Transformer.csv) and averaged global_test probabilities
     (test_preds_Transformer.csv) aligned by case_id.
  5. Safe compute_metrics() unpacking (handles both dict and (dict, ...) returns).
  6. Optional multi-seed averaging (--seeds 42 100 2026) and temperature
     scaling fit strictly on OOF probabilities (never on global_test).

Usage:
    python examples/train_transformer_fusion_5fold.py \
        --data_dir /kaggle/input/.../global_train \
        --global_test_dir /kaggle/input/.../global_test \
        --output_dir /kaggle/working/output/fusion_transformer_5fold \
        --modalities GeneExpr miRNA Meth CNV Prot \
        --label_smoothing 0.10 --dropout 0.4 --lr 1e-4 --epochs 200 --patience 30
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent.parent))

from performance_extensions.transformer_fusion import MultimodalFusionClassifier
from utils.metrics_utils import compute_metrics

DEFAULT_MODALITIES = ["GeneExpr", "miRNA", "Meth", "CNV", "Prot"]
METADATA_COLS = {"class", "case_id"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def call_compute_metrics(y_true, y_pred, n_classes: int) -> dict:
    res = compute_metrics(y_true, y_pred, n_classes)
    if isinstance(res, tuple):
        return res[0]
    return res


def resolve_label_encoder(encoder_path: str | None):
    candidates = []
    if encoder_path:
        candidates.append(encoder_path)
    env_dir = os.environ.get("ENCODER_DIR")
    if env_dir:
        candidates.append(os.path.join(env_dir, "label_encoder.joblib"))
    candidates.extend([
        "master_label_encoder/label_encoder.joblib",
        "/kaggle/working/master_label_encoder/label_encoder.joblib",
        "/kaggle/input/datasets/vimalathithan22i272/tcga-global-data-split/kaggle/working/master_label_encoder/label_encoder.joblib",
    ])
    for p in candidates:
        if p and os.path.exists(p):
            return joblib.load(p), Path(p)
    return None, None


def resolve_global_test_dir(data_dir: Path, explicit_test_dir: str | None) -> Path | None:
    if explicit_test_dir and Path(explicit_test_dir).exists():
        return Path(explicit_test_dir)
    env_test = os.environ.get("GLOBAL_TEST_DIR")
    if env_test and Path(env_test).exists():
        return Path(env_test)
    data_str = str(data_dir)
    if "global_train" in data_str:
        guess = Path(data_str.replace("global_train", "global_test"))
        if guess.exists():
            return guess
    guess = data_dir.parent / "global_test"
    if guess.exists():
        return guess
    return None


def load_raw_modalities(data_dir: Path, modalities: list[str], label_encoder=None):
    data = {}
    modality_dims = {}
    labels = None
    case_ids = None

    for mod in modalities:
        fp = data_dir / f"data_{mod}_.parquet"
        if not fp.exists():
            print(f"Warning: {fp} not found, skipping {mod}")
            continue

        df = pd.read_parquet(fp)
        if "case_id" in df.columns:
            df = df.sort_values("case_id").reset_index(drop=True)
            mod_ids = df["case_id"].values
            if case_ids is None:
                case_ids = mod_ids
            elif not np.array_equal(case_ids, mod_ids):
                raise ValueError(f"case_id alignment mismatch in {fp}")
        elif case_ids is None:
            case_ids = np.array([f"sample_{i}" for i in range(len(df))])

        feat_cols = [c for c in df.columns if c not in METADATA_COLS]
        feats = df[feat_cols].values.astype(np.float32)
        feats[~np.isfinite(feats)] = np.nan

        data[mod] = feats
        modality_dims[mod] = feats.shape[1]

        if labels is None and "class" in df.columns:
            raw_y = df["class"].values
            if raw_y.dtype.kind in ("U", "S", "O"):
                if label_encoder is None:
                    raise ValueError("String labels require a master label encoder.")
                raw_y = label_encoder.transform(raw_y)
            labels = raw_y.astype(np.int64)

        print(f"  [{data_dir.name}] {mod}: {feats.shape[0]} samples x {feats.shape[1]} features")

    if not data or labels is None:
        raise ValueError(f"Failed to load modalities/labels from {data_dir}")
    return data, labels, modality_dims, case_ids


def fit_impute_and_scale(train_dict, val_dict, test_dict, modalities):
    """Fit column-mean imputation and StandardScaler strictly on train_dict."""
    tr_out, va_out = {}, {}
    te_out = {} if test_dict is not None else None
    imputers, scalers = {}, {}

    for mod in modalities:
        tr = train_dict[mod].copy()
        va = val_dict[mod].copy()

        col_means = np.nanmean(tr, axis=0)
        col_means = np.nan_to_num(col_means, nan=0.0, posinf=0.0, neginf=0.0)

        for arr in (tr, va):
            nan_mask = ~np.isfinite(arr)
            if nan_mask.any():
                r, c = np.where(nan_mask)
                arr[r, c] = col_means[c]

        scaler = StandardScaler()
        tr_out[mod] = scaler.fit_transform(tr).astype(np.float32)
        va_out[mod] = scaler.transform(va).astype(np.float32)

        if test_dict is not None and mod in test_dict:
            te = test_dict[mod].copy()
            nan_mask = ~np.isfinite(te)
            if nan_mask.any():
                r, c = np.where(nan_mask)
                te[r, c] = col_means[c]
            te_out[mod] = scaler.transform(te).astype(np.float32)

        imputers[mod] = col_means
        scalers[mod] = scaler

    return tr_out, va_out, te_out, imputers, scalers


def slice_dict(data_dict, idx):
    return {k: v[idx] for k, v in data_dict.items()}


def predict_logits_and_probs(model, data_dict, modalities, device, batch_size=64):
    model.eval()
    n_samples = len(next(iter(data_dict.values())))
    logits_list = []
    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            batch = {
                m: torch.from_numpy(data_dict[m][i : i + batch_size]).float().to(device)
                for m in modalities
                if m in data_dict
            }
            logits, _ = model(batch)
            logits_list.append(logits.cpu().numpy())
    logits_arr = np.vstack(logits_list)
    probs_arr = F.softmax(torch.from_numpy(logits_arr), dim=-1).numpy()
    return logits_arr, probs_arr


def fit_temperature_oof(oof_logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on OOF logits to minimize NLL (no test leakage)."""
    logits_t = torch.from_numpy(oof_logits).float()
    labels_t = torch.from_numpy(y_true).long()
    log_temp = torch.zeros(1, requires_grad=True)
    optimizer = optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())


def build_model(modality_dims, num_classes, args, device):
    kwargs = dict(
        modality_dims=modality_dims,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_classes=num_classes,
        dropout=args.dropout,
        use_cls_token=args.use_cls_token,
    )
    if args.dim_feedforward is not None:
        try:
            return MultimodalFusionClassifier(dim_feedforward=args.dim_feedforward, **kwargs).to(device)
        except TypeError:
            print("Warning: MultimodalFusionClassifier does not accept dim_feedforward; using default.")
    return MultimodalFusionClassifier(**kwargs).to(device)


def train_one_fold(
    fold_idx,
    seed,
    train_data,
    train_labels,
    val_data,
    val_labels,
    test_data,
    modalities,
    modality_dims,
    num_classes,
    args,
    device,
    fold_dir,
):
    set_seed(seed + fold_idx * 1000)
    fold_dir.mkdir(parents=True, exist_ok=True)

    tr_scaled, va_scaled, te_scaled, imputers, scalers = fit_impute_and_scale(
        train_data, val_data, test_data, modalities
    )

    model = build_model(modality_dims, num_classes, args, device)

    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    weight_tensor = torch.from_numpy(weights).to(device)

    train_criterion = nn.CrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=args.label_smoothing,
    )
    val_loss_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=1e-6
    )

    n_train = len(train_labels)
    best_f1 = -1.0
    best_f1_loss = float("inf")
    best_loss = float("inf")
    best_epoch_f1 = 0
    best_epoch_loss = 0
    no_improve = 0

    best_f1_state = None
    best_loss_state = None

    for epoch in range(args.epochs):
        model.train()
        perm = np.random.permutation(n_train)
        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size]
            batch = {}
            drop_mod = (
                np.random.choice(modalities)
                if args.modality_dropout > 0 and np.random.rand() < args.modality_dropout
                else None
            )
            for m in modalities:
                x = torch.from_numpy(tr_scaled[m][idx]).float().to(device)
                if m == drop_mod:
                    x = torch.zeros_like(x)
                elif args.input_noise > 0:
                    x = x + args.input_noise * torch.randn_like(x)
                batch[m] = x
            y = torch.from_numpy(train_labels[idx]).long().to(device)

            logits, _ = model(batch)
            loss = train_criterion(logits, y)
            if not torch.isfinite(loss):
                continue

            optimizer.zero_grad()
            loss.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

        val_logits, val_probs = predict_logits_and_probs(
            model, va_scaled, modalities, device, batch_size=args.batch_size
        )
        val_preds = np.argmax(val_probs, axis=-1)
        val_metrics = call_compute_metrics(val_labels, val_preds, num_classes)
        val_f1 = float(val_metrics["f1_weighted"])

        with torch.no_grad():
            val_loss = float(
                val_loss_criterion(
                    torch.from_numpy(val_logits).float(),
                    torch.from_numpy(val_labels).long(),
                ).item()
            )

        scheduler.step(val_loss)

        improved_f1 = (val_f1 > best_f1 + 1e-6) or (
            abs(val_f1 - best_f1) <= 1e-6 and val_loss < best_f1_loss - 1e-4
        )
        if improved_f1:
            best_f1 = val_f1
            best_f1_loss = val_loss
            best_epoch_f1 = epoch + 1
            no_improve = 0
            best_f1_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_f1_state, fold_dir / "best_f1.pt")
        else:
            no_improve += 1

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_epoch_loss = epoch + 1
            best_loss_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_loss_state, fold_dir / "best_loss.pt")

        if args.patience > 0 and no_improve >= args.patience:
            break

    chosen_state = best_loss_state if (args.checkpoint_metric == "loss" and best_loss_state) else best_f1_state
    model.load_state_dict({k: v.to(device) for k, v in chosen_state.items()})
    torch.save(chosen_state, fold_dir / "best_model.pt")

    val_logits, val_probs = predict_logits_and_probs(
        model, va_scaled, modalities, device, batch_size=args.batch_size
    )
    if te_scaled is not None:
        test_logits, test_probs = predict_logits_and_probs(
            model, te_scaled, modalities, device, batch_size=args.batch_size
        )
    else:
        test_logits = test_probs = None

    if args.save_preprocessors:
        joblib.dump({"imputers": imputers, "scalers": scalers}, fold_dir / "preprocessors.joblib")

    config = {
        "modality_dims": modality_dims,
        "embed_dim": args.embed_dim,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "num_classes": num_classes,
        "dropout": args.dropout,
        "use_cls_token": args.use_cls_token,
        "fold": fold_idx,
        "seed": seed,
        "checkpoint_metric": args.checkpoint_metric,
        "best_epoch_f1": best_epoch_f1,
        "best_epoch_loss": best_epoch_loss,
        "best_val_f1_weighted": best_f1,
        "best_val_loss": best_loss,
        "label_smoothing": args.label_smoothing,
    }
    with open(fold_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(
        f"  [Seed {seed} | Fold {fold_idx}] "
        f"best_f1={best_f1:.4f} (ep {best_epoch_f1}) | "
        f"best_loss={best_loss:.4f} (ep {best_epoch_loss}) | saved={args.checkpoint_metric}"
    )
    return val_logits, val_probs, test_logits, test_probs, best_f1


def save_probs_csv(probs: np.ndarray, case_ids, out_path: Path, label_encoder=None) -> None:
    n_classes = probs.shape[1]
    if label_encoder is not None and len(getattr(label_encoder, "classes_", [])) == n_classes:
        cols = [f"pred_Transformer_{c}" for c in label_encoder.classes_]
    else:
        cols = [f"pred_Transformer_{i}" for i in range(n_classes)]
    df = pd.DataFrame(probs, columns=cols)
    df.insert(0, "case_id", case_ids)
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} {df.shape}")


def main():
    parser = argparse.ArgumentParser(description="5-Fold Stratified CV Multimodal Transformer Fusion")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--global_test_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--label_encoder_path", type=str, default=None)
    parser.add_argument("--modalities", type=str, nargs="+", default=DEFAULT_MODALITIES)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dim_feedforward", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--use_cls_token", action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr_patience", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--label_smoothing", type=float, default=0.10)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--input_noise", type=float, default=0.05)
    parser.add_argument("--modality_dropout", type=float, default=0.15)
    parser.add_argument("--checkpoint_metric", type=str, default="f1", choices=["f1", "loss"])
    parser.add_argument("--calibrate_temp", action="store_true", help="Fit OOF temperature scaling")
    parser.add_argument("--save_preprocessors", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    le, le_path = resolve_label_encoder(args.label_encoder_path)
    if le is not None:
        print(f"Loaded label encoder from {le_path}: {list(le.classes_)}")

    data_dir = Path(args.data_dir)
    train_data, train_labels, modality_dims, train_case_ids = load_raw_modalities(
        data_dir, args.modalities, le
    )
    active_mods = list(modality_dims.keys())
    num_classes = len(np.unique(train_labels))

    test_dir = resolve_global_test_dir(data_dir, args.global_test_dir)
    test_data = test_labels = test_case_ids = None
    if test_dir is not None:
        test_data, test_labels, _, test_case_ids = load_raw_modalities(test_dir, active_mods, le)

    n_train = len(train_labels)
    oof_logits_accum = np.zeros((n_train, num_classes), dtype=np.float64)
    oof_probs_accum = np.zeros((n_train, num_classes), dtype=np.float64)
    test_logits_accum = (
        np.zeros((len(test_labels), num_classes), dtype=np.float64)
        if test_data is not None
        else None
    )
    test_probs_accum = (
        np.zeros((len(test_labels), num_classes), dtype=np.float64)
        if test_data is not None
        else None
    )
    fold_scores = []

    for seed in args.seeds:
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n_train), train_labels)):
            run_dir = out_dir / (f"seed_{seed}_fold_{fold}" if len(args.seeds) > 1 else f"fold_{fold}")
            va_logits, va_probs, te_logits, te_probs, score = train_one_fold(
                fold,
                seed,
                slice_dict(train_data, tr_idx),
                train_labels[tr_idx],
                slice_dict(train_data, va_idx),
                train_labels[va_idx],
                test_data,
                active_mods,
                modality_dims,
                num_classes,
                args,
                device,
                run_dir,
            )
            oof_logits_accum[va_idx] += va_logits / len(args.seeds)
            oof_probs_accum[va_idx] += va_probs / len(args.seeds)
            fold_scores.append(score)
            if te_probs is not None:
                denom = args.n_splits * len(args.seeds)
                test_logits_accum += te_logits / denom
                test_probs_accum += te_probs / denom

    oof_preds = np.argmax(oof_probs_accum, axis=-1)
    oof_metrics = call_compute_metrics(train_labels, oof_preds, num_classes)
    oof_acc = accuracy_score(train_labels, oof_preds)
    oof_nll = log_loss(train_labels, np.clip(oof_probs_accum, 1e-7, 1.0 - 1e-7))

    print(f"\nOOF ({n_train} samples): acc={oof_acc:.4f} f1_weighted={oof_metrics['f1_weighted']:.4f} nll={oof_nll:.4f}")
    print(classification_report(train_labels, oof_preds, digits=4))

    save_probs_csv(oof_probs_accum, train_case_ids, out_dir / "train_oof_preds_Transformer.csv", le)
    np.save(out_dir / "train_oof_logits_Transformer.npy", oof_logits_accum)

    temp = 1.0
    if args.calibrate_temp:
        temp = fit_temperature_oof(oof_logits_accum, train_labels)
        print(f"Fitted OOF temperature T={temp:.4f}")
        oof_probs_cal = F.softmax(torch.from_numpy(oof_logits_accum / temp).float(), dim=-1).numpy()
        save_probs_csv(oof_probs_cal, train_case_ids, out_dir / "train_oof_preds_Transformer_cal.csv", le)

    summary = {
        "modalities": active_mods,
        "n_splits": args.n_splits,
        "seeds": args.seeds,
        "checkpoint_metric": args.checkpoint_metric,
        "mean_fold_val_f1": float(np.mean(fold_scores)),
        "std_fold_val_f1": float(np.std(fold_scores)),
        "oof_accuracy": float(oof_acc),
        "oof_f1_weighted": float(oof_metrics["f1_weighted"]),
        "oof_nll": float(oof_nll),
        "temperature": temp,
    }

    with open(out_dir / "oof_metrics.json", "w") as f:
        json.dump({k: v for k, v in oof_metrics.items() if k != "confusion_matrix"}, f, indent=2)

    if test_probs_accum is not None:
        te_preds = np.argmax(test_probs_accum, axis=-1)
        te_metrics = call_compute_metrics(test_labels, te_preds, num_classes)
        te_acc = accuracy_score(test_labels, te_preds)
        te_nll = log_loss(test_labels, np.clip(test_probs_accum, 1e-7, 1.0 - 1e-7))

        print(
            f"\nEnsemble Global Test ({len(test_labels)} samples): "
            f"acc={te_acc:.4f} f1_weighted={te_metrics['f1_weighted']:.4f} nll={te_nll:.4f}"
        )
        print(classification_report(test_labels, te_preds, digits=4))

        save_probs_csv(test_probs_accum, test_case_ids, out_dir / "test_preds_Transformer.csv", le)
        np.save(out_dir / "test_logits_Transformer.npy", test_logits_accum)

        if args.calibrate_temp:
            te_probs_cal = F.softmax(torch.from_numpy(test_logits_accum / temp).float(), dim=-1).numpy()
            save_probs_csv(te_probs_cal, test_case_ids, out_dir / "test_preds_Transformer_cal.csv", le)

        with open(out_dir / "ensemble_test_metrics.json", "w") as f:
            json.dump({k: v for k, v in te_metrics.items() if k != "confusion_matrix"}, f, indent=2)

        summary["ensemble_test_accuracy"] = float(te_acc)
        summary["ensemble_test_f1_weighted"] = float(te_metrics["f1_weighted"])
        summary["ensemble_test_nll"] = float(te_nll)

    with open(out_dir / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()