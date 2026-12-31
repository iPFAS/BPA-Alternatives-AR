"""Unified training pipeline for GNNs, D-MPNN, hyD-MPNN, hybrid ML, and consensus models."""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
from functools import partial
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from hyperopt import fmin, hp, tpe
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from data_utils import (
    FoldPreprocessor,
    compute_metrics,
    extract_descriptors,
    featurize_smiles,
    generate_splits,
    load_table,
    summarize_fold_metrics,
)
from models_gnn import MODELS, GraphBatcher

HYML_MODELS = ("hySVM", "hyXGB", "hyLGB", "hyCAT")
CONSENSUS_4 = ("hyD-MPNN", "hySVM", "hyXGB", "hyLGB")
CONSENSUS_5 = ("hyD-MPNN", "hySVM", "hyXGB", "hyLGB", "hyCAT")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _choose_device(request: str) -> str:
    if request == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return request


@torch.inference_mode()
def infer_graph(
    model: torch.nn.Module,
    graphs: GraphBatcher,
    ids: np.ndarray,
    device: str,
    desc: np.ndarray | None = None,
    encode: bool = False,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    outputs = []
    for start in range(0, len(ids), batch_size):
        batch = graphs.batch(ids[start : start + batch_size], device, desc)
        outputs.append((model.encode(batch) if encode else model(batch).sigmoid()).cpu())
    return torch.cat(outputs).numpy()


def fit_graph_model(
    name: str,
    graphs: GraphBatcher,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    desc: np.ndarray | None,
    device: str,
    seed: int,
    max_epochs: int = 150,
    patience: int = 30,
    batch_size: int = 64,
):
    """Train a graph classifier with validation ROC-AUC early stopping."""
    _seed_all(seed)
    rng = np.random.default_rng(seed)
    desc_dim = 0 if desc is None else desc.shape[1]
    model = MODELS[name](graphs.atom_dim, graphs.bond_dim, desc_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.BCEWithLogitsLoss()

    best_auc, best_epoch, best_weights = -np.inf, 0, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(train_ids))
        for start in range(0, len(perm), batch_size):
            pos = perm[start : start + batch_size]
            batch = graphs.batch(train_ids[pos], device, desc)
            target = torch.as_tensor(y_train[pos], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        val_prob = infer_graph(model, graphs, val_ids, device, desc, batch_size=batch_size)
        auc = float(roc_auc_score(y_val, val_prob))
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_weights)
    model.eval()
    return model, best_auc, best_epoch


def _rbf_kernel(d2: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * d2)


class _ArrayLGBM(LGBMClassifier):
    def predict_proba(self, X, *args, **kwargs):
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.booster_.feature_name(), copy=False)
        return super().predict_proba(X, *args, **kwargs)


class _PrecomputedRbfSVM:
    def __init__(self, svc: SVC, X_train: np.ndarray, gamma: float):
        self.svc = svc
        self.X_train = X_train
        self.gamma = gamma

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        d2 = euclidean_distances(X, self.X_train, squared=True)
        return self.svc.predict_proba(_rbf_kernel(d2, self.gamma))


def _hyml_space(name: str, width: int) -> dict:
    log = lambda label, lo, hi: hp.loguniform(label, np.log(lo), np.log(hi))
    if name == "hySVM":
        return {"C": log("C", 0.1, 100.0), "gamma": log("gamma", 0.05 / width, 4.0 / width)}
    space = {
        "n_estimators": hp.choice("n_estimators", [64, 96, 128, 160, 192]),
        "max_depth": hp.choice("max_depth", [3, 4, 5, 6]),
        "learning_rate": log("learning_rate", 0.025, 0.25),
    }
    if name == "hyCAT":
        space["l2_leaf_reg"] = log("l2_leaf_reg", 0.1, 10.0)
    else:
        space.update(
            reg_alpha=log("reg_alpha", 1e-5, 1.0),
            reg_lambda=log("reg_lambda", 0.01, 10.0),
            colsample_bytree=hp.uniform("colsample_bytree", 0.5, 1.0),
        )
    return space


def tune_hyml(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    max_evals: int,
    n_jobs: int,
):
    """Tune a hybrid tabular model on combined descriptors and fold-local D-MPNN embeddings."""
    space = _hyml_space(name, X_train.shape[1])
    if name == "hySVM":
        X_train = np.ascontiguousarray(X_train, dtype=np.float64)
        train_d2 = euclidean_distances(X_train, squared=True)
        val_d2 = euclidean_distances(X_val, X_train, squared=True)

    best = None

    def objective(sample):
        nonlocal best
        params = {k: v.item() if isinstance(v, np.generic) else v for k, v in sample.items()}
        if name == "hySVM":
            gamma = float(params["gamma"])
            svc = SVC(kernel="precomputed", C=float(params["C"]), random_state=seed, probability=True)
            svc.fit(_rbf_kernel(train_d2, gamma), y_train)
            prob = svc.predict_proba(_rbf_kernel(val_d2, gamma))[:, 1]
            model = _PrecomputedRbfSVM(svc, X_train, gamma)
        elif name == "hyCAT":
            model = CatBoostClassifier(
                **params, random_seed=seed, thread_count=n_jobs, border_count=64, verbose=False, allow_writing_files=False
            )
            model.fit(X_train, y_train)
            prob = model.predict_proba(X_val)[:, 1]
        elif name == "hyXGB":
            model = XGBClassifier(
                **params, random_state=seed, n_jobs=n_jobs, max_bin=64, tree_method="hist", objective="binary:logistic"
            )
            model.fit(X_train, y_train)
            prob = model.predict_proba(X_val)[:, 1]
        else:
            model = _ArrayLGBM(
                **params,
                random_state=seed,
                n_jobs=n_jobs,
                max_bin=64,
                deterministic=True,
                force_col_wise=True,
                num_leaves=2 ** int(params["max_depth"]),
                verbosity=-1,
            )
            model.fit(X_train, y_train)
            prob = model.predict_proba(X_val)[:, 1]

        auc = float(roc_auc_score(y_val, prob))
        if best is None or auc > best[0]:
            best = (auc, model, params)
        return -auc

    fmin(
        objective,
        space,
        algo=partial(tpe.suggest, n_startup_jobs=min(3, max_evals)),
        max_evals=max_evals,
        rstate=np.random.default_rng(seed),
        show_progressbar=False,
        verbose=False,
    )
    if best is None:
        raise RuntimeError(f"Tuning failed for {name}")
    return best[1], best[2], best[0]


def add_consensus(probs: dict[str, np.ndarray]) -> None:
    """Compute per-sample probability averages for 4-member and 5-member hybrid consensus."""
    if all(m in probs for m in CONSENSUS_4):
        probs["consensus_4hybrid"] = np.mean([probs[m] for m in CONSENSUS_4], axis=0)
    if all(m in probs for m in CONSENSUS_5):
        probs["consensus_5hybrid"] = np.mean([probs[m] for m in CONSENSUS_5], axis=0)


def run_pipeline(args: argparse.Namespace) -> None:
    device = _choose_device(args.device)
    torch.set_num_threads(args.n_jobs)

    train_df = load_table(args.train)
    ext_df = load_table(args.external) if args.external else None
    scr_df = load_table(args.screen) if args.screen else None

    frames = [extract_descriptors(train_df)]
    smiles = train_df[args.smiles_col].tolist()
    n_train = len(train_df)
    y_train_all = train_df[args.label_col].to_numpy(dtype=int)

    ext_ids, y_ext = None, None
    if ext_df is not None:
        ext_ids = np.arange(len(smiles), len(smiles) + len(ext_df), dtype=np.int64)
        frames.append(extract_descriptors(ext_df))
        smiles.extend(ext_df[args.smiles_col].tolist())
        y_ext = ext_df[args.label_col].to_numpy(dtype=int)

    scr_ids = None
    if scr_df is not None:
        scr_ids = np.arange(len(smiles), len(smiles) + len(scr_df), dtype=np.int64)
        frames.append(extract_descriptors(scr_df))
        smiles.extend(scr_df[args.smiles_col].tolist())

    X_concat = pd.concat(frames, ignore_index=True)
    if args.graph_cache and args.graph_cache.exists():
        with np.load(args.graph_cache, allow_pickle=False) as z:
            graphs = GraphBatcher(dict(z))
    else:
        graphs = GraphBatcher(featurize_smiles(smiles))

    if args.splits is not None:
        splits = json.loads(args.splits.read_text(encoding="utf-8"))
    else:
        splits = generate_splits(train_df[args.smiles_col].tolist(), y_train_all, n_repeats=args.n_folds)

    schemes = ["random", "murcko"] if args.scheme == "both" else [args.scheme]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    per_fold_rows = []
    pred_store: dict[str, np.ndarray] = {}
    ext_fold_probs: dict[tuple[str, str], list[np.ndarray]] = {}
    scr_fold_probs: dict[tuple[str, str], list[np.ndarray]] = {}

    with threadpool_limits(limits=args.n_jobs):
        for scheme in schemes:
            for fold in splits[f"{scheme}_80_10_10"][: args.n_folds]:
                seed = int(fold["seed"])
                ids = {k: np.asarray(fold[k], dtype=np.int64) for k in ("train", "val", "test")}
                if ext_ids is not None:
                    ids["external"] = ext_ids
                if scr_ids is not None:
                    ids["screen"] = scr_ids

                prep = FoldPreprocessor(args.var_threshold, args.corr_threshold).fit(X_concat.iloc[ids["train"]])
                scaled_all = prep.transform(X_concat)

                fold_preds: dict[str, dict[str, np.ndarray]] = {k: {} for k in ids if k != "train"}
                embeddings: dict[str, np.ndarray] | None = None

                for name in args.gnn_models:
                    desc = scaled_all if name == "hyD-MPNN" else None
                    model, val_auc, best_ep = fit_graph_model(
                        name,
                        graphs,
                        ids["train"],
                        ids["val"],
                        y_train_all[ids["train"]],
                        y_train_all[ids["val"]],
                        desc,
                        device,
                        seed,
                        max_epochs=args.max_epochs,
                        patience=args.patience,
                        batch_size=args.batch_size,
                    )
                    if name == "D-MPNN":
                        embeddings = {
                            k: infer_graph(model, graphs, row_ids, device, encode=True, batch_size=args.batch_size)
                            for k, row_ids in ids.items()
                        }
                    for part in fold_preds:
                        fold_preds[part][name] = infer_graph(
                            model, graphs, ids[part], device, desc, batch_size=args.batch_size
                        ).astype(float)
                    del model
                    gc.collect()
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    print(f"[{scheme} seed={seed}] {name}: best_ep={best_ep} val_AUC={val_auc:.4f}", flush=True)

                if args.hyml_models and embeddings is not None:
                    joined = {k: np.column_stack((scaled_all[row_ids], embeddings[k])) for k, row_ids in ids.items()}
                    hy_scaler = StandardScaler().fit(joined["train"])
                    merged = {k: hy_scaler.transform(v) for k, v in joined.items()}

                    for name in args.hyml_models:
                        model, _, val_auc = tune_hyml(
                            name,
                            merged["train"],
                            y_train_all[ids["train"]],
                            merged["val"],
                            y_train_all[ids["val"]],
                            seed,
                            args.hyml_max_evals,
                            args.n_jobs,
                        )
                        for part in fold_preds:
                            fold_preds[part][name] = np.asarray(model.predict_proba(merged[part])[:, 1], dtype=float)
                        print(f"[{scheme} seed={seed}] {name}: val_AUC={val_auc:.4f}", flush=True)

                for part in fold_preds:
                    add_consensus(fold_preds[part])

                for model_name, te_prob in fold_preds["test"].items():
                    pred_store[f"{scheme}_fold{seed}_{model_name}_test"] = te_prob
                    per_fold_rows.append(
                        {"split": scheme, "seed": seed, "model": model_name, **compute_metrics(y_train_all[ids["test"]], te_prob)}
                    )
                if "external" in fold_preds:
                    for model_name, p in fold_preds["external"].items():
                        ext_fold_probs.setdefault((scheme, model_name), []).append(p)
                if "screen" in fold_preds:
                    for model_name, p in fold_preds["screen"].items():
                        scr_fold_probs.setdefault((scheme, model_name), []).append(p)

    per_fold_df = pd.DataFrame(per_fold_rows)
    per_fold_df.to_csv(args.out_dir / "hybrid_per_fold_metrics.csv", index=False)
    summarize_fold_metrics(per_fold_df).to_csv(args.out_dir / "hybrid_summary.csv", index=False)

    if y_ext is not None:
        ext_rows = []
        for (scheme, name), plist in ext_fold_probs.items():
            ens_prob = np.mean(plist, axis=0)
            pred_store[f"{scheme}_{name}_external"] = ens_prob
            ext_rows.append({"split": scheme, "model": name, **compute_metrics(y_ext, ens_prob)})
        pd.DataFrame(ext_rows).to_csv(args.out_dir / "hybrid_external_summary.csv", index=False)

    if scr_df is not None:
        scr_out = scr_df[[c for c in ("MOLECULEID", args.smiles_col) if c in scr_df.columns]].copy()
        for (scheme, name), plist in scr_fold_probs.items():
            ens_prob = np.mean(plist, axis=0)
            pred_store[f"{scheme}_{name}_screen"] = ens_prob
            scr_out[f"{scheme}_{name}_prob"] = ens_prob
        scr_out.to_csv(args.out_dir / "hybrid_screen_predictions.csv", index=False)

    np.savez_compressed(args.out_dir / "hybrid_predictions.npz", **pred_store)
    print(f"Done. Results saved to {args.out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GNN, D-MPNN, hyD-MPNN, hybrid ML, and consensus models.")
    parser.add_argument("--train", type=Path, required=True, help="Training dataset (.parquet or .csv)")
    parser.add_argument("--splits", type=Path, default=None, help="Optional precomputed splits JSON")
    parser.add_argument("--graph-cache", type=Path, default=None, help="Optional precomputed graph .npz cache")
    parser.add_argument("--external", type=Path, default=None, help="Optional external test dataset")
    parser.add_argument("--screen", type=Path, default=None, help="Optional unlabeled screening dataset")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scheme", choices=["random", "murcko", "both"], default="both")
    parser.add_argument("--gnn-models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--hyml-models", nargs="*", default=list(HYML_MODELS), choices=list(HYML_MODELS))
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hyml-max-evals", type=int, default=25)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--var-threshold", type=float, default=0.05)
    parser.add_argument("--corr-threshold", type=float, default=0.95)
    parser.add_argument("--smiles-col", default="SMILES")
    parser.add_argument("--label-col", default="label")
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
