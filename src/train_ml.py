"""Unified training and evaluation pipeline for eight descriptor-based ML models."""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from hyperopt import fmin, hp, tpe
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from data_utils import (
    FoldPreprocessor,
    compute_metrics,
    extract_descriptors,
    generate_splits,
    load_table,
    summarize_fold_metrics,
)

FOREST_BOUNDS = {
    "n_estimators": ("int", 120, 360),
    "max_depth": ("int", 12, 40),
    "min_samples_leaf": ("int", 1, 6),
    "max_features": ("log", 0.018, 0.10),
}
REG_BOUNDS = {"reg_alpha": ("log", 1e-10, 10.0), "reg_lambda": ("log", 1e-10, 10.0)}
BOOST_BOUNDS = {
    "learning_rate": ("log", 0.02, 0.25),
    "max_depth": ("int", 3, 7),
    "colsample_bytree": ("uniform", 0.25, 0.90),
}

BOUNDS = {
    "RF": FOREST_BOUNDS,
    "SVM": {"C": ("log", 0.1, 100.0), "gamma": ("log", 1e-6, 1e-2)},
    "EXT": FOREST_BOUNDS,
    "GBC": {
        "n_estimators": ("int", 80, 240),
        "max_depth": ("int", 2, 5),
        "learning_rate": ("log", 0.02, 0.25),
        "min_impurity_decrease": ("log", 1e-9, 0.2),
    },
    "XGB": {"n_estimators": ("int", 50, 1000), **BOOST_BOUNDS, **REG_BOUNDS},
    "LGB": {"n_estimators": ("int", 80, 400), "num_leaves": ("int", 8, 64), **BOOST_BOUNDS, **REG_BOUNDS},
    "CAT": {
        "iterations": ("int", 100, 350),
        "depth": ("int", 4, 7),
        "learning_rate": ("log", 0.02, 0.25),
        "l2_leaf_reg": ("log", 0.1, 10.0),
    },
    "MLP": {
        "alpha": ("log", 1e-5, 1.0),
        "learning_rate_init": ("log", 1e-4, 0.005),
        "hidden_layer_sizes": ("int", 48, 192),
    },
}
PURE_CONSENSUS_MEMBERS = ("SVM", "XGB", "LGB", "CAT")


def _search_space(name: str) -> dict:
    space = {}
    for key, (kind, lo, hi) in BOUNDS[name].items():
        label = f"{name}_{key}"
        if kind == "log":
            space[key] = hp.loguniform(label, np.log(lo), np.log(hi))
        elif kind == "int":
            space[key] = hp.quniform(label, lo, hi, 1)
        else:
            space[key] = hp.uniform(label, lo, hi)
    return space


def build_estimator(name: str, params: dict, seed: int, n_jobs: int):
    if name == "RF":
        return RandomForestClassifier(**params, class_weight="balanced", random_state=seed, n_jobs=n_jobs)
    if name == "EXT":
        return ExtraTreesClassifier(**params, class_weight="balanced", random_state=seed, n_jobs=n_jobs)
    if name == "SVM":
        return SVC(**params, probability=True, kernel="rbf", cache_size=512, random_state=seed)
    if name == "GBC":
        return GradientBoostingClassifier(**params, random_state=seed, max_features="sqrt")
    if name == "XGB":
        return XGBClassifier(
            **params, random_state=seed, tree_method="hist", n_jobs=n_jobs, eval_metric="logloss", max_bin=128
        )
    if name == "LGB":
        return LGBMClassifier(
            **params, random_state=seed, deterministic=True, force_col_wise=True, n_jobs=n_jobs, verbosity=-1
        )
    if name == "CAT":
        return CatBoostClassifier(
            **params, random_seed=seed, thread_count=n_jobs, rsm=0.15, verbose=0, allow_writing_files=False
        )
    if name == "MLP":
        return MLPClassifier(**params, random_state=seed, max_iter=300)
    raise ValueError(f"Unsupported model: {name}")


def predict_proba_pos(model, X: np.ndarray, n_jobs: int) -> np.ndarray:
    if isinstance(model, CatBoostClassifier):
        prob = model.predict_proba(X, thread_count=n_jobs)
    elif isinstance(model, (RandomForestClassifier, ExtraTreesClassifier)):
        model.set_params(n_jobs=1)
        try:
            prob = model.predict_proba(X)
        finally:
            model.set_params(n_jobs=n_jobs)
    elif isinstance(model, LGBMClassifier):
        prob = model.predict_proba(pd.DataFrame(X, columns=model.booster_.feature_name()))
    else:
        prob = model.predict_proba(X)
    return np.asarray(prob[:, 1], dtype=float)


def tune_model(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    max_evals: int,
    n_jobs: int,
):
    """Tune hyperparameters on validation ROC-AUC and return the best fitted model."""
    best = None

    def objective(sample):
        nonlocal best
        params = {k: (int(v) if BOUNDS[name][k][0] == "int" else float(v)) for k, v in sample.items()}
        model = build_estimator(name, params, seed, n_jobs)
        model.fit(X_train, y_train)
        val_prob = predict_proba_pos(model, X_val, n_jobs)
        auc = float(roc_auc_score(y_val, val_prob))
        if best is None or auc > best[0]:
            best = (auc, model, params, val_prob)
        return -auc

    fmin(
        objective,
        _search_space(name),
        algo=partial(tpe.suggest, n_startup_jobs=min(5, max_evals)),
        max_evals=max_evals,
        rstate=np.random.default_rng(seed),
        show_progressbar=False,
        verbose=False,
    )
    if best is None:
        raise RuntimeError(f"Tuning failed for {name}")
    return best[1], best[2], best[3], best[0]


def run_pipeline(args: argparse.Namespace) -> None:
    df = load_table(args.train)
    X_all = extract_descriptors(df)
    y_all = df[args.label_col].to_numpy(dtype=int)

    if args.splits is not None:
        splits = json.loads(args.splits.read_text(encoding="utf-8"))
    else:
        splits = generate_splits(df[args.smiles_col].tolist(), y_all, n_repeats=args.n_folds)

    ext_df = load_table(args.external) if args.external else None
    X_ext = extract_descriptors(ext_df) if ext_df is not None else None
    y_ext = ext_df[args.label_col].to_numpy(dtype=int) if ext_df is not None else None

    screen_df = load_table(args.screen) if args.screen else None
    X_screen = extract_descriptors(screen_df) if screen_df is not None else None

    schemes = ["random", "murcko"] if args.scheme == "both" else [args.scheme]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    per_fold_rows = []
    best_params_log = {}
    pred_store: dict[str, np.ndarray] = {}
    ext_fold_probs: dict[tuple[str, str], list[np.ndarray]] = {}
    screen_fold_probs: dict[tuple[str, str], list[np.ndarray]] = {}

    with threadpool_limits(limits=args.n_jobs):
        for scheme in schemes:
            folds = splits[f"{scheme}_80_10_10"][: args.n_folds]
            for fold in folds:
                seed = int(fold["seed"])
                tr, va, te = fold["train"], fold["val"], fold["test"]

                prep = FoldPreprocessor(args.var_threshold, args.corr_threshold).fit(X_all.iloc[tr])
                X_tr = prep.transform(X_all.iloc[tr])
                X_va = prep.transform(X_all.iloc[va])
                X_te = prep.transform(X_all.iloc[te])
                X_ext_f = prep.transform(X_ext) if X_ext is not None else None
                X_scr_f = prep.transform(X_screen) if X_screen is not None else None

                fold_test_probs = {}
                fold_ext_probs = {}
                fold_scr_probs = {}

                for name in args.models:
                    model, params, _, val_auc = tune_model(
                        name, X_tr, y_all[tr], X_va, y_all[va], seed, args.max_evals, args.n_jobs
                    )
                    best_params_log[f"{scheme}_fold{seed}_{name}"] = {"val_auc": val_auc, "params": params}

                    te_prob = predict_proba_pos(model, X_te, args.n_jobs)
                    fold_test_probs[name] = te_prob
                    pred_store[f"{scheme}_fold{seed}_{name}_test"] = te_prob
                    per_fold_rows.append({"split": scheme, "seed": seed, "model": name, **compute_metrics(y_all[te], te_prob)})

                    if X_ext_f is not None:
                        p_ext = predict_proba_pos(model, X_ext_f, args.n_jobs)
                        fold_ext_probs[name] = p_ext
                        ext_fold_probs.setdefault((scheme, name), []).append(p_ext)
                    if X_scr_f is not None:
                        p_scr = predict_proba_pos(model, X_scr_f, args.n_jobs)
                        fold_scr_probs[name] = p_scr
                        screen_fold_probs.setdefault((scheme, name), []).append(p_scr)

                    print(f"[{scheme} seed={seed}] {name}: val_AUC={val_auc:.4f}", flush=True)

                if all(m in fold_test_probs for m in PURE_CONSENSUS_MEMBERS):
                    cons_te = np.mean([fold_test_probs[m] for m in PURE_CONSENSUS_MEMBERS], axis=0)
                    pred_store[f"{scheme}_fold{seed}_consensus_pure4_test"] = cons_te
                    per_fold_rows.append(
                        {"split": scheme, "seed": seed, "model": "consensus_pure4", **compute_metrics(y_all[te], cons_te)}
                    )
                    if X_ext_f is not None:
                        ext_fold_probs.setdefault((scheme, "consensus_pure4"), []).append(
                            np.mean([fold_ext_probs[m] for m in PURE_CONSENSUS_MEMBERS], axis=0)
                        )
                    if X_scr_f is not None:
                        screen_fold_probs.setdefault((scheme, "consensus_pure4"), []).append(
                            np.mean([fold_scr_probs[m] for m in PURE_CONSENSUS_MEMBERS], axis=0)
                        )

    per_fold_df = pd.DataFrame(per_fold_rows)
    per_fold_df.to_csv(args.out_dir / "ml_per_fold_metrics.csv", index=False)
    summarize_fold_metrics(per_fold_df).to_csv(args.out_dir / "ml_summary.csv", index=False)
    (args.out_dir / "ml_best_params.json").write_text(json.dumps(best_params_log, indent=2), encoding="utf-8")

    if y_ext is not None:
        ext_rows = []
        for (scheme, name), plist in ext_fold_probs.items():
            ens_prob = np.mean(plist, axis=0)
            pred_store[f"{scheme}_{name}_external"] = ens_prob
            ext_rows.append({"split": scheme, "model": name, **compute_metrics(y_ext, ens_prob)})
        pd.DataFrame(ext_rows).to_csv(args.out_dir / "ml_external_summary.csv", index=False)

    if screen_df is not None:
        scr_out = screen_df[[c for c in ("MOLECULEID", args.smiles_col) if c in screen_df.columns]].copy()
        for (scheme, name), plist in screen_fold_probs.items():
            ens_prob = np.mean(plist, axis=0)
            pred_store[f"{scheme}_{name}_screen"] = ens_prob
            scr_out[f"{scheme}_{name}_prob"] = ens_prob
        scr_out.to_csv(args.out_dir / "ml_screen_predictions.csv", index=False)

    np.savez_compressed(args.out_dir / "ml_predictions.npz", **pred_store)
    print(f"Done. Results saved to {args.out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train descriptor-based ML models.")
    parser.add_argument("--train", type=Path, required=True, help="Training dataset (.parquet or .csv)")
    parser.add_argument("--splits", type=Path, default=None, help="Optional precomputed splits JSON")
    parser.add_argument("--external", type=Path, default=None, help="Optional external test dataset")
    parser.add_argument("--screen", type=Path, default=None, help="Optional unlabeled screening dataset")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scheme", choices=["random", "murcko", "both"], default="both")
    parser.add_argument("--models", nargs="+", default=list(BOUNDS), choices=list(BOUNDS))
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--max-evals", type=int, default=25)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--var-threshold", type=float, default=0.05)
    parser.add_argument("--corr-threshold", type=float, default=0.95)
    parser.add_argument("--smiles-col", default="SMILES")
    parser.add_argument("--label-col", default="label")
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
