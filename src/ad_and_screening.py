"""Applicability domain (Euclidean & Tanimoto) and joint ML + docking screening."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

from data_utils import extract_descriptors, load_table


def _morgan_fps(smiles: list[str], radius: int = 2, n_bits: int = 1024):
    from rdkit import Chem
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    gen = GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=False)
    fps = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi!r}")
        fps.append(gen.GetFingerprint(Chem.AddHs(mol)))
    return fps


def _euclidean_ad(X_train: np.ndarray, X_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler().fit(X_train)
    keep = scaler.var_ > 0
    a = np.ascontiguousarray(scaler.transform(X_train)[:, keep])
    b = np.ascontiguousarray(scaler.transform(X_query)[:, keep])
    dt = euclidean_distances(a)
    np.fill_diagonal(dt, 0.0)
    train_mean_d = dt.sum(axis=1) / (len(a) - 1)
    query_mean_d = euclidean_distances(b, a).mean(axis=1)
    return train_mean_d, query_mean_d


def run_ad(args: argparse.Namespace) -> None:
    from rdkit import DataStructs

    train_df = load_table(args.train)
    X_train_all = extract_descriptors(train_df).to_numpy(dtype=np.float64)
    train_fps = _morgan_fps(train_df[args.smiles_col].tolist())
    splits = json.loads(args.splits.read_text(encoding="utf-8"))

    query_sets: list[tuple[str, np.ndarray, list]] = []
    for qpath in args.queries:
        qdf = load_table(qpath)
        query_sets.append((qpath.stem, extract_descriptors(qdf).to_numpy(dtype=np.float64), _morgan_fps(qdf[args.smiles_col].tolist())))

    schemes = ["random", "murcko"] if args.scheme == "both" else [args.scheme]
    rows = []
    for scheme in schemes:
        for fold in splits[f"{scheme}_80_10_10"][: args.n_folds]:
            seed = int(fold["seed"])
            tr_idx = np.asarray(fold["train"], dtype=int)
            te_idx = np.asarray(fold["test"], dtype=int)
            ref_fps = [train_fps[i] for i in tr_idx]

            cohorts = [("test", X_train_all[te_idx], [train_fps[i] for i in te_idx]), *query_sets]
            for name, X_q, q_fps in cohorts:
                tr_d, q_d = _euclidean_ad(X_train_all[tr_idx], X_q)
                z_bound = float(tr_d.mean() + args.z_factor * tr_d.std(ddof=0))
                max_sim = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps)) for fp in q_fps])

                policies = {
                    f"Euclidean_Z{args.z_factor:g}": (q_d <= z_bound),
                    "Euclidean_range": (q_d >= tr_d.min()) & (q_d <= tr_d.max()),
                }
                for t in args.tanimoto_thresholds:
                    policies[f"Tanimoto_{t:.2f}"] = max_sim >= t

                for rule, inside in policies.items():
                    n_in = int(inside.sum())
                    rows.append(
                        {
                            "split": scheme,
                            "seed": seed,
                            "dataset": name,
                            "rule": rule,
                            "n": len(inside),
                            "n_in": n_in,
                            "coverage_pct": 100.0 * n_in / len(inside),
                        }
                    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_split = pd.DataFrame(rows)
    by_split.to_csv(args.out_dir / "ad_by_split.csv", index=False)
    summary = (
        by_split.groupby(["split", "dataset", "rule", "n"], sort=False)["coverage_pct"]
        .agg(mean_coverage_pct="mean", sd_coverage_pct="std")
        .reset_index()
    )
    summary.to_csv(args.out_dir / "ad_summary.csv", index=False)
    print(f"Saved AD tables -> {args.out_dir}")


def run_screening(args: argparse.Namespace) -> None:
    ml_df = load_table(args.ml_preds)
    if args.ml_col in ml_df.columns:
        vals = ml_df[args.ml_col].to_numpy(dtype=float)
        ml_calls = (vals >= args.prob_threshold).astype(int) if vals.max() <= 1.0 and vals.min() >= 0.0 and not np.isin(vals, [0, 1]).all() else vals.astype(int)
    else:
        raise ValueError(f"Column {args.ml_col!r} not found in {args.ml_preds}")

    dock_path = args.docking
    dock_df = pd.read_excel(dock_path) if dock_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(dock_path)
    score_cols = [c for c in dock_df.columns if c != dock_df.columns[0]][: args.n_runs]

    bpa_scores = None
    id_col = dock_df.columns[0]
    bpa_mask = dock_df[id_col].astype(str).str.contains("BPA", case=False, na=False)
    if bpa_mask.any():
        bpa_scores = dock_df.loc[bpa_mask, score_cols].iloc[0].to_numpy(dtype=float)
        cand_df = dock_df.loc[pd.to_numeric(dock_df[id_col], errors="coerce").notna()].reset_index(drop=True)
    else:
        cand_df = dock_df.reset_index(drop=True)

    scores = cand_df[score_cols].to_numpy(dtype=float)
    if len(scores) != len(ml_calls):
        raise ValueError(f"Row mismatch: ML has {len(ml_calls)} rows, docking has {len(scores)} rows.")

    rules: dict[str, np.ndarray] = {"fixed": np.full(scores.shape[1], args.fixed_threshold, dtype=float)}
    if bpa_scores is not None:
        rules["bpa_mean"] = np.full(scores.shape[1], float(np.mean(bpa_scores)), dtype=float)
        rules["bpa_paired"] = bpa_scores

    selected = list(rules) if args.rule == "all" else [args.rule]
    summary_rows = []
    for rule in selected:
        if rule not in rules:
            raise ValueError(f"Rule {rule!r} requires a BPA reference row in the docking file.")
        thresholds = rules[rule]
        dock_calls = (scores > thresholds[None, :]).astype(int)
        for run_idx in range(scores.shape[1]):
            d = dock_calls[:, run_idx]
            both_pos = int(((ml_calls == 1) & (d == 1)).sum())
            suspected = int((ml_calls != d).sum())
            both_neg = int(((ml_calls == 0) & (d == 0)).sum())
            summary_rows.append(
                {
                    "rule": rule,
                    "run": run_idx + 1,
                    "threshold": float(thresholds[run_idx]),
                    "both_active": both_pos,
                    "suspected_discordant": suspected,
                    "both_inactive": both_neg,
                    "active_or_suspected_pct": 100.0 * (both_pos + suspected) / len(ml_calls),
                }
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(args.out_dir / "screening_summary.csv", index=False)
    print(f"Saved screening summary -> {args.out_dir / 'screening_summary.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Applicability domain and joint ML + docking screening.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ad = sub.add_parser("ad", help="Compute Euclidean and Tanimoto applicability domain coverage.")
    p_ad.add_argument("--train", type=Path, required=True)
    p_ad.add_argument("--splits", type=Path, required=True)
    p_ad.add_argument("--queries", type=Path, nargs="*", default=[])
    p_ad.add_argument("--out-dir", type=Path, required=True)
    p_ad.add_argument("--scheme", choices=["random", "murcko", "both"], default="both")
    p_ad.add_argument("--n-folds", type=int, default=10)
    p_ad.add_argument("--z-factor", type=float, default=0.5)
    p_ad.add_argument("--tanimoto-thresholds", type=float, nargs="+", default=[0.30, 0.35, 0.40, 0.45])
    p_ad.add_argument("--smiles-col", default="SMILES")

    p_scr = sub.add_parser("screening", help="Joint ML + docking RF-score screening.")
    p_scr.add_argument("--ml-preds", type=Path, required=True)
    p_scr.add_argument("--docking", type=Path, required=True)
    p_scr.add_argument("--out-dir", type=Path, required=True)
    p_scr.add_argument("--ml-col", default="ml_prob")
    p_scr.add_argument("--prob-threshold", type=float, default=0.5)
    p_scr.add_argument("--rule", choices=["fixed", "bpa_mean", "bpa_paired", "all"], default="all")
    p_scr.add_argument("--fixed-threshold", type=float, default=6.2)
    p_scr.add_argument("--n-runs", type=int, default=5)

    args = parser.parse_args()
    if args.cmd == "ad":
        run_ad(args)
    else:
        run_screening(args)


if __name__ == "__main__":
    main()
