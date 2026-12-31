"""Dataset loading, canonical random/Murcko splits, preprocessing, and metrics."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

META_COLS = {"SMILES", "MOLECULEID", "label"}


def load_table(path: str | Path) -> pd.DataFrame:
    """Load a tabular dataset from Parquet or CSV."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def extract_descriptors(df: pd.DataFrame, meta_cols: set[str] | None = None) -> pd.DataFrame:
    """Return numeric descriptor columns after removing metadata and label columns."""
    exclude = META_COLS if meta_cols is None else set(meta_cols)
    cols = [c for c in df.columns if c not in exclude]
    return df.loc[:, cols]


def deduplicate_by_inchikey(train_smiles: list[str], ext_smiles: list[str]) -> np.ndarray:
    """Return a boolean mask selecting external molecules absent from training SMILES."""
    from rdkit import Chem

    def to_key(smi: str) -> str:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi!r}")
        return Chem.MolToInchiKey(mol)

    train_keys = {to_key(s) for s in train_smiles}
    return np.array([to_key(s) not in train_keys for s in ext_smiles], dtype=bool)


def _murcko_partition(
    groups: dict[str, list[int]], seed: int, sizes: tuple[int, int, int]
) -> tuple[list[int], list[int], list[int]]:
    """Assign whole Murcko scaffold groups to train/val/test without scaffold overlap."""
    rng = random.Random(seed)
    buckets = list(groups.values())
    rng.shuffle(buckets)
    n_val = sizes[1]
    # Place large scaffolds first, medium scaffolds next, and singletons last to match capacities.
    buckets.sort(key=lambda b: 0 if len(b) > n_val else 2 if len(b) == 1 else 1)
    parts: list[list[int]] = [[], [], []]
    for bucket in buckets:
        gaps = [cap - len(p) for cap, p in zip(sizes, parts)]
        slot = max(range(3), key=gaps.__getitem__)
        parts[slot].extend(bucket)
    return tuple(sorted(p) for p in parts)


def generate_splits(
    smiles: list[str],
    y: np.ndarray,
    n_repeats: int = 10,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
) -> dict:
    """Generate repeated stratified random and Murcko scaffold 8:1:1 splits."""
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

    n = len(y)
    n_val = round(n * val_frac)
    n_test = round(n * test_frac)
    n_train = n - n_val - n_test
    sizes = (n_train, n_val, n_test)
    ids = np.arange(n)

    scaffolds = [MurckoScaffoldSmiles(smiles=s, includeChirality=False) for s in smiles]
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, scaf in enumerate(scaffolds):
        groups[scaf].append(idx)

    result = {"index_base": 0, "n": n, "random_80_10_10": [], "murcko_80_10_10": []}
    for seed in range(n_repeats):
        tr, rest = train_test_split(ids, test_size=n_val + n_test, stratify=y, random_state=seed)
        va, te = train_test_split(rest, test_size=n_test, stratify=y[rest], random_state=seed)
        result["random_80_10_10"].append(
            {"seed": seed, "train": sorted(map(int, tr)), "val": sorted(map(int, va)), "test": sorted(map(int, te))}
        )
        m_tr, m_va, m_te = _murcko_partition(groups, seed, sizes)
        result["murcko_80_10_10"].append({"seed": seed, "train": m_tr, "val": m_va, "test": m_te})
    return result


class FoldPreprocessor:
    """Training-fold descriptor variance filter, correlation filter, and Z-score scaler."""

    def __init__(self, var_threshold: float = 0.05, corr_threshold: float = 0.95):
        self.var_threshold = var_threshold
        self.corr_threshold = corr_threshold

    def fit(self, X_train: pd.DataFrame) -> "FoldPreprocessor":
        if not isinstance(X_train, pd.DataFrame) or X_train.empty:
            raise ValueError("X_train must be a non-empty DataFrame.")
        if not np.isfinite(X_train.to_numpy(dtype=np.float64)).all():
            raise ValueError("Non-finite descriptor values in X_train.")

        var = X_train.var(axis=0, ddof=1)
        cols = var.index[var > self.var_threshold]
        if len(cols) == 0:
            raise ValueError("No descriptors passed the variance threshold.")

        corr = np.atleast_2d(np.corrcoef(X_train.loc[:, cols].to_numpy(dtype=np.float64), rowvar=False))
        dropped = np.triu(np.abs(corr) >= self.corr_threshold, k=1).any(axis=0)
        kept = cols[~dropped].tolist()

        scaler = StandardScaler().fit(np.asfortranarray(X_train.loc[:, kept], dtype=np.float64))
        self.input_cols_ = X_train.columns.copy()
        self.kept_cols_ = kept
        self.feature_names_out_ = [c.replace("[", "").replace("]", "") for c in kept]
        self.scaler_ = scaler
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "scaler_"):
            raise RuntimeError("Call fit() before transform().")
        if not X.columns.equals(self.input_cols_):
            raise ValueError("Descriptor columns do not match fitted schema.")
        arr = X.loc[:, self.kept_cols_].to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite descriptor values at transform.")
        return np.ascontiguousarray(self.scaler_.transform(arr))


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute binary classification metrics from true labels and predicted probabilities."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    two_class = len(np.unique(y_true)) == 2
    return {
        "ACC": float(accuracy_score(y_true, y_pred)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)) if two_class else float("nan"),
        "AP": float(average_precision_score(y_true, y_prob)) if two_class else float("nan"),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }


def summarize_fold_metrics(df: pd.DataFrame, group_cols: tuple[str, ...] = ("split", "model")) -> pd.DataFrame:
    """Aggregate per-fold metrics into mean and sample SD (ddof=1)."""
    metric_cols = ["ACC", "ROC_AUC", "AP", "F1", "MCC"]
    rows = []
    for keys, grp in df.groupby(list(group_cols), sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["n_folds"] = len(grp)
        for col in metric_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_sd"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _one_hot_encoder(values):
    keys = tuple(values)
    basis = np.eye(len(keys) + 1, dtype=np.float32).tolist()
    lookup = dict(zip(keys, basis[:-1]))
    return lambda key: lookup.get(key, basis[-1])


_ATOM_NUM = _one_hot_encoder(range(1, 119))
_DEGREE = _one_hot_encoder(range(6))
_CHARGE = _one_hot_encoder(range(-2, 3))
_CHIRALITY = _one_hot_encoder(("CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER"))
_HYDROGENS = _one_hot_encoder(range(5))
_HYBRID = _one_hot_encoder(("SP", "SP2", "SP3", "SP3D", "SP3D2"))
_BOND_TYPE = _one_hot_encoder(("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"))
_STEREO = _one_hot_encoder(("STEREONONE", "STEREOANY", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS"))


def featurize_smiles(smiles: list[str]) -> dict[str, np.ndarray]:
    """Convert SMILES strings into CSR-packed graph tensors (151-dim atom, 14-dim bond)."""
    from rdkit import Chem

    atoms, bonds, pairs = [], [], []
    node_ptr, edge_ptr = [0], [0]
    for idx, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid SMILES at row {idx}: {smi!r}")
        start = node_ptr[-1]
        atoms.append(
            np.asarray(
                [
                    _ATOM_NUM(a.GetAtomicNum())
                    + _DEGREE(a.GetTotalDegree())
                    + _CHARGE(a.GetFormalCharge())
                    + _CHIRALITY(str(a.GetChiralTag()))
                    + _HYDROGENS(a.GetTotalNumHs())
                    + _HYBRID(str(a.GetHybridization()))
                    + [float(a.GetIsAromatic()), a.GetMass() / 100.0]
                    for a in mol.GetAtoms()
                ],
                dtype=np.float32,
            )
        )
        for bond in mol.GetBonds():
            u, v = start + bond.GetBeginAtomIdx(), start + bond.GetEndAtomIdx()
            pairs.extend(((u, v), (v, u)))
            bonds.append(
                _BOND_TYPE(str(bond.GetBondType()))
                + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
                + _STEREO(str(bond.GetStereo()))
            )
        node_ptr.append(start + mol.GetNumAtoms())
        edge_ptr.append(len(pairs))

    return {
        "x": np.concatenate(atoms),
        "edge_index": np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T.copy(),
        "edge_attr": np.repeat(np.asarray(bonds, dtype=np.float32).reshape(-1, 14), 2, axis=0),
        "rev_edge_idx": np.arange(len(pairs), dtype=np.int64) ^ 1,
        "node_ptr": np.asarray(node_ptr, dtype=np.int64),
        "edge_ptr": np.asarray(edge_ptr, dtype=np.int64),
        "smiles": np.asarray(smiles, dtype=np.str_),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate canonical splits and optional molecular graph cache.")
    parser.add_argument("--input", type=Path, required=True, help="Training dataset (.parquet or .csv)")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="Extra tables appended to graph cache")
    parser.add_argument("--out", type=Path, required=True, help="Output path for splits JSON")
    parser.add_argument("--graph-out", type=Path, default=None, help="Optional output path for graph .npz cache")
    parser.add_argument("--smiles-col", default="SMILES")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    df = load_table(args.input)
    smiles = df[args.smiles_col].tolist()
    splits = generate_splits(smiles, df[args.label_col].to_numpy(dtype=int), n_repeats=args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(splits, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Saved {args.repeats} random + {args.repeats} Murcko splits for {len(df)} molecules -> {args.out}")

    if args.graph_out is not None:
        all_smiles = list(smiles)
        for path in args.extra:
            all_smiles.extend(load_table(path)[args.smiles_col].tolist())
        args.graph_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.graph_out, **featurize_smiles(all_smiles))
        print(f"Saved graph cache for {len(all_smiles)} molecules -> {args.graph_out}")


if __name__ == "__main__":
    main()
