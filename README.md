# BPA-Alternatives-AR

Code implementation for *"Screening of the Antagonistic Activity of Potential Bisphenol A Alternatives Towards the Androgen Receptor Using Machine Learning and Molecular Dynamics Simulation"* (*Environ. Sci. Technol.* 2024, 58, 6, 2817–2829; DOI: [10.1021/acs.est.3c09779](https://doi.org/10.1021/acs.est.3c09779)) by Zeguo Yang, Ling Wang, Ying Yang, Xudi Pang, Yuzhen Sun, Yong Liang, and Huiming Cao\*.

![model_framework](./Process_diagram.jpg)

---

## Updates

- Unified traditional ML (`RF`, `SVM`, `EXT`, `GBC`, `XGB`, `LGB`, `CAT`, `MLP`) and pure-PyTorch graph/hybrid models (`GCN`, `GAT`, `AFP`, `MPNN`, `D-MPNN`, `hyD-MPNN`, `hySVM`, `hyXGB`, `hyLGB`, `hyCAT`, consensus) under a single dependency list.
- Added standalone utilities for applicability domain (Euclidean distance and Morgan Tanimoto similarity) and joint ML–docking screening.
- Excluded large binaries, checkpoints, and data tables to keep this branch lightweight; input files can be prepared from the published Supporting Information or obtained from branch `main`.
- For reproduction and reuse, please refer to the latest implementation in this default branch (main).
---

## Repository Structure

```text
.
├── src/
│   ├── data_utils.py          # Data I/O, dataset splitting, preprocessing, graph featurization, metrics
│   ├── train_ml.py            # Descriptor-based ML models and consensus
│   ├── models_gnn.py          # Pure-PyTorch GCN, GAT, AFP, MPNN, D-MPNN, hyD-MPNN
│   ├── train_hybrid.py        # Graph, hybrid ML, and consensus training
│   └── ad_and_screening.py    # Applicability domain and ML–docking screening
├── requirements.txt
├── Process_diagram.jpg
├── LICENSE
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

> Note: `src/data_utils.py` and `src/ad_and_screening.py` require RDKit (no PyTorch), while `src/train_ml.py` and `src/train_hybrid.py` can run without RDKit once `splits.json` and `graphs.npz` are precomputed.

---

## Quick Start

Input tables (`.csv` or `.parquet`) should contain `SMILES`, `MOLECULEID`, `label` (binary `0/1`, omitted for unlabeled screening sets), and molecular descriptor columns.

```bash
# 1. Generate splits and precompute molecular graphs
python src/data_utils.py \
  --input train.parquet \
  --extra external.parquet screen.parquet \
  --out outputs/splits.json \
  --graph-out outputs/graphs.npz

# 2. Train descriptor-based ML models
python src/train_ml.py \
  --train train.parquet \
  --splits outputs/splits.json \
  --external external.parquet \
  --screen screen.parquet \
  --out-dir outputs/ml

# 3. Train GNN, hybrid, and consensus models
python src/train_hybrid.py \
  --train train.parquet \
  --splits outputs/splits.json \
  --graph-cache outputs/graphs.npz \
  --external external.parquet \
  --screen screen.parquet \
  --out-dir outputs/hybrid \
  --device auto

# 4. Applicability domain and joint ML–docking screening
python src/ad_and_screening.py ad \
  --train train.parquet \
  --splits outputs/splits.json \
  --queries external.parquet screen.parquet \
  --out-dir outputs/ad

python src/ad_and_screening.py screening \
  --ml-preds outputs/hybrid/hybrid_screen_predictions.csv \
  --ml-col random_consensus_4hybrid_prob \
  --docking docking_scores.xlsx \
  --out-dir outputs/screening
```

---

## Related Work

This code builds upon:
- [DGL-LifeSci: An Open-Source Toolkit for Deep Learning on Graphs in Life Science](https://pubs.acs.org/doi/10.1021/acsomega.1c04017)
- [D-MPNN: Analyzing Learned Molecular Representations for Property Prediction](https://pubs.acs.org/doi/full/10.1021/acs.jcim.9b00237)
- Our previous work: [Investigation of the Binding Fraction of PFAS in Human Plasma and Underlying Mechanisms Based on Machine Learning and Molecular Dynamics Simulation](https://pubs.acs.org/doi/10.1021/acs.est.2c04400)
