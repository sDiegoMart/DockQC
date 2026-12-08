# DockQC

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![AutoDock Vina](https://img.shields.io/badge/Engine-AutoDock%20Vina-orange)](https://vina.scripps.edu/)
[![PyTorch](https://img.shields.io/badge/Rescoring-PyTorch%20%7C%20XGBoost-red?logo=pytorch&logoColor=white)](https://pytorch.org/)

**Automated Python library for protein–ligand docking validation in AutoDock Vina.**

DockQC streamlines redocking validation and protocol benchmarking starting solely from an RCSB PDB identifier. It integrates multi-chain combinatorics, dual receptor charge parameterization (Kollman vs. Gasteiger with explicit 3D polar hydrogens), exhaustiveness calibration sweeps, multi-seed stochastic reproducibility benchmarks, and multi-paradigm pose rescoring across physics-based, machine learning, and deep learning models.

---

## Key Features

- **Automated Structure Preparation:** Fetches structures directly from RCSB PDB, isolates native co-crystallized ligands, evaluates multi-chain combinations, and generates clean `.pdbqt` receptors with explicit 3D polar hydrogens.
- **Dual Charge Parameterization:** Benchmarks **Kollman** versus **Gasteiger** partial charge models to identify optimal electrostatic representation per target.
- **Targeted & Blind Docking Calibration:** Runs automated search-space definitions, exhaustiveness sweeps, and multi-seed stochastic reproducibility tests to minimize RMSD variance.
- **Multi-Paradigm Pose Rescoring:** Re-evaluates docked poses using **AutoDock 4.2** physics, **Vinardo**, **Random Forest / XGBoost**, and **PyTorch** deep learning models.
- **Publication-Grade Diagnostics:** Exports reproducible JSON parameter manifests, CSV benchmark tables, and 300 DPI comparative figures ready for manuscripts.

---

## Repository Structure

```text
DockQC/
├── bin_vina/              # Precompiled AutoDock Vina binaries
├── data/                  # Prepared structures, PDBQTs, CSV benchmarks, and JSON manifests
├── figures/               # Output directory for 300 DPI PNG validation plots
├── scripts/
│   ├── __init__.py        # Public library interface
│   ├── conf.py            # Environment setup & AutoDock Vina binary installer
│   ├── prep_receptor.py   # RCSB download, ligand extraction, chain combos & PDBQT generation
│   ├── docking_engine.py  # Automated targeted & blind redocking validation engine
│   ├── rescoring.py       # AD4.2 physics, Vinardo, RF/XGBoost ML, and PyTorch DL rescorer
│   └── visualizer.py      # Publication-grade (300 DPI) diagnostic figure generator
├── test/                  # Automated unit and integration tests
├── usage.ipynb            # Interactive tutorial and workflow examples
├── requirements.txt       # Python package dependencies
├── LICENSE                # MIT License
└── README.md              # Project documentation
