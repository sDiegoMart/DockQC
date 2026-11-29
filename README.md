# DockQC

Automated Python library for protein–ligand docking validation in **AutoDock Vina** featuring multi-chain combinatorics, dual receptor charge parameterization (**Kollman** vs. **Gasteiger** with explicit 3D polar hydrogens), exhaustiveness calibration sweeps, multi-seed stochastic reproducibility benchmarks, and **multi-paradigm pose rescoring** (AutoDock 4.2 physics, Vinardo, Machine Learning, and PyTorch Deep Learning).

## Repository Structure

```text
vina-docking-validator/
├── scripts/
│   ├── __init__.py          # Public library interface
│   ├── conf.py              # Environment setup & precompiled AutoDock Vina binary installer
│   ├── prep_receptor.py     # RCSB download, ligand extraction, chain combos, Kollman & Gasteiger PDBQTs
│   ├── rescoring.py         # AD4.2 physics, Vinardo, Random Forest/XGBoost ML, and PyTorch DL rescorer
│   ├── docking_engine.py    # Automated targeted & blind redocking validation engine
│   └── visualizer.py        # Publication-grade (300 DPI) diagnostic & comparative figure generator
├── figures/                 # Output directory for 300 DPI PNG validation plots
├── tests/                   # Automated unit and integration tests
├── data/                    # Prepared structures, PDBQTs, CSV benchmarks, and JSON parameter manifests
├── requirements.txt         # Python package dependencies
└── README.md                # Documentation

# Quick Start
1. Install Dependencies & AutoDock Vina Binary
Works identically on Linux, Windows, macOS, and Google Colab:

Bash
python scripts/conf.py
2. Validate Any Protein and Generate 300 DPI Figures
Provide only the RCSB PDB ID:

Python
from scripts import validate_protein, generate_validation_figures

# Run full automated preparation, chain/charge benchmark, exhaustiveness sweeps,
# multi-seed reproducibility, and AD4.2 + ML + PyTorch DL rescoring:
results = validate_protein("7D4F")

# Inspect recommended parameters for targeted and blind docking:
print(results["recommended_parameters"])

# Generate all four 300 DPI publication figures in figures/:
figures = generate_validation_figures(results)
3. Structure-Only Preparation (Optional)
If you only need cleaned receptors (primary chain alone + combinations with remaining chains), dual Kollman and Gasteiger .pdbqt files, native ligand .pdbqt, and targeted/blind search boxes:

Python
from scripts import prepare_protein

prep = prepare_protein("6W63")