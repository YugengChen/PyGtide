# PyGTide v1.0

PyGTide is a Python/MPI global barotropic tide model on a rotated-pole
latitude-longitude grid, with a semi-implicit free-surface solver,
self-attraction and loading (SAL), and parameterised internal-tide wave drag.

This repository contains the PyGTide source code, configuration template,
documentation, and FES2022b evaluation scripts used for the global M2 tide
experiments archived with the manuscript.

## Input Data

The large model input files (`mesh/`, `bathymetry/`, `drag/`) and the
processed diagnostic files (`diagnostics/`) are not stored in this repository.
They are available from Zenodo:

https://doi.org/10.5281/zenodo.19691372

Download the archive and place these directories in the repository root, so
that the relative paths in `configs/config.toml` and `experiments.tsv` resolve.
The small load Love-number table (`love_numbers/`) is included here.

## Directory Layout

`src/`: PyGTide MPI source code.

`configs/`: A portable configuration template.

`mesh/`: Structured rotated-grid mesh files for the resolution hierarchy (Zenodo).

`bathymetry/`: Bathymetry and ice-cavity geometry files for the experiments (Zenodo).

`drag/`: Internal-tide wave-drag tensor files for the experiments (Zenodo).

`love_numbers/`: PREM-based load Love-number table used by the SAL operator.

`diagnostics/`: Processed vector-error and dissipation diagnostic files used in
the manuscript analysis (Zenodo).

`scripts/`: FES2022b evaluation and summary-table scripts.

`environment.yaml`: Conda environment specification inferred from the source
code and analysis-script dependencies.

`experiments.tsv`: Mapping between experiment IDs, files, resolution, time
step, and geometry source.

`DATA_PROVENANCE.md`: Source-data and method provenance.

`RUNNING.md`: Environment setup and run examples.

`LICENSE`: Code and data reuse terms.

`CITATION.cff` and `CITATION.md`: Citation guidance.

`MANIFEST.tsv` and `checksums.sha256`: File inventory and integrity checksums.

## Quick Start

Commands below assume the current working directory is the repository root.

Create the environment:

```bash
conda env create -f environment.yaml
conda activate pygtide-open-data
```

Run a configured experiment after replacing the placeholders in `configs/config.toml`:

```bash
mpirun -np <N> python src/main_mpi.py configs/config.toml
```

The general template `configs/config.toml` contains placeholders:

```toml
GRID_FILE  = "mesh/<mesh_file>.nc"
BATHY_FILE = "bathymetry/<bathymetry_file>.nc"
DRAG_FILE  = "drag/<drag_file>.nc"
```

Replace these placeholders using `experiments.tsv` before running the template.

## Manuscript Experiment Time Steps

The manuscript experiments used:

```text
1/6 deg:  30 s
1/12 deg: 30 s
1/30 deg: 5 s
1/60 deg: 2 s
```

## Load Love Numbers

`love_numbers/PREM-LLNs-truncated.dat` contains PREM-based load Love-number
components through spherical-harmonic degree 5000. The columns are:

`n, h, l, k, nl, nk`

The table corresponds to the PREM load Love-number dataset of Wang et al. (2012)
and to the file distributed as
`gravity_toolkit/data/PREM-LLNs-truncated.dat` in `gravity-toolkit` (Sutterley
et al., 2025). PyGTide uses the vertical-displacement and gravitational-potential
load Love-number components to construct the SAL kernel; the SAL calculation
itself is truncated at `L_max = 1024`.

SHA256:

`60fc3361c99d1ee751008663caf31861ca27f9b001b00785e5c4a2de25a16c66`

## Evaluation Against FES2022b

The FES2022b reference product is not redistributed here. To rerun the
evaluation script, obtain the official FES2022b M2 file and an RTopo bathymetry
file for the deep/shallow mask, then run:

```bash
python scripts/compute_m2_fes2022_rmse_and_dissipation.py \
    --output-dir output \
    --summary diagnostics/rmse_summary_fes_m2.txt \
    --fes-m2-file <path_to_fes2022b_m2_file> \
    --rtopo-file <path_to_rtopo_bedrock_file> \
    RB_6:6 RB_12:12 RB_30:30 RB_60:60 RR_30:30 GB_30:30 GR_30:30
```

See `RUNNING.md` for more details.

## Citation

PyGTide v1.0 is the model code used in the following article. If you use
PyGTide, please cite:

Chen, Y., & Lohmann, G. (2026). PyGTide: Effects of horizontal resolution and
Antarctic ice-shelf cavity geometry on global M2 tide accuracy. *Journal of
Advances in Modeling Earth Systems*, 18, e2026MS006017.
https://doi.org/10.1029/2026MS006017

If you use the archived input and output data, please also cite the Zenodo
dataset (https://doi.org/10.5281/zenodo.19691372). See `CITATION.md` and
`CITATION.cff` for these and the source-data citations.

## Integrity Checks

`MANIFEST.tsv` and `checksums.sha256` describe the complete Zenodo archive.
After downloading the archive, verify file integrity with:

```bash
sha256sum -c checksums.sha256
```

The checksums of the documentation, configuration and code files refer to the
archived versions. Repository versions of `README.md`, `RUNNING.md`,
`configs/config.toml`, `src/README.md`, `src/config_mpi.py` and the two
`scripts/` files differ in comments, documentation and default settings only;
the model and evaluation algorithms are unchanged.
