# Running PyGTide From This Package

Commands below assume the current working directory is the repository root (with the Zenodo input directories in place).

## Create the Environment

```bash
conda env create -f environment.yaml
conda activate pygtide-open-data
```

On HPC systems, `mpi4py`, HDF5, and NetCDF should be built against the MPI stack
used by `mpirun` or `srun`. If your site provides MPI-enabled Python modules,
use those instead of the generic conda packages.

Avoid mixing a system `netCDF4` build with an incompatible NumPy version. The
provided environment pins `numpy<2` to match widely used NetCDF/Python binary
stacks.

## Run a Configuration

The template `configs/config.toml` contains placeholders. Replace
`<mesh_file>`, `<bathymetry_file>`, and `<drag_file>` before running it.

```bash
mpirun -np <N> python src/main_mpi.py configs/config.toml
```

On a Slurm system, use the site-specific MPI launcher, for example:

```bash
srun --nodes=<nodes> --ntasks-per-node=<tasks> python src/main_mpi.py configs/config.toml
```

The manuscript experiments used the following time steps:

```text
1/6 deg:  30 s
1/12 deg: 30 s
1/30 deg: 5 s
1/60 deg: 2 s
```

The full experiment/file mapping is provided in `experiments.tsv`.

## Run the FES2022b Evaluation Script

The evaluation script requires external FES2022b M2 and RTopo bathymetry files.
These products are not redistributed in this package.

Example:

```bash
python scripts/compute_m2_fes2022_rmse_and_dissipation.py \
    --output-dir output \
    --summary diagnostics/rmse_summary_fes_m2.txt \
    --fes-m2-file <path_to_fes2022b_m2_file> \
    --rtopo-file <path_to_rtopo_bedrock_file> \
    RB_6:6 RB_12:12 RB_30:30 RB_60:60 RR_30:30 GB_30:30 GR_30:30
```

The base evaluator `scripts/prepare_fes2022_reference.py` is included and is
imported by the wrapper script.

## File Integrity

Use `checksums.sha256` or `MANIFEST.tsv` to verify downloaded files:

```bash
sha256sum -c checksums.sha256
```
