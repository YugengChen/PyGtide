# PyGTide Source Code

This directory contains the MPI version of the PyGTide global barotropic tide
model used for the archived experiments.

Main entry point:

`main_mpi.py`

Run from the repository root with:

`mpirun -np <N> python src/main_mpi.py configs/config.toml`

Module overview:

`config_mpi.py`: reads TOML configuration files.

`grid_mpi.py`: loads the rotated structured grid, bathymetry, masks, metrics,
and wave-drag tensors.

`forcing_mpi.py`: computes harmonic equilibrium tide forcing and spherical
harmonic self-attraction and loading.

`physics_kernels_mpi.py`: Numba kernels for viscosity, pressure-gradient,
advection, friction, velocity correction, filtering, and diagnostics.

`solver_mpi.py`: matrix-free preconditioned conjugate-gradient solver for the
semi-implicit free-surface system.

`mpi_comm.py`: MPI domain decomposition, halo exchange, gathers, and timing.

`io_mpi.py`: parallel gather-to-root NetCDF output and hot-start loading.

The source code reads all paths from the TOML configuration. Keep paths
relative to the repository root for portable runs.
