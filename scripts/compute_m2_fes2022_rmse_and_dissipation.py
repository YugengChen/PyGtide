#!/usr/bin/env python3
"""Compute PyGTide M2 skill against FES2022b and dissipation statistics.

Purpose
-------
This script generates the manuscript summary table that combines M2 tidal skill
metrics against FES2022b with mean dissipation diagnostics from the PyGTide
experiments. It wraps the base evaluator and replaces the FES2022b
amplitude/phase interpolation with bilinear interpolation of the complex tidal
constant on the native FES grid.

Typical use
-----------
Run the script from the repository root directory:

    python scripts/compute_m2_fes2022_rmse_and_dissipation.py \
        --output-dir <experiment_output_dir> \
        --summary <summary_table.txt> \
        RB_6:6 RB_12:12 RB_30:30 RB_60:60 RR_30:30 GB_30:30 GR_30:30

Inputs expected by the base evaluator
-------------------------------------
* PyGTide experiment outputs under ``<experiment_output_dir>/<experiment>/``.
* ``tide_coords.nc`` and hourly ``tide_frame_*.nc`` files for each experiment.
* FES2022b M2 data and RTopo bathymetry supplied through command-line options
  or the ``FES_M2_FILE`` and ``RTOPO_FILE`` environment variables.

Notes
-----
This file is a lightweight wrapper around ``prepare_fes2022_reference.py``, which
is included in the same directory.
"""

import netCDF4 as nc
import numpy as np
from scipy.interpolate import RegularGridInterpolator

import prepare_fes2022_reference as base


ORIGINAL_PRINT_CONFIGURATION = base.print_configuration


def load_fes_and_bathy_interpolators():
    """Load FES M2 interpolators with bilinear interpolation and keep 0 m shallow-mask handling."""
    print("=" * 60)
    print(">>> LOADING FES2022 & RTOPO... (FES bilinear, shallow > 0 m)", flush=True)

    interpolators = {
        "amp": None,
        "pha": None,
        "bathy": None,
        "bathy_lon_mode": "0360",
    }

    if not base.os.path.exists(base.FES_M2_FILE):
        print(f"CRITICAL ERROR: FES file not found: {base.FES_M2_FILE}")
        base.sys.exit(1)

    try:
        ds_fes = nc.Dataset(base.FES_M2_FILE)
        fes_lat = ds_fes["lat"][:]
        fes_lon = ds_fes["lon"][:]
        amp_raw = ds_fes["amplitude"][:]
        pha_raw = ds_fes["phase"][:]
        ds_fes.close()

        if np.ma.is_masked(amp_raw):
            amp_raw = amp_raw.filled(np.nan)
        if np.ma.is_masked(pha_raw):
            pha_raw = pha_raw.filled(np.nan)

        fes_amp = amp_raw.astype(np.float64) / 100.0
        fes_pha = pha_raw.astype(np.float64)

        if np.any(np.diff(fes_lat) < 0):
            idx = np.argsort(fes_lat)
            fes_lat = fes_lat[idx]
            fes_amp = fes_amp[idx, :]
            fes_pha = fes_pha[idx, :]
        if np.any(np.diff(fes_lon) < 0):
            idx = np.argsort(fes_lon)
            fes_lon = fes_lon[idx]
            fes_amp = fes_amp[:, idx]
            fes_pha = fes_pha[:, idx]

        fes_z = fes_amp * np.exp(1j * np.deg2rad(fes_pha))
        fes_re_pad = np.hstack([fes_z.real, fes_z.real[:, 0:1]])
        fes_im_pad = np.hstack([fes_z.imag, fes_z.imag[:, 0:1]])
        fes_lon_pad = np.append(fes_lon, fes_lon[0] + 360.0)

        re_interp = RegularGridInterpolator(
            (fes_lat, fes_lon_pad),
            fes_re_pad,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        im_interp = RegularGridInterpolator(
            (fes_lat, fes_lon_pad),
            fes_im_pad,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )

        def interp_amp(points):
            re_val = re_interp(points)
            im_val = im_interp(points)
            return np.hypot(re_val, im_val)

        def interp_pha(points):
            re_val = re_interp(points)
            im_val = im_interp(points)
            return np.degrees(np.arctan2(im_val, re_val))

        interpolators["amp"] = interp_amp
        interpolators["pha"] = interp_pha
        print("    FES bilinear interpolators built from complex tidal constants.", flush=True)
    except Exception as exc:
        print(f"CRITICAL ERROR reading FES2022: {exc}")
        base.sys.exit(1)

    if not base.os.path.exists(base.RTOPO_FILE):
        print(f"WARNING: RTopo file not found: {base.RTOPO_FILE}.")
        return interpolators

    try:
        ds_r = nc.Dataset(base.RTOPO_FILE)
        ds_r.set_auto_mask(False)
        rtopo_lat = ds_r["lat"][:]
        rtopo_lon = ds_r["lon"][:]
        topo = ds_r["bedrock_topography"][:]
        ds_r.close()

        hz = -topo.astype(np.float64)
        if np.any(np.diff(rtopo_lat) < 0):
            idx = np.argsort(rtopo_lat)
            rtopo_lat = rtopo_lat[idx]
            hz = hz[idx, :]
        if np.any(np.diff(rtopo_lon) < 0):
            idx = np.argsort(rtopo_lon)
            rtopo_lon = rtopo_lon[idx]
            hz = hz[:, idx]

        interpolators["bathy"] = RegularGridInterpolator(
            (rtopo_lat, rtopo_lon),
            hz,
            method="nearest",
            bounds_error=False,
            fill_value=0.0,
        )
        if float(np.nanmin(rtopo_lon)) < 0.0:
            interpolators["bathy_lon_mode"] = "pm180"
        print("    RTopo bathy interpolator built.", flush=True)
    except Exception as exc:
        print(f"WARNING: failed to load RTopo bathy: {exc}")

    return interpolators


def print_configuration(args):
    ORIGINAL_PRINT_CONFIGURATION(args)
    print(">>> FES interpolation: bilinear on native 1/30° lat/lon grid", flush=True)


base.load_fes_and_bathy_interpolators = load_fes_and_bathy_interpolators
base.print_configuration = print_configuration
main = base.main


if __name__ == "__main__":
    main()
