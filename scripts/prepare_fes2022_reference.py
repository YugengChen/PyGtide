#!/usr/bin/env python3
"""Base evaluator for PyGTide M2 skill against FES2022b and mean dissipation.

Imported by ``compute_m2_fes2022_rmse_and_dissipation.py``, which replaces the
FES2022b interpolation with bilinear interpolation of the complex tidal
constant. Run the wrapper, not this module, to reproduce the manuscript values.
"""

import argparse
import glob
import os
import re
import sys
from datetime import datetime

import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

# ================= Configuration =================
# Default experiment list (the manuscript experiments in experiments.tsv);
# override on the command line with EXP_NAME:RES entries.
DEFAULT_EXP_LIST = {
    "RB_6": 6,
    "RB_12": 12,
    "RB_30": 30,
    "RB_60": 60,
    "RR_30": 30,
    "GB_30": 30,
    "GR_30": 30,
}
EXP_LIST = dict(DEFAULT_EXP_LIST)

BASE_OUTPUT_DIR = "output"
FRAME_PATTERN = "tide_frame_*.nc"
CHK_PATTERN = "tide_chk_*.nc"
COORD_FILENAME = "tide_coords.nc"
SUMMARY_FILENAME = "rmse_summary_fes_m2.txt"
EXPERIMENTS_TABLE = os.environ.get("PYGTIDE_EXPERIMENTS_TABLE", "experiments.tsv")

START_TIME_STR = "2024-01-01 00:00:00"
WINDOW_HOURS = 25.0
TARGET_DAY = 10.0

FES_M2_FILE = os.environ.get("FES_M2_FILE", "external/fes2022/m2_fes2022.nc")
RTOPO_FILE = os.environ.get("RTOPO_FILE", "external/rtopo/RTopo_bedrock_topography.nc")
GRID_FILE_TEMPLATE = os.environ.get("PYGTIDE_GRID_TEMPLATE", "mesh/mesh_1_{resolution}deg.nc")

CHUNK_SIZE_LAT_MAX = int(os.environ.get("FES_CHUNK_SIZE_LAT_MAX", "100"))
TARGET_CHUNK_GB = float(os.environ.get("FES_TARGET_CHUNK_GB", "0.6"))

M2_FREQ_CPH = 28.9841042
DISSIP_FILL_THRESHOLD = 1.0e10
SUMMARY_FLOAT_COLUMNS = (
    "Amp_Deep",
    "Amp_Shal",
    "Pha_Deep",
    "Pha_Shal",
    "Vec_Deep",
    "Vec_Shal",
    "Bot_TW",
    "Wave_TW",
    "Visc_TW",
    "Total_TW",
)


def parse_experiment_spec(spec):
    if ":" not in spec:
        raise ValueError(
            f"Invalid experiment spec '{spec}'. Expected EXP_NAME:RES, for example RB_30:30."
        )

    exp_name, resolution_text = spec.rsplit(":", 1)
    exp_name = exp_name.strip()
    if not exp_name:
        raise ValueError(f"Invalid experiment spec '{spec}': empty experiment name.")

    try:
        resolution = int(resolution_text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid experiment spec '{spec}': resolution '{resolution_text}' is not an integer."
        ) from exc

    if resolution not in (6, 12, 30, 60):
        raise ValueError(
            f"Invalid experiment spec '{spec}': resolution must be one of 6/12/30/60."
        )
    return exp_name, resolution


def load_experiment_specs_from_file(path):
    specs = []
    with open(path, "r", encoding="utf-8") as fobj:
        for raw_line in fobj:
            line = raw_line.split("#", 1)[0].strip()
            if line:
                specs.append(line)
    return specs


def build_experiment_list(cli_specs, specs_file):
    raw_specs = []
    if specs_file:
        raw_specs.extend(load_experiment_specs_from_file(specs_file))
    raw_specs.extend(cli_specs)

    if not raw_specs:
        return dict(DEFAULT_EXP_LIST)

    exp_list = {}
    for spec in raw_specs:
        exp_name, resolution = parse_experiment_spec(spec)
        exp_list[exp_name] = resolution
    return exp_list


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generic FES2022 M2 harmonic analysis plus mean dissipation statistics "
            "for one or more experiments. "
            "Experiments are given as EXP_NAME:RES, for example RB_30:30."
        )
    )
    parser.add_argument(
        "experiments",
        nargs="*",
        help="Experiment specs in EXP_NAME:RES form.",
    )
    parser.add_argument(
        "--experiments-file",
        help="Optional text file containing one EXP_NAME:RES entry per line.",
    )
    parser.add_argument(
        "--summary",
        default=SUMMARY_FILENAME,
        help=f"Summary table filename. Default: {SUMMARY_FILENAME}",
    )
    parser.add_argument(
        "--output-dir",
        default=BASE_OUTPUT_DIR,
        help=f"Base output directory. Default: {BASE_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--start-time",
        default=START_TIME_STR,
        help=f"Analysis start time string. Default: {START_TIME_STR}",
    )
    parser.add_argument(
        "--window-hours",
        type=float,
        default=WINDOW_HOURS,
        help=f"Harmonic-fit window length in hours. Default: {WINDOW_HOURS}",
    )
    parser.add_argument(
        "--target-day",
        type=float,
        default=TARGET_DAY,
        help=f"Target day counted from first model sample. Default: {TARGET_DAY}",
    )
    parser.add_argument(
        "--fes-m2-file",
        default=FES_M2_FILE,
        help=f"FES2022 M2 file. Default: {FES_M2_FILE}",
    )
    parser.add_argument(
        "--rtopo-file",
        default=RTOPO_FILE,
        help=f"RTopo bathymetry file. Default: {RTOPO_FILE}",
    )
    parser.add_argument(
        "--chunk-size-lat-max",
        type=int,
        default=CHUNK_SIZE_LAT_MAX,
        help=f"Upper bound on chunk rows. Default: {CHUNK_SIZE_LAT_MAX}",
    )
    parser.add_argument(
        "--target-chunk-gb",
        type=float,
        default=TARGET_CHUNK_GB,
        help=f"Target in-memory chunk size in GB. Default: {TARGET_CHUNK_GB}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved configuration and exit without analysis.",
    )
    parser.add_argument(
        "--error-components-only",
        action="store_true",
        help=(
            "Deprecated and ignored. The script now always outputs deep/shallow "
            "vector, amplitude, phase RMSE together with dissipation statistics."
        ),
    )
    return parser.parse_args()


def load_grid_area_weight(grid_resolution):
    """Load area weights from the rotated-grid mesh file; return None on failure."""
    grid_file = GRID_FILE_TEMPLATE.format(resolution=grid_resolution)

    print("=" * 60)
    print(f">>> LOADING ROTATED GRID AREA WEIGHTS (1/{grid_resolution} deg)...", flush=True)

    if not os.path.exists(grid_file):
        print(f"WARNING: Grid file not found: {grid_file}")
        print("         Falling back to cos(lat_true).")
        return None, False

    try:
        with xr.open_dataset(grid_file) as ds:
            if "area_eta" in ds:
                area = ds["area_eta"].values.astype(np.float64)
                mean_area = np.nanmean(area)
                area_weight_2d = area / mean_area
                print(f"    Loaded area_eta. Shape={area_weight_2d.shape}, Mean={mean_area:.3e}")
                return area_weight_2d, True

            if "lat_rot" in ds:
                lat_rot = ds["lat_rot"].values.astype(np.float64)
                area_weight_2d = np.cos(np.deg2rad(lat_rot))
                print(f"    Loaded lat_rot. Shape={area_weight_2d.shape}")
                return area_weight_2d, True

            print("WARNING: Grid file has neither area_eta nor lat_rot.")
            print("         Falling back to cos(lat_true).")
            return None, False
    except Exception as exc:
        print(f"WARNING: Failed to load grid weight: {exc}")
        print("         Falling back to cos(lat_true).")
        return None, False


def load_grid_area_eta(grid_resolution):
    """Load the true cell area from the mesh file for the dissipation integral (TW)."""
    grid_file = GRID_FILE_TEMPLATE.format(resolution=grid_resolution)

    if not os.path.exists(grid_file):
        raise FileNotFoundError(f"Grid file not found: {grid_file}")

    with xr.open_dataset(grid_file) as ds:
        if "area_eta" not in ds:
            raise KeyError(f"'area_eta' not found in {grid_file}")
        area_eta = ds["area_eta"].values.astype(np.float64)
    return area_eta


def calculate_astronomy_numpy(start_time_str):
    """Compute the M2 astronomical argument V0 and nodal corrections f and u."""
    print(f">>> [Astronomy] Calculating V0 for M2 at {start_time_str}", flush=True)
    t_obj = datetime.strptime(start_time_str, "%Y-%m-%d %H:%M:%S")

    def get_jd(dt):
        y, m, d = dt.year, dt.month, dt.day
        hh, mm, ss = dt.hour, dt.minute, dt.second
        if m <= 2:
            y -= 1
            m += 12
        a = int(y / 100)
        b = 2 - a + int(a / 4)
        jd_day = int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + b - 1524.5
        jd_time = (hh + mm / 60.0 + ss / 3600.0) / 24.0
        return jd_day + jd_time

    jd = get_jd(t_obj)
    t_century = (jd - 2451545.0) / 36525.0

    s_deg = 218.3164 + 481267.8812 * t_century
    h_deg = 280.4665 + 36000.7698 * t_century

    dt_0h = t_obj.replace(hour=0, minute=0, second=0, microsecond=0)
    t_0h = (get_jd(dt_0h) - 2451545.0) / 36525.0
    gmst_0h_sec = 24110.54841 + 8640184.812866 * t_0h + 0.093104 * t_0h**2
    seconds_of_day = t_obj.hour * 3600 + t_obj.minute * 60 + t_obj.second
    gmst_sec = gmst_0h_sec + seconds_of_day * 1.00273790935
    gmst_rad = (gmst_sec % 86400.0) / 86400.0 * 2.0 * np.pi

    s_rad = np.deg2rad(s_deg % 360.0)
    h_rad = np.deg2rad(h_deg % 360.0)

    v0_rad = 2.0 * (gmst_rad + h_rad - s_rad)
    v0_deg = np.degrees(v0_rad) % 360.0

    f_val = 1.0
    u_deg = 0.0
    print(f"    [Astronomy] V0={v0_deg:.4f}, f={f_val:.4f}, u={u_deg:.4f}", flush=True)
    return v0_deg, f_val, u_deg


def load_fes_and_bathy_interpolators():
    """Build FES M2 and RTopo depth interpolators."""
    print("=" * 60)
    print(">>> LOADING FES2022 & RTOPO...", flush=True)

    interpolators = {
        "amp": None,
        "pha": None,
        "bathy": None,
        "bathy_lon_mode": "0360",
    }

    if not os.path.exists(FES_M2_FILE):
        print(f"CRITICAL ERROR: FES file not found: {FES_M2_FILE}")
        sys.exit(1)

    try:
        ds_fes = nc.Dataset(FES_M2_FILE)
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

        fes_amp_pad = np.hstack([fes_amp, fes_amp[:, 0:1]])
        fes_pha_pad = np.hstack([fes_pha, fes_pha[:, 0:1]])
        fes_lon_pad = np.append(fes_lon, fes_lon[0] + 360.0)

        interpolators["amp"] = RegularGridInterpolator(
            (fes_lat, fes_lon_pad),
            fes_amp_pad,
            method="nearest",
            bounds_error=False,
            fill_value=np.nan,
        )
        interpolators["pha"] = RegularGridInterpolator(
            (fes_lat, fes_lon_pad),
            fes_pha_pad,
            method="nearest",
            bounds_error=False,
            fill_value=np.nan,
        )
        print("    FES interpolators built.", flush=True)
    except Exception as exc:
        print(f"CRITICAL ERROR reading FES2022: {exc}")
        sys.exit(1)

    if not os.path.exists(RTOPO_FILE):
        print(f"WARNING: RTopo file not found: {RTOPO_FILE}.")
        return interpolators

    try:
        ds_r = nc.Dataset(RTOPO_FILE)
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
        print("    RTopo interpolator built.", flush=True)
    except Exception as exc:
        print(f"WARNING: failed to build RTopo interpolator: {exc}")

    return interpolators


def normalize_longitudes(lon_values, mode):
    """Normalize longitudes to the longitude convention of the target grid."""
    if mode == "pm180":
        lon_norm = ((lon_values + 180.0) % 360.0) - 180.0
        lon_norm[np.isclose(lon_norm, -180.0) & (lon_values > 0.0)] = 180.0
        return lon_norm
    return np.mod(lon_values, 360.0)


def _read_bathy_file_from_config(config_path):
    with open(config_path, "r", encoding="utf-8") as fobj:
        text = fobj.read()

    section = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if section != "paths":
            continue

        match = re.match(r'^BATHY_FILE\s*=\s*"([^"]+)"\s*$', line)
        if match:
            bathy_file = match.group(1)
            break
    else:
        return None

    if not os.path.isabs(bathy_file):
        bathy_file = os.path.normpath(os.path.join(os.path.dirname(config_path), bathy_file))
    return bathy_file


def resolve_experiment_bathy_file(exp_name, grid_resolution):
    """Resolve the BATHY_FILE used by an experiment.

    Search order: configuration files in the experiment output directory
    (``config*.toml_backup``, ``config*.toml``), then the bathymetry column of
    ``experiments.tsv``.
    """
    exp_dir = os.path.join(BASE_OUTPUT_DIR, exp_name)
    config_candidates = sorted(glob.glob(os.path.join(exp_dir, "config*.toml_backup")))
    config_candidates.extend(sorted(glob.glob(os.path.join(exp_dir, "config*.toml"))))

    seen = set()
    for config_path in config_candidates:
        if "*" in config_path:
            expanded = sorted(glob.glob(config_path))
        else:
            expanded = [config_path]
        for candidate in expanded:
            if candidate in seen:
                continue
            seen.add(candidate)
            try:
                bathy_file = _read_bathy_file_from_config(candidate)
            except Exception as exc:
                print(f"WARNING: Failed to parse config for bathy path: {candidate} ({exc})")
                continue

            if not bathy_file:
                continue
            if os.path.exists(bathy_file):
                return bathy_file, candidate
            print(f"WARNING: Bathy file from config does not exist: {bathy_file}")

    if os.path.exists(EXPERIMENTS_TABLE):
        try:
            table = pd.read_csv(EXPERIMENTS_TABLE, sep="\t")
            row = table.loc[table["experiment_id"] == exp_name]
            if not row.empty:
                bathy_file = str(row["bathymetry_file"].iloc[0])
                if os.path.exists(bathy_file):
                    return bathy_file, EXPERIMENTS_TABLE
                print(f"WARNING: Bathy file from {EXPERIMENTS_TABLE} does not exist: {bathy_file}")
        except Exception as exc:
            print(f"WARNING: Failed to read {EXPERIMENTS_TABLE}: {exc}")

    return None, None


def load_model_wet_mask_from_hb(bathy_file):
    """Build the model wet-point mask (h_b > 0) from the static bathymetry file."""
    print("=" * 60)
    print(f">>> LOADING MODEL WET MASK FROM h_b: {bathy_file}", flush=True)

    with nc.Dataset(bathy_file) as ds:
        ds.set_auto_mask(False)
        if "h_b" not in ds.variables:
            raise KeyError(f"'h_b' not found in {bathy_file}")
        h_b = ds.variables["h_b"][:]

    wet_mask = np.asarray(h_b > 0.0, dtype=bool)
    wet_fraction = float(np.mean(wet_mask))
    print(f"    Wet mask shape={wet_mask.shape}, wet fraction={wet_fraction:.4f}", flush=True)
    return wet_mask


def suggest_chunk_size_lat(n_time, nx):
    """Estimate the number of grid rows per chunk from nt and nx."""
    bytes_per_lat = n_time * nx * 8
    target_bytes = int(TARGET_CHUNK_GB * (1024 ** 3))
    if bytes_per_lat <= 0:
        return 1
    estimated = max(1, target_bytes // bytes_per_lat)
    return int(max(1, min(CHUNK_SIZE_LAT_MAX, estimated)))


def load_selected_frame_datasets(frame_files):
    """Open tide_frame files and keep only the fit window ending at the target day."""
    datasets = []
    try:
        time_values = []

        for fpath in frame_files:
            ds = nc.Dataset(fpath)
            ds.set_auto_mask(False)
            datasets.append(ds)
            time_values.append(float(ds.variables["time"][0]))

        t_vals = np.asarray(time_values, dtype=np.float64)
        order = np.argsort(t_vals, kind="stable")
        if not np.all(order == np.arange(len(order))):
            datasets = [datasets[i] for i in order]
            t_vals = t_vals[order]

        if t_vals.size == 0:
            return [], np.empty(0, dtype=np.float64), np.nan, np.nan, np.nan

        t_start_data = float(t_vals[0])
        t_slice_end = min(t_start_data + TARGET_DAY * 86400.0, float(t_vals[-1]))
        t_slice_start = max(t_start_data, t_slice_end - WINDOW_HOURS * 3600.0)
        keep_mask = (t_vals >= t_slice_start) & (t_vals <= t_slice_end)

        selected = []
        for idx, ds in enumerate(datasets):
            if keep_mask[idx]:
                selected.append(ds)
            else:
                ds.close()

        return selected, t_vals[keep_mask], t_slice_start, t_slice_end, t_start_data
    except Exception:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass
        raise


def load_selected_chk_datasets(chk_files):
    """Open tide_chk files and keep only the fit window ending at the target day."""
    datasets = []
    try:
        sample_table = []

        for file_index, fpath in enumerate(chk_files):
            ds = nc.Dataset(fpath)
            ds.set_auto_mask(False)
            datasets.append(ds)
            time_values = np.asarray(ds.variables["time"][:], dtype=np.float64)
            for time_index, time_value in enumerate(time_values):
                sample_table.append((float(time_value), file_index, time_index))

        if not sample_table:
            return [], [], np.empty(0, dtype=np.float64), np.nan, np.nan, np.nan

        sample_table.sort(key=lambda item: item[0])
        t_vals_all = np.asarray([item[0] for item in sample_table], dtype=np.float64)

        t_start_data = float(t_vals_all[0])
        t_slice_end = min(t_start_data + TARGET_DAY * 86400.0, float(t_vals_all[-1]))
        t_slice_start = max(t_start_data, t_slice_end - WINDOW_HOURS * 3600.0)

        keep_mask = (t_vals_all >= t_slice_start) & (t_vals_all <= t_slice_end)
        selected_samples_raw = [item for item, keep in zip(sample_table, keep_mask) if keep]

        if not selected_samples_raw:
            for ds in datasets:
                ds.close()
            return [], [], np.empty(0, dtype=np.float64), t_slice_start, t_slice_end, t_start_data

        used_indices = sorted({file_index for _, file_index, _ in selected_samples_raw})
        index_map = {old_index: new_index for new_index, old_index in enumerate(used_indices)}

        selected_datasets = []
        for file_index, ds in enumerate(datasets):
            if file_index in index_map:
                selected_datasets.append(ds)
            else:
                ds.close()

        sample_refs = [(index_map[file_index], time_index) for _, file_index, time_index in selected_samples_raw]
        t_vals = np.asarray([item[0] for item in selected_samples_raw], dtype=np.float64)
        return selected_datasets, sample_refs, t_vals, t_slice_start, t_slice_end, t_start_data
    except Exception:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass
        raise


def load_selected_model_datasets(exp_dir):
    """Detect tide_frame or tide_chk output and return unified sample references."""
    frame_files = sorted(glob.glob(os.path.join(exp_dir, FRAME_PATTERN)))
    if frame_files:
        selected_datasets, t_vals, t_slice_start, t_slice_end, t_start_data = load_selected_frame_datasets(frame_files)
        sample_refs = [(idx, 0) for idx in range(len(selected_datasets))]
        return "frame", selected_datasets, sample_refs, t_vals, t_slice_start, t_slice_end, t_start_data

    chk_files = sorted(glob.glob(os.path.join(exp_dir, CHK_PATTERN)))
    if chk_files:
        selected_datasets, sample_refs, t_vals, t_slice_start, t_slice_end, t_start_data = load_selected_chk_datasets(
            chk_files
        )
        return "chk", selected_datasets, sample_refs, t_vals, t_slice_start, t_slice_end, t_start_data

    return None, [], [], np.empty(0, dtype=np.float64), np.nan, np.nan, np.nan


def solve_m2_chunk(x_pinv, eta_chunk_flat, v0_deg, f_val, u_deg):
    """Least-squares M2 harmonic fit for one spatial chunk."""
    eta_filled = np.nan_to_num(eta_chunk_flat, nan=0.0, posinf=0.0, neginf=0.0)
    coeffs = x_pinv @ eta_filled

    amp_fit = np.sqrt(coeffs[1, :] ** 2 + coeffs[2, :] ** 2)
    pha_raw = np.degrees(np.arctan2(coeffs[2, :], coeffs[1, :]))

    amp_corrected = amp_fit / f_val
    pha_g = (pha_raw + v0_deg + u_deg) % 360.0

    any_nan = np.isnan(eta_chunk_flat).any(axis=0)
    amp_corrected[any_nan] = np.nan
    pha_g[any_nan] = np.nan
    return amp_corrected, pha_g


def finalize_rmse(stats):
    """stats=[sum(diff_sq*weight), sum(weight)] -> cm."""
    if stats[1] <= 0:
        return np.nan
    mse = stats[0] / stats[1]
    return np.sqrt(mse / 2.0) * 100.0


def build_nan_result(exp_name):
    return {
        "Experiment": exp_name,
        "Vec_Deep": np.nan,
        "Amp_Deep": np.nan,
        "Pha_Deep": np.nan,
        "Vec_Shal": np.nan,
        "Amp_Shal": np.nan,
        "Pha_Shal": np.nan,
        "Bot_TW": np.nan,
        "Wave_TW": np.nan,
        "Visc_TW": np.nan,
        "Total_TW": np.nan,
    }


def process_single_experiment_chunked(
    exp_name,
    interpolators,
    astro_params,
    grid_area_weight=None,
    grid_area_eta=None,
    model_wet_mask=None,
):
    """Process one experiment in chunks; supports tide_frame and tide_chk output."""
    v0_deg, f_val, u_deg = astro_params
    exp_dir = os.path.join(BASE_OUTPUT_DIR, exp_name)
    frame_pattern = os.path.join(exp_dir, FRAME_PATTERN)
    chk_pattern = os.path.join(exp_dir, CHK_PATTERN)
    coord_file = os.path.join(exp_dir, COORD_FILENAME)

    print("\n" + "-" * 60)
    print(f">>> Processing Experiment: {exp_name}", flush=True)

    source_kind, selected_datasets, sample_refs, t_vals, t_slice_start, t_slice_end, t_start_data = load_selected_model_datasets(
        exp_dir
    )
    if source_kind is None:
        print(f"    No files found for patterns: {frame_pattern} or {chk_pattern}")
        return None
    if source_kind == "frame" and not os.path.exists(coord_file):
        print(f"    Missing coordinate file: {coord_file}")
        return {"Experiment": exp_name, "Status": "CoordFileMissing"}

    try:
        zeta_dims = selected_datasets[0].variables["zeta"].dimensions

        if t_vals.size == 0:
            return {"Experiment": exp_name, "Status": "NotEnoughTime"}
        if len(sample_refs) < 13:
            print("    Not enough time steps.")
            return {"Experiment": exp_name, "Status": f"TooShort({len(sample_refs)})"}

        print(
            f"    Time Slicing: Day {(t_slice_start - t_start_data) / 86400.0:.2f} "
            f"to Day {(t_slice_end - t_start_data) / 86400.0:.2f}",
            flush=True,
        )

        time_hours = t_vals / 3600.0
        n_time = len(time_hours)
        omega = np.radians(M2_FREQ_CPH)
        xmat = np.ones((n_time, 3), dtype=np.float64)
        xmat[:, 1] = np.cos(omega * time_hours)
        xmat[:, 2] = np.sin(omega * time_hours)
        x_pinv = np.linalg.pinv(xmat)

        zeta_refs = [(selected_datasets[dataset_index].variables["zeta"], time_index) for dataset_index, time_index in sample_refs]
        if grid_area_eta is not None:
            dissip_bot_refs = [
                (selected_datasets[dataset_index].variables["dissip_bot"], time_index)
                for dataset_index, time_index in sample_refs
            ]
            dissip_wave_refs = [
                (selected_datasets[dataset_index].variables["dissip_wave"], time_index)
                for dataset_index, time_index in sample_refs
            ]
            dissip_visc_refs = [
                (selected_datasets[dataset_index].variables["dissip_visc"], time_index)
                for dataset_index, time_index in sample_refs
            ]
        else:
            dissip_bot_refs = None
            dissip_wave_refs = None
            dissip_visc_refs = None

        if source_kind == "frame":
            coord_ctx = nc.Dataset(coord_file)
        else:
            coord_ctx = selected_datasets[0]

        with coord_ctx as dcoord:
            dcoord.set_auto_mask(False)
            lat_var = dcoord.variables["lat"]
            lon_var = dcoord.variables["lon"]
            ny, nx = lat_var.shape

            if model_wet_mask is not None and model_wet_mask.shape != (ny, nx):
                print(
                    f"WARNING: wet mask shape mismatch {model_wet_mask.shape} vs {(ny, nx)}. "
                    "Explicit wet mask disabled for this experiment."
                )
                model_wet_mask = None

            dims = list(zeta_dims)
            if "time" in dims:
                dims.remove("time")
            y_dim_name = dims[0]
            if y_dim_name != "y":
                raise ValueError(f"Unexpected zeta y-dimension: {y_dim_name}")

            chunk_lat = suggest_chunk_size_lat(n_time, nx)
            print(f"    Grid Size: {ny} x {nx}, Time Steps: {n_time}")
            print(f"    Chunk rows: {chunk_lat} (target {TARGET_CHUNK_GB:.1f} GB/chunk)", flush=True)
            if model_wet_mask is not None:
                print("    Wet mask: explicit model wet mask from h_b", flush=True)
            else:
                print("    Wet mask: unavailable, falling back to finite-area points only", flush=True)

            stats_deep = np.zeros(2, dtype=np.float64)
            stats_shal = np.zeros(2, dtype=np.float64)
            stats_amp_deep = np.zeros(2, dtype=np.float64)
            stats_amp_shal = np.zeros(2, dtype=np.float64)
            stats_pha_deep = np.zeros(2, dtype=np.float64)
            stats_pha_shal = np.zeros(2, dtype=np.float64)
            dissip_sums_w = {
                "Bot_TW": 0.0,
                "Wave_TW": 0.0,
                "Visc_TW": 0.0,
            }

            zeta_fill_value = getattr(zeta_refs[0][0], "_FillValue", 1e20)
            fill_threshold = 0.1 * float(zeta_fill_value)
            eta_buffer = np.empty((n_time, chunk_lat, nx), dtype=np.float64)

            for j_start in range(0, ny, chunk_lat):
                j_end = min(j_start + chunk_lat, ny)
                chunk_rows = j_end - j_start

                eta_chunk = eta_buffer[:, :chunk_rows, :]
                if grid_area_eta is not None:
                    area_eta_chunk = grid_area_eta[j_start:j_end, :]
                else:
                    area_eta_chunk = None
                if model_wet_mask is not None:
                    wet_chunk_2d = model_wet_mask[j_start:j_end, :]
                else:
                    wet_chunk_2d = np.ones((chunk_rows, nx), dtype=bool)

                for it, (zeta_var, time_index) in enumerate(zeta_refs):
                    eta_chunk[it, :, :] = zeta_var[time_index, j_start:j_end, :]

                    if area_eta_chunk is not None:
                        for out_key, var_ref in (
                            ("Bot_TW", dissip_bot_refs[it]),
                            ("Wave_TW", dissip_wave_refs[it]),
                            ("Visc_TW", dissip_visc_refs[it]),
                        ):
                            var, diss_time_index = var_ref
                            diss_chunk = var[diss_time_index, j_start:j_end, :].astype(np.float64)
                            valid = (
                                wet_chunk_2d
                                & np.isfinite(area_eta_chunk)
                                & np.isfinite(diss_chunk)
                                & (np.abs(diss_chunk) < DISSIP_FILL_THRESHOLD)
                            )
                            if np.any(valid):
                                dissip_sums_w[out_key] += np.sum(
                                    diss_chunk[valid] * area_eta_chunk[valid],
                                    dtype=np.float64,
                                )
                bad = np.abs(eta_chunk) >= fill_threshold
                eta_chunk[bad] = np.nan

                n_pts = chunk_rows * nx
                eta_flat = eta_chunk.reshape(n_time, n_pts)

                lat_mesh = lat_var[j_start:j_end, :].astype(np.float64)
                lon_mesh = lon_var[j_start:j_end, :].astype(np.float64)
                lat_flat = lat_mesh.reshape(-1)
                lon_flat = lon_mesh.reshape(-1)

                lon_fes = np.mod(lon_flat, 360.0)
                pts_fes = np.column_stack((lat_flat, lon_fes))
                amp_obs = interpolators["amp"](pts_fes)
                pha_obs = interpolators["pha"](pts_fes)

                if interpolators["bathy"] is not None:
                    lon_bathy = normalize_longitudes(lon_flat, interpolators["bathy_lon_mode"])
                    pts_bathy = np.column_stack((lat_flat, lon_bathy))
                    hz_interp = interpolators["bathy"](pts_bathy)
                else:
                    hz_interp = np.full(n_pts, 2000.0, dtype=np.float64)

                amp_mod, pha_mod_g = solve_m2_chunk(x_pinv, eta_flat, v0_deg, f_val, u_deg)

                z_mod = amp_mod * np.exp(1j * np.radians(pha_mod_g))
                z_obs = amp_obs * np.exp(1j * np.radians(pha_obs))
                diff_sq = np.abs(z_mod - z_obs) ** 2
                amp_diff_sq = (amp_mod - amp_obs) ** 2
                phase_term = 1.0 - np.cos(np.radians(pha_mod_g - pha_obs))
                phase_term = np.maximum(phase_term, 0.0)
                pha_diff_sq = 2.0 * amp_mod * amp_obs * phase_term

                if grid_area_weight is not None:
                    area_weight = grid_area_weight[j_start:j_end, :].reshape(-1)
                else:
                    area_weight = np.cos(np.radians(lat_flat))

                wet_mask_flat = wet_chunk_2d.reshape(-1)
                model_eta_valid = np.isfinite(amp_mod) & np.isfinite(pha_mod_g)
                fes_eta_valid = np.isfinite(amp_obs) & np.isfinite(pha_obs)
                total_valid = (
                    wet_mask_flat
                    & np.isfinite(area_weight)
                    & model_eta_valid
                    & fes_eta_valid
                )
                mask_deep = total_valid & (hz_interp > 1000.0)
                mask_shal = total_valid & (hz_interp <= 1000.0) & (hz_interp > 0.0)

                def accumulate(mask, stats, err_values):
                    if not np.any(mask):
                        return
                    w = area_weight[mask]
                    err = err_values[mask]
                    valid = np.isfinite(err)
                    if np.any(valid):
                        wv = w[valid]
                        ev = err[valid]
                        stats[0] += np.sum(ev * wv)
                        stats[1] += np.sum(wv)

                accumulate(mask_deep, stats_deep, diff_sq)
                accumulate(mask_shal, stats_shal, diff_sq)
                accumulate(mask_deep, stats_amp_deep, amp_diff_sq)
                accumulate(mask_shal, stats_amp_shal, amp_diff_sq)
                accumulate(mask_deep, stats_pha_deep, pha_diff_sq)
                accumulate(mask_shal, stats_pha_shal, pha_diff_sq)

                if j_start % max(chunk_lat * 10, 1) == 0:
                    print(f"      Processed rows {j_start} -> {j_end} / {ny}", flush=True)

        vec_deep = finalize_rmse(stats_deep)
        vec_shal = finalize_rmse(stats_shal)
        amp_deep = finalize_rmse(stats_amp_deep)
        amp_shal = finalize_rmse(stats_amp_shal)
        pha_deep = finalize_rmse(stats_pha_deep)
        pha_shal = finalize_rmse(stats_pha_shal)

        if grid_area_eta is not None:
            bot_tw = float(dissip_sums_w["Bot_TW"] / n_time / 1.0e12)
            wave_tw = float(dissip_sums_w["Wave_TW"] / n_time / 1.0e12)
            visc_tw = float(dissip_sums_w["Visc_TW"] / n_time / 1.0e12)
            total_tw = bot_tw + wave_tw + visc_tw
        else:
            bot_tw = np.nan
            wave_tw = np.nan
            visc_tw = np.nan
            total_tw = np.nan

        print(
            f"    [Result vs FES] "
            f"Vec(Deep/Shallow)={vec_deep:.2f}/{vec_shal:.2f}cm | "
            f"Amp(Deep/Shallow)={amp_deep:.2f}/{amp_shal:.2f}cm | "
            f"Phase(Deep/Shallow)={pha_deep:.2f}/{pha_shal:.2f}cm | "
            f"Bot={bot_tw:.6f}TW | Wave={wave_tw:.6f}TW | "
            f"Visc={visc_tw:.6f}TW | Total={total_tw:.6f}TW",
            flush=True,
        )

        return {
            "Experiment": exp_name,
            "Vec_Deep": vec_deep,
            "Amp_Deep": amp_deep,
            "Pha_Deep": pha_deep,
            "Vec_Shal": vec_shal,
            "Amp_Shal": amp_shal,
            "Pha_Shal": pha_shal,
            "Bot_TW": bot_tw,
            "Wave_TW": wave_tw,
            "Visc_TW": visc_tw,
            "Total_TW": total_tw,
        }
    except Exception as exc:
        print(f"!!! CRASH in {exp_name}: {exc}")
        import traceback

        traceback.print_exc()
        return build_nan_result(exp_name)
    finally:
        for ds in selected_datasets:
            try:
                ds.close()
            except Exception:
                pass


def run_analysis():
    astro_params = calculate_astronomy_numpy(START_TIME_STR)
    interpolators = load_fes_and_bathy_interpolators()

    grid_weight_cache = {}
    grid_area_eta_cache = {}
    wet_mask_cache = {}
    summary_list = []

    for exp_name, grid_resolution in EXP_LIST.items():
        print(f"\n>>> Experiment '{exp_name}' uses the 1/{grid_resolution} deg grid", flush=True)

        if grid_resolution not in grid_weight_cache:
            grid_area_weight, use_correct_weight = load_grid_area_weight(grid_resolution)
            grid_weight_cache[grid_resolution] = (grid_area_weight, use_correct_weight)
        else:
            grid_area_weight, use_correct_weight = grid_weight_cache[grid_resolution]
            print(f"    (using cached 1/{grid_resolution} deg grid weights)", flush=True)

        if use_correct_weight:
            print("    Area weighting: rotated-grid weight", flush=True)
        else:
            print("    Area weighting: cos(lat_true) fallback", flush=True)

        if grid_resolution not in grid_area_eta_cache:
            try:
                grid_area_eta_cache[grid_resolution] = load_grid_area_eta(grid_resolution)
            except Exception as exc:
                print(f"WARNING: Failed to load area_eta for dissipation integral: {exc}", flush=True)
                grid_area_eta_cache[grid_resolution] = None
        grid_area_eta = grid_area_eta_cache[grid_resolution]

        bathy_file, config_path = resolve_experiment_bathy_file(exp_name, grid_resolution)
        model_wet_mask = None
        if bathy_file is not None:
            if bathy_file not in wet_mask_cache:
                wet_mask_cache[bathy_file] = load_model_wet_mask_from_hb(bathy_file)
            model_wet_mask = wet_mask_cache[bathy_file]
            print(f"    Wet mask config: {config_path}", flush=True)
        else:
            print("WARNING: Could not resolve BATHY_FILE from config. Explicit wet mask disabled.", flush=True)

        res = process_single_experiment_chunked(
            exp_name,
            interpolators,
            astro_params,
            grid_area_weight=grid_area_weight,
            grid_area_eta=grid_area_eta,
            model_wet_mask=model_wet_mask,
        )
        if res is None:
            res = build_nan_result(exp_name)
        summary_list.append(res)

    if summary_list:
        df = pd.DataFrame(summary_list)
        requested_columns = [
            "Experiment",
            "Vec_Deep",
            "Amp_Deep",
            "Pha_Deep",
            "Vec_Shal",
            "Amp_Shal",
            "Pha_Shal",
            "Bot_TW",
            "Wave_TW",
            "Visc_TW",
            "Total_TW",
        ]
        keep_columns = [col for col in requested_columns if col in df.columns]
        df_out = df.loc[:, keep_columns]
        summary_text = format_summary_table(df_out, keep_columns)
        print("-" * 90)
        print(summary_text)
        with open(SUMMARY_FILENAME, "w", encoding="utf-8") as fobj:
            fobj.write(summary_text)
            fobj.write("\n")
        print(f">>> Summary saved to: {SUMMARY_FILENAME}")

    print("DONE.", flush=True)


def configure_from_args(args):
    global EXP_LIST, SUMMARY_FILENAME, BASE_OUTPUT_DIR
    global START_TIME_STR, WINDOW_HOURS, TARGET_DAY
    global FES_M2_FILE, RTOPO_FILE, CHUNK_SIZE_LAT_MAX, TARGET_CHUNK_GB

    EXP_LIST = build_experiment_list(args.experiments, args.experiments_file)
    SUMMARY_FILENAME = args.summary
    BASE_OUTPUT_DIR = args.output_dir
    START_TIME_STR = args.start_time
    WINDOW_HOURS = args.window_hours
    TARGET_DAY = args.target_day
    FES_M2_FILE = args.fes_m2_file
    RTOPO_FILE = args.rtopo_file
    CHUNK_SIZE_LAT_MAX = args.chunk_size_lat_max
    TARGET_CHUNK_GB = args.target_chunk_gb


def print_configuration(args):
    print("DEBUG: Generic FES2022 M2 harmonic analysis", flush=True)
    print("       Explicit model wet mask from BATHY_FILE/h_b", flush=True)
    print("       Shallow mask: h_b > 0 and 0 m < RTopo depth <= 1000 m", flush=True)
    print("       Valid points require finite model and FES M2 water level", flush=True)
    print("       Output mode: unified Vec + Amp/Pha RMSE + dissipation", flush=True)
    if args.error_components_only:
        print("       WARNING: --error-components-only is deprecated and ignored.", flush=True)
    print(f">>> Summary file: {SUMMARY_FILENAME}", flush=True)
    print(f">>> Output dir: {BASE_OUTPUT_DIR}", flush=True)
    print(f">>> Start time: {START_TIME_STR}", flush=True)
    print(f">>> Window hours: {WINDOW_HOURS}", flush=True)
    print(f">>> Target day: {TARGET_DAY}", flush=True)
    print(f">>> FES M2 file: {FES_M2_FILE}", flush=True)
    print(f">>> RTopo file: {RTOPO_FILE}", flush=True)
    print(f">>> Chunk rows max: {CHUNK_SIZE_LAT_MAX}", flush=True)
    print(f">>> Target chunk GB: {TARGET_CHUNK_GB}", flush=True)
    print(">>> Experiments:", flush=True)
    for exp_name, resolution in EXP_LIST.items():
        print(f"    - {exp_name}: 1/{resolution} deg", flush=True)
    if args.dry_run:
        print(">>> Dry run requested. No analysis executed.", flush=True)


def format_summary_value(column_name, value):
    if column_name in SUMMARY_FLOAT_COLUMNS:
        if pd.isna(value):
            return "NaN"
        return f"{float(value):.3f}"
    if pd.isna(value):
        return "NaN"
    return str(value)


def format_summary_table(df, columns):
    formatted_rows = []
    for _, row in df.iterrows():
        formatted_rows.append(
            {
                col: format_summary_value(col, row[col])
                for col in columns
            }
        )

    col_widths = {}
    for col in columns:
        max_value_len = max((len(row[col]) for row in formatted_rows), default=0)
        col_widths[col] = max(len(col), max_value_len)

    def format_line(row_dict):
        cells = []
        for col in columns:
            value = row_dict[col]
            if col == "Experiment":
                cells.append(f"{value:<{col_widths[col]}}")
            else:
                cells.append(f"{value:>{col_widths[col]}}")
        return "  ".join(cells)

    lines = [format_line({col: col for col in columns})]
    for row in formatted_rows:
        lines.append(format_line(row))
    return "\n".join(lines)


def main():
    args = parse_args()
    configure_from_args(args)
    print_configuration(args)
    if args.dry_run:
        return
    run_analysis()


if __name__ == "__main__":
    main()
