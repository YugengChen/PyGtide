# io_mpi.py
"""
MPI-Parallel I/O Module for Global Tide Model
V4b: Per-frame NC files with /dev/shm buffering. No separate restart file.

Each save_frame writes an independent NC file containing all variables.
Hot start loads directly from the latest frame file (staged to /dev/shm).
"""
import numpy as np
import os
import glob
import sys
import subprocess
import time
from datetime import datetime, timedelta
import netCDF4


class ParallelIO:
    """
    I/O manager using Gather-to-root strategy with per-frame output files.
    Rank 0 writes all data; other ranks send via MPI_Gatherv.
    """

    VAR_NAMES = ['zeta', 'u', 'v',
                 'curr_visc_u', 'curr_visc_v',
                 'dissip_bot', 'dissip_wave', 'dissip_visc',
                 'visc_u_old', 'visc_u_old2', 'visc_v_old', 'visc_v_old2']

    def __init__(self, mpi_manager, grid, output_dir, start_time, **_kwargs):
        self.mpi = mpi_manager
        self.output_dir = output_dir
        self.start_time = start_time

        try:
            self.var_timeout_sec = max(
                0.0, float(os.environ.get("TIDE_SAVEFRAME_VAR_TIMEOUT_SEC", "0"))
            )
        except ValueError:
            self.var_timeout_sec = 0.0
        self.var_progress_log = (
            str(os.environ.get("TIDE_IO_VAR_PROGRESS_LOG", "1")).strip().lower()
            not in ("0", "false", "no", "off", "")
        )

        if self.mpi.rank == 0:
            os.makedirs(output_dir, exist_ok=True)
        self.mpi.barrier()

        self.global_buffer = self.mpi.allocate_global_buffer(dtype=np.float64)
        self._f32_buffer = None
        if self.mpi.rank == 0 and self.global_buffer is not None:
            self._f32_buffer = np.empty_like(self.global_buffer, dtype=np.float32)

        if self.mpi.rank == 0:
            print(f">>> [IO] Initializing I/O System (V4b - Per-frame)...")
            print(f"    Mode: Gather-to-root, per-frame NC files via /dev/shm")
            print(f"    Grid: {mpi_manager.global_ny} x {mpi_manager.global_nx}")
            if self.global_buffer is not None:
                print(f"    Buffer allocated: {self.global_buffer.nbytes / 1e9:.2f} GB (f64+f32)")
            if self.var_timeout_sec > 0:
                print(f"    Var timeout guard: {self.var_timeout_sec:.1f} s")
            print(f"    Var progress log: {'on' if self.var_progress_log else 'off'}")
            sys.stdout.flush()

        self._nc_flush_proc = None

        self._write_coordinate_file(grid)

        if self.mpi.rank == 0:
            print(f">>> [IO] I/O System Ready.")
            sys.stdout.flush()
        self.mpi.barrier()

    def _write_coordinate_file(self, grid):
        """Gather lon/lat once and write to tide_coords.nc (one-time operation)."""
        coord_file = os.path.join(self.output_dir, "tide_coords.nc")

        need_write = False
        if self.mpi.rank == 0:
            need_write = not os.path.exists(coord_file)
        need_write = self.mpi.comm.bcast(need_write, root=0)

        if not need_write:
            if self.mpi.rank == 0:
                print(f"    [IO] Coordinate file exists: tide_coords.nc")
                sys.stdout.flush()
            return

        if self.mpi.rank == 0:
            print(f"    [IO] Writing coordinate file (one-time)...")
            sys.stdout.flush()

        interior_lon = np.ascontiguousarray(
            self.mpi.get_interior_view(grid.lon_true), dtype=np.float64)
        interior_lat = np.ascontiguousarray(
            self.mpi.get_interior_view(grid.lat_true), dtype=np.float64)

        self.mpi.gather_to_root_inplace(interior_lon, self.global_buffer, root=0)
        if self.mpi.rank == 0:
            cached_lon = self.global_buffer.astype(np.float32).copy()
        self.mpi.barrier()

        self.mpi.gather_to_root_inplace(interior_lat, self.global_buffer, root=0)
        if self.mpi.rank == 0:
            cached_lat = self.global_buffer.astype(np.float32).copy()
            nc = netCDF4.Dataset(coord_file, 'w', format='NETCDF4')
            nc.description = "Global Tide Model - Grid Coordinates"
            nc.base_date = str(self.start_time)
            nc.createDimension('y', self.mpi.global_ny)
            nc.createDimension('x', self.mpi.global_nx)
            nc.createVariable('lon', 'f4', ('y', 'x'), zlib=False)
            nc.createVariable('lat', 'f4', ('y', 'x'), zlib=False)
            nc.variables['lon'][:] = cached_lon
            nc.variables['lat'][:] = cached_lat
            nc.close()
            del cached_lon, cached_lat
            print(f"    [IO] Coordinates written to tide_coords.nc")
            sys.stdout.flush()
        self.mpi.barrier()

    def _get_frame_filename(self, t_val):
        """Generate per-frame filename from simulation time."""
        sim_time = self.start_time + timedelta(seconds=t_val)
        return f"tide_frame_{sim_time.strftime('%Y-%m-%d')}_T{sim_time.hour:02d}.nc"

    def save_frame(self, t_val, zeta, u, v,
                   curr_visc_u, curr_visc_v,
                   d_bot, d_wave, d_visc,
                   visc_u_old, visc_u_old2, visc_v_old, visc_v_old2):
        """Save a single frame as an independent NC file via /dev/shm."""

        vars_to_save = list(zip(self.VAR_NAMES,
                                [zeta, u, v, curr_visc_u, curr_visc_v,
                                 d_bot, d_wave, d_visc,
                                 visc_u_old, visc_u_old2, visc_v_old, visc_v_old2]))
        n_vars = len(vars_to_save)

        local_dir = os.environ.get('TIDE_LOCAL_CACHE')
        frame_name = self._get_frame_filename(t_val)
        lustre_path = os.path.join(self.output_dir, frame_name)
        use_shm = bool(local_dir and os.path.isdir(local_dir))
        write_path = os.path.join(local_dir, frame_name) if use_shm else lustre_path

        if self.mpi.rank == 0:
            self._wait_nc_flush()
            t0 = datetime.now()
            print(f"    [IO] Creating frame: {frame_name} -> {'shm' if use_shm else 'lustre'}")
            sys.stdout.flush()
            nc = netCDF4.Dataset(write_path, 'w', format='NETCDF4')
            nc.description = "Global Tide Model Output"
            nc.base_date = str(self.start_time)
            nc.createDimension('time', None)
            nc.createDimension('y', self.mpi.global_ny)
            nc.createDimension('x', self.mpi.global_nx)
            t_var = nc.createVariable('time', 'f8', ('time',))
            t_var.units = "seconds since base_date"
            t_var[0] = t_val
            for name in self.VAR_NAMES:
                nc.createVariable(name, 'f4', ('time', 'y', 'x'),
                                  zlib=False, fill_value=1e20)

        for i, (var_name, arr_full) in enumerate(vars_to_save):
            var_t0 = time.time()
            local_data = self.mpi.get_interior_view(arr_full)
            local_data = np.ascontiguousarray(local_data, dtype=np.float64)
            self.mpi.gather_to_root_inplace(
                local_data,
                self.global_buffer,
                root=0,
                timeout_sec=self.var_timeout_sec if self.var_timeout_sec > 0 else None,
                timeout_label=f"save_frame:{frame_name}:{var_name}"
            )

            if self.mpi.rank == 0:
                np.copyto(self._f32_buffer, self.global_buffer, casting='same_kind')
                nc.variables[var_name][0, :, :] = self._f32_buffer
                if self.var_progress_log and (i == 0 or i == n_vars - 1):
                    print(f"    [IO] Var {i+1}/{n_vars} ({var_name}) "
                          f"({(datetime.now()-t0).total_seconds():.1f}s)")
                    sys.stdout.flush()

            if self.var_timeout_sec > 0:
                var_timeout_hit = False
                var_dt = None
                if self.mpi.rank == 0:
                    var_dt = time.time() - var_t0
                    if var_dt > self.var_timeout_sec:
                        var_timeout_hit = True
                        print(
                            f">>> [IO][Timeout] Var {i+1}/{n_vars} ({var_name}) "
                            f"took {var_dt:.1f}s (> {self.var_timeout_sec:.1f}s)."
                        )
                        sys.stdout.flush()

                var_timeout_hit = self._sync_bool_with_timeout(
                    var_timeout_hit,
                    timeout_sec=self.var_timeout_sec,
                    context=f"save_frame timeout flag ({var_name})"
                )

                if var_timeout_hit:
                    raise TimeoutError(
                        f"save_frame var timeout: {var_name} > {self.var_timeout_sec:.1f}s"
                    )

        if self.mpi.rank == 0:
            nc.close()
            dt_sec = (datetime.now() - t0).total_seconds()
            size_gb = os.path.getsize(write_path) / 1e9

            if use_shm:
                print(f"    [IO] Frame -> /dev/shm: {frame_name} ({size_gb:.1f} GB, {dt_sec:.1f}s)")
                sys.stdout.flush()
                self._nc_flush_proc = subprocess.Popen(
                    ['bash', '-c',
                     f'cp "{write_path}" "{lustre_path}" && rm -f "{write_path}"'],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            else:
                print(f"    [IO] Frame saved: {frame_name} ({size_gb:.1f} GB, {dt_sec:.1f}s)")
                sys.stdout.flush()

    def _wait_nc_flush(self):
        """Wait for pending async NC frame copy to Lustre."""
        if self._nc_flush_proc is not None:
            self._nc_flush_proc.wait()
            self._nc_flush_proc = None

    def close_file(self):
        """Wait for all pending async operations."""
        if self.mpi.rank == 0:
            self._wait_nc_flush()
            print(f">>> [IO] All pending writes flushed.")
            sys.stdout.flush()
        self.mpi.barrier()

    def _sync_bool_with_timeout(self, value, timeout_sec, context):
        """
        Broadcast a boolean value with timeout guard.
        If root is stalled and broadcast cannot complete in time, abort fast.
        """
        if not hasattr(self.mpi.comm, "Ibcast"):
            return bool(self.mpi.comm.bcast(bool(value), root=0))

        if self.mpi.rank == 0:
            buf = np.array([1 if value else 0], dtype=np.int32)
        else:
            buf = np.zeros(1, dtype=np.int32)

        req = self.mpi.comm.Ibcast(buf, root=0)

        if timeout_sec is None or timeout_sec <= 0:
            req.Wait()
            return bool(buf[0])

        t0 = time.time()
        while not req.Test():
            elapsed = time.time() - t0
            if elapsed > timeout_sec:
                if self.mpi.rank == 0:
                    print(
                        f">>> [IO][Timeout] {context} sync exceeded "
                        f"{timeout_sec:.1f}s (elapsed={elapsed:.1f}s). Aborting."
                    )
                    sys.stdout.flush()
                self.mpi.comm.Abort(111)
            time.sleep(0.01)

        return bool(buf[0])


# ---------------------------------------------------------------------------
# Hot-start helpers
# ---------------------------------------------------------------------------

def _quarantine_bad_checkpoint(filepath):
    """Rename a corrupted checkpoint so it won't be picked up again."""
    bad_path = filepath + ".bad"
    try:
        os.rename(filepath, bad_path)
        print(f"      -> Quarantined: {os.path.basename(bad_path)}")
    except OSError as e:
        print(f"      -> Warning: could not rename ({e})")


def _validate_checkpoint_data(g_zeta, g_u, g_v, max_zeta=100.0):
    """Sanity-check that loaded checkpoint data is physically plausible."""
    for name, arr in [('zeta', g_zeta), ('u', g_u), ('v', g_v)]:
        if arr is None:
            return False, f"{name} is None"
        if np.any(np.isnan(arr)):
            return False, f"{name} contains NaN"
    zeta_max = np.max(np.abs(g_zeta))
    if zeta_max > max_zeta:
        return False, f"|zeta|_max = {zeta_max:.1f} m (> {max_zeta} m)"
    return True, "OK"


def _load_from_frame_nc(filepath, dt):
    """Load hot-start data from a per-frame NC file."""
    print(f"    Trying {os.path.basename(filepath)}...")
    sys.stdout.flush()
    try:
        with netCDF4.Dataset(filepath, 'r') as nc:
            if 'time' not in nc.variables or nc.variables['time'].size == 0:
                print(f"      -> SKIP: no time data")
                return None

            last_time = float(nc.variables['time'][-1])

            g_zeta = nc.variables['zeta'][-1, :, :].astype(np.float64)
            g_u = nc.variables['u'][-1, :, :].astype(np.float64)
            g_v = nc.variables['v'][-1, :, :].astype(np.float64)

            ok, reason = _validate_checkpoint_data(g_zeta, g_u, g_v)
            if not ok:
                print(f"      -> SKIP: validation failed ({reason})")
                _quarantine_bad_checkpoint(filepath)
                return None

            result = {
                'g_zeta': g_zeta, 'g_u': g_u, 'g_v': g_v,
                'start_step': int(round(last_time / dt)),
                'base_date': str(nc.base_date) if hasattr(nc, 'base_date') else None,
                'g_curr_visc_u': None, 'g_curr_visc_v': None,
                'g_visc_u_old': None, 'g_visc_u_old2': None,
                'g_visc_v_old': None, 'g_visc_v_old2': None,
            }

            if 'curr_visc_u' in nc.variables:
                result['g_curr_visc_u'] = nc.variables['curr_visc_u'][-1, :, :].astype(np.float64)
                result['g_curr_visc_v'] = nc.variables['curr_visc_v'][-1, :, :].astype(np.float64)

            if 'visc_u_old' in nc.variables:
                result['g_visc_u_old'] = nc.variables['visc_u_old'][-1, :, :].astype(np.float64)
                result['g_visc_u_old2'] = nc.variables['visc_u_old2'][-1, :, :].astype(np.float64)
                result['g_visc_v_old'] = nc.variables['visc_v_old'][-1, :, :].astype(np.float64)
                result['g_visc_v_old2'] = nc.variables['visc_v_old2'][-1, :, :].astype(np.float64)

            print(f"      -> OK: t={last_time:.1f}s (Step {result['start_step']})")
            return result

    except Exception as e:
        print(f"      -> SKIP: corrupted ({e})")
        _quarantine_bad_checkpoint(filepath)
        return None


def attempt_hot_start_parallel(mpi, grid, output_dir, dt):
    """
    Attempt to restart from the latest valid checkpoint.
    Priority: staged frame in /dev/shm > frame files on Lustre.
    """
    is_hot_start = False
    start_step = 0
    hs_base_date_str = None

    g_u = None
    g_v = None
    g_zeta = None
    g_curr_visc_u = None
    g_curr_visc_v = None
    g_visc_u_old = None
    g_visc_u_old2 = None
    g_visc_v_old = None
    g_visc_v_old2 = None

    if mpi.rank == 0:
        snap = None
        local_dir = os.environ.get('TIDE_LOCAL_CACHE')

        # Fast path: staged frame in /dev/shm
        if local_dir:
            shm_frames = sorted(glob.glob(os.path.join(local_dir, "tide_frame_*.nc")),
                                reverse=True)
            if shm_frames:
                print(f">>> [Hot Start] Found staged frame in /dev/shm: "
                      f"{os.path.basename(shm_frames[0])}")
                sys.stdout.flush()
                snap = _load_from_frame_nc(shm_frames[0], dt)

        # Lustre: scan frame files
        if snap is None and os.path.exists(output_dir):
            frame_files = sorted(glob.glob(os.path.join(output_dir, "tide_frame_*.nc")),
                                 reverse=True)

            if frame_files:
                print(f">>> [Hot Start] Scanning {len(frame_files)} frame file(s) on Lustre...")
                sys.stdout.flush()
                for candidate in frame_files:
                    snap = _load_from_frame_nc(candidate, dt)
                    if snap is not None:
                        break

            if snap is None and not frame_files:
                print(">>> [Hot Start] No checkpoint files found.")

        if snap is None and not os.path.exists(output_dir):
            print(">>> [Hot Start] Output directory does not exist.")

        if snap is not None:
            g_zeta = snap['g_zeta']
            g_u = snap['g_u']
            g_v = snap['g_v']
            g_curr_visc_u = snap['g_curr_visc_u']
            g_curr_visc_v = snap['g_curr_visc_v']
            g_visc_u_old = snap['g_visc_u_old']
            g_visc_u_old2 = snap['g_visc_u_old2']
            g_visc_v_old = snap['g_visc_v_old']
            g_visc_v_old2 = snap['g_visc_v_old2']
            start_step = snap['start_step']
            hs_base_date_str = snap['base_date']
            is_hot_start = True
        else:
            print(">>> [Hot Start] Will start from scratch.")

    is_hot_start = mpi.broadcast(is_hot_start, root=0)

    if not is_hot_start:
        return False, 0, None, None, None, None, None

    start_step = mpi.broadcast(start_step, root=0)
    hs_base_date_str = mpi.broadcast(hs_base_date_str, root=0)

    hs_u = mpi.allocate_local_array()
    hs_v = mpi.allocate_local_array()
    hs_zeta = mpi.allocate_local_array()

    mpi.scatter_from_root_inplace(g_u, hs_u, root=0)
    mpi.scatter_from_root_inplace(g_v, hs_v, root=0)
    mpi.scatter_from_root_inplace(g_zeta, hs_zeta, root=0)

    has_visc = False
    if mpi.rank == 0:
        has_visc = (g_curr_visc_u is not None) and (g_visc_u_old is not None)
    has_visc = mpi.broadcast(has_visc, root=0)

    hs_visc = None
    if has_visc:
        hs_visc = {}
        hs_visc['curr_u'] = mpi.allocate_local_array()
        hs_visc['curr_v'] = mpi.allocate_local_array()
        hs_visc['u_old'] = mpi.allocate_local_array()
        hs_visc['u_old2'] = mpi.allocate_local_array()
        hs_visc['v_old'] = mpi.allocate_local_array()
        hs_visc['v_old2'] = mpi.allocate_local_array()

        mpi.scatter_from_root_inplace(g_curr_visc_u, hs_visc['curr_u'], root=0)
        mpi.scatter_from_root_inplace(g_curr_visc_v, hs_visc['curr_v'], root=0)
        mpi.scatter_from_root_inplace(g_visc_u_old, hs_visc['u_old'], root=0)
        mpi.scatter_from_root_inplace(g_visc_u_old2, hs_visc['u_old2'], root=0)
        mpi.scatter_from_root_inplace(g_visc_v_old, hs_visc['v_old'], root=0)
        mpi.scatter_from_root_inplace(g_visc_v_old2, hs_visc['v_old2'], root=0)

    return True, start_step, hs_u, hs_v, hs_zeta, hs_visc, hs_base_date_str
