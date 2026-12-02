# main_mpi.py
"""
MPI-Parallel Global Barotropic Tide Model
Main simulation driver for distributed memory parallel execution

Usage:
    mpirun -np <N> python main_mpi.py config.toml

For DKRZ Levante:
    srun --nodes=2 --ntasks-per-node=64 python main_mpi.py config.toml
"""
import os
import sys

# [CRITICAL] Prevent HDF5 file locking on parallel filesystems (Lustre/GPFS)
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# [CRITICAL] Prevent thread oversubscription. 
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import time
import argparse
from datetime import datetime, timedelta
from mpi4py import MPI

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config_mpi import Config
from mpi_comm import MPIManager, MPITimer
from grid_mpi import RotatedGridMPI, load_global_grid_dimensions
from solver_mpi import ImplicitSolverMPI
from forcing_mpi import ForcingManagerMPI
from io_mpi import ParallelIO, attempt_hot_start_parallel

from physics_kernels_mpi import (
    compute_viscosity_only,
    compute_pressure_gradient,
    compute_predictor_fused,  # [NEW] Fused kernel
    calculate_div_Hu,
    update_velocity_correction,
    compute_dissipation_diagnostics,
    apply_implicit_coriolis_friction,
    compute_smagorinsky_coeff,
    apply_shapiro_filter_zeta,
    apply_shapiro_filter_u,
    apply_shapiro_filter_v,
    compute_kinetic_energy,      
    compute_relative_vorticity,  
    compute_advection_fluxes     
)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="MPI-Parallel Global Barotropic Tide Model")
    parser.add_argument("config_file", type=str, help="Path to TOML config file")
    args, unknown = parser.parse_known_args()
    return args


def _parse_slurm_timelimit_seconds(value):
    """Parse SLURM_TIMELIMIT strings into seconds."""
    if not value:
        return None
    text = str(value).strip().upper()
    if text in ("UNLIMITED", "INFINITE", "NOT_SET", "NONE", ""):
        return None
    days = 0
    if "-" in text:
        day_part, text = text.split("-", 1)
        try:
            days = int(day_part)
        except ValueError:
            return None
    parts = text.split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = [int(p) for p in parts]
        elif len(parts) == 2:
            hours = 0
            minutes, seconds = [int(p) for p in parts]
        elif len(parts) == 1:
            hours = 0
            minutes = int(parts[0])
            seconds = 0
        else:
            return None
    except ValueError:
        return None
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _parse_epoch_seconds(value):
    """Parse epoch-seconds environment variable."""
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _env_flag(name, default="0"):
    """Parse truthy/falsey environment flags."""
    val = os.environ.get(name, default)
    if val is None:
        return False
    return str(val).strip().lower() not in ("0", "false", "no", "off", "")


class PhaseTracer:
    """Lightweight stage tracer (rank 0 only) with wallclock timestamps."""

    def __init__(self, rank, enabled=True):
        self.rank = rank
        self.enabled = enabled
        self._start_times = {}

    @staticmethod
    def _now_str():
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _emit(self, phase, tag, extra=None, dt=None):
        if (not self.enabled) or (self.rank != 0):
            return
        msg = f">>> [Stage][{self._now_str()}] {phase} {tag}"
        if dt is not None:
            msg += f" | dt={dt:.2f}s"
        if extra:
            msg += f" | {extra}"
        print(msg)
        sys.stdout.flush()

    def start(self, phase, extra=None):
        if (not self.enabled) or (self.rank != 0):
            return
        self._start_times[phase] = time.time()
        self._emit(phase, "START", extra=extra)

    def end(self, phase, extra=None):
        if (not self.enabled) or (self.rank != 0):
            return
        t0 = self._start_times.pop(phase, None)
        dt = (time.time() - t0) if t0 is not None else None
        self._emit(phase, "END", extra=extra, dt=dt)

    def mark(self, phase, extra=None):
        self._emit(phase, "MARK", extra=extra)


def warmup_numba_kernels(comm, rank, size):
    """
    [CRITICAL] Pre-compile all Numba JIT functions in a staggered manner.
    
    Strategy: Let each node's rank 0 (local_rank=0) compile first, then barrier.
    This reduces cache file contention on shared filesystems.
    """
    # Get local rank within node (assumes 60 tasks per node)
    tasks_per_node = 60
    local_rank = rank % tasks_per_node
    node_id = rank // tasks_per_node
    
    if rank == 0:
        print(f">>> [Numba] Warming up JIT kernels (staggered by node)...")
        print(f"    Total ranks: {size}, Tasks per node: {tasks_per_node}")
        sys.stdout.flush()
    
    # Create small dummy arrays
    n = 10
    dummy_2d = np.zeros((n, n), dtype=np.float64)
    dummy_mask = np.ones((n, n), dtype=np.float64)
    
    def do_warmup():
        """Execute warmup for all kernels."""
        try:
            compute_viscosity_only(dummy_2d, dummy_2d, dummy_mask, 
                                   dummy_2d, dummy_2d, dummy_2d, dummy_2d, dummy_2d, dummy_2d,
                                   dummy_2d, dummy_2d, dummy_2d, 0, n)
            compute_pressure_gradient(dummy_2d, dummy_mask, dummy_2d, dummy_2d, 9.81,
                                     dummy_2d, dummy_2d, 0, n)
            compute_predictor_fused(dummy_2d, dummy_2d, dummy_2d, dummy_mask, dummy_2d,
                                   dummy_2d, 9.81, 5.0, dummy_2d, dummy_2d,
                                   dummy_2d, dummy_2d, dummy_2d, dummy_2d, 0, n)
            # calculate_div_Hu: (u, v, H, mask, area, dy_u, dx_v, j_start, j_end)
            calculate_div_Hu(dummy_2d, dummy_2d, dummy_2d, dummy_mask, 
                            dummy_2d, dummy_2d, dummy_2d, 0, n)
            # update_velocity_correction: (u_star, v_star, d_zeta, mask, u_new, v_new, g, dt, theta, dx_u, dy_v, j_start, j_end)
            update_velocity_correction(dummy_2d, dummy_2d, dummy_2d, dummy_mask,
                                       dummy_2d, dummy_2d, 9.81, 5.0, 0.5, dummy_2d, dummy_2d, 0, n)
            compute_dissipation_diagnostics(dummy_2d, dummy_2d, dummy_2d, dummy_mask,
                                            dummy_2d, dummy_2d, dummy_2d, dummy_2d, dummy_2d,
                                            0.0025, 1025.0, False, 10.0, 1.0, False, 0.025, 0, n)
            apply_implicit_coriolis_friction(dummy_2d, dummy_2d, dummy_2d, dummy_mask, 
                                             dummy_2d, dummy_2d, dummy_2d, dummy_2d, 5.0,
                                             0.0025, 0.025, False, 1025.0, False, 10.0, 1.0,
                                             dummy_2d, dummy_2d, 0, n)
            compute_smagorinsky_coeff(dummy_2d, dummy_2d, dummy_mask, dummy_2d, dummy_2d,
                                      dummy_2d, dummy_2d, dummy_2d, dummy_2d, 0.1, 100.0,
                                      dummy_2d, 0, n)
            apply_shapiro_filter_zeta(dummy_2d, dummy_mask, 0.5, 0, n)
            apply_shapiro_filter_u(dummy_2d, dummy_mask, 0.5, 0, n)
            apply_shapiro_filter_v(dummy_2d, dummy_mask, 0.5, 0, n)
            compute_kinetic_energy(dummy_2d, dummy_2d, dummy_mask, dummy_2d, 0, n)
            compute_relative_vorticity(dummy_2d, dummy_2d, dummy_mask, dummy_2d, dummy_2d,
                                       dummy_2d, dummy_2d, 0, n)
            compute_advection_fluxes(dummy_2d, dummy_2d, dummy_mask, dummy_2d, dummy_2d,
                                     dummy_2d, dummy_2d, dummy_2d, dummy_2d, 0, n)
            return True
        except Exception as e:
            if rank == 0:
                print(f"    [Numba] Warmup error: {e}")
            return False
    
    # Phase 1: Only local_rank 0 on each node compiles (one per node)
    if local_rank == 0:
        success = do_warmup()
        if rank == 0:
            status = "success" if success else "with errors"
            print(f"    [Numba] Phase 1: Node leaders compiled ({status})")
            sys.stdout.flush()
    
    comm.Barrier()
    
    # Phase 2: All other ranks compile (they should hit the cache now)
    if local_rank != 0:
        do_warmup()
    
    comm.Barrier()
    
    if rank == 0:
        print(">>> [Numba] Warmup complete. All ranks ready.")
        sys.stdout.flush()


def check_grid_health_parallel(grid, mpi):
    """Check grid health with parallel reductions."""
    if mpi.rank == 0:
        print("\n>>> [Diagnostics] Checking Grid Health...")
    
    j_start = mpi.j_offset
    j_end = mpi.j_offset + mpi.local_ny
    
    wet_mask = grid.mask[j_start:j_end, :] > 0.5
    
    if np.any(wet_mask):
        dx_wet = grid.dx_u[j_start:j_end, :][wet_mask]
        local_min_dx = np.min(dx_wet) if len(dx_wet) > 0 else 1e10
        local_max_dx = np.max(dx_wet) if len(dx_wet) > 0 else 0
        local_min_h = np.min(grid.H[j_start:j_end, :][wet_mask]) if len(dx_wet) > 0 else 1e10
    else:
        local_min_dx = 1e10
        local_max_dx = 0
        local_min_h = 1e10
    
    global_min_dx = mpi.global_min(local_min_dx)
    global_max_dx = mpi.global_max(local_max_dx)
    global_min_h = mpi.global_min(local_min_h)
    
    if mpi.rank == 0:
        print(f"    Min dx (Wet): {global_min_dx:.1f} m  | Max dx: {global_max_dx:.1f} m")
        print(f"    Min H : {global_min_h:.1f} m")
        
        if global_min_dx < 2000.0:
            print("!!! WARNING: Small dx (<2km) detected. Risk of instability.")


def check_cfl_condition_parallel(grid, mpi, dt, g):
    """Check CFL condition with parallel reductions."""
    if mpi.rank == 0:
        print(">>> [Diagnostics] Checking CFL Condition...")
    
    j_start = mpi.j_offset
    j_end = mpi.j_offset + mpi.local_ny
    
    c = np.sqrt(g * grid.H[j_start:j_end, :])
    c[c < 0.1] = 0.1
    
    min_dx = np.minimum(grid.dx_u[j_start:j_end, :], grid.dx_v[j_start:j_end, :])
    min_dx[min_dx < 1.0] = 1.0
    
    cfl_grav = c * dt / min_dx
    local_max_cfl = np.max(cfl_grav * grid.mask[j_start:j_end, :])
    
    global_max_cfl = mpi.global_max(local_max_cfl)
    
    if mpi.rank == 0:
        print(f"    Max Gravity CFL Number: {global_max_cfl:.4f}")


def main():
    """Main simulation function."""
    # Initialize MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    stage_trace_enabled = os.environ.get("TIDE_STAGE_TRACE", "1") != "0"
    stage = PhaseTracer(rank, enabled=stage_trace_enabled)
    warmup_enabled = _env_flag("TIDE_NUMBA_WARMUP", "1")
    trace_sal_update = _env_flag("TIDE_TRACE_SAL_UPDATE", "0")
    heartbeat_with_diss = _env_flag("TIDE_HEARTBEAT_DISSIP", "1")

    walltime_limit_sec = _parse_slurm_timelimit_seconds(os.environ.get("SLURM_TIMELIMIT"))
    job_start_epoch = _parse_epoch_seconds(
        os.environ.get("TIDE_JOB_START_EPOCH", os.environ.get("SLURM_JOB_START_TIME"))
    )
    try:
        output_guard_min_remaining = max(
            0, int(os.environ.get("TIDE_OUTPUT_GUARD_SEC", "120"))
        )
    except ValueError:
        output_guard_min_remaining = 120
    output_guard_enabled = (
        walltime_limit_sec is not None
        and job_start_epoch is not None
        and output_guard_min_remaining > 0
    )
    
    if rank == 0:
        print("=" * 60)
        print("  MPI-Parallel Global Barotropic Tide Model")
        print("=" * 60)
        print(f"  Running with {size} MPI processes")
        print("=" * 60)
        print(f">>> [Numba] Warmup: {'on' if warmup_enabled else 'off'}")
        print(f">>> [Trace] SAL stage trace: {'on' if trace_sal_update else 'off'}")
        print(f">>> [Diag] Heartbeat dissipation: {'on' if heartbeat_with_diss else 'off'}")
        if output_guard_enabled:
            print(
                ">>> [Output Guard] Enabled: "
                f"min_remaining={output_guard_min_remaining}s, "
                f"walltime={walltime_limit_sec}s"
            )
        else:
            print(">>> [Output Guard] Disabled (missing walltime/start-epoch metadata)")
        stage.mark("startup", f"stage_trace={'on' if stage_trace_enabled else 'off'}")
    
    # Parse arguments
    stage.start("parse_args")
    args = parse_arguments()
    stage.end("parse_args", extra=f"config={args.config_file}")
    
    # Load configuration (pass rank to avoid duplicate prints)
    stage.start("config_load")
    try:
        Config.load_from_toml(args.config_file, rank=rank)
    except Exception as e:
        stage.end("config_load", extra="failed")
        if rank == 0:
            print(f"!!! Error loading configuration: {e}")
        sys.exit(1)
    stage.end("config_load")
    
    # Create output directory
    stage.start("prepare_output_dir", extra=f"output_dir={Config.OUTPUT_DIR}")
    if rank == 0:
        if not os.path.exists(Config.OUTPUT_DIR):
            os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    comm.Barrier()
    stage.end("prepare_output_dir")
    
    # [CRITICAL] Pre-compile Numba kernels to avoid cache race conditions
    if warmup_enabled:
        stage.start("numba_warmup")
        warmup_numba_kernels(comm, rank, size)
        stage.end("numba_warmup")
    elif rank == 0:
        print(">>> [Numba] Warmup skipped (TIDE_NUMBA_WARMUP=0).")
    
    # Load global grid dimensions (rank 0 only, then broadcast)
    stage.start("grid_dimensions")
    if rank == 0:
        print(f"\n>>> Loading grid dimensions from {Config.GRID_FILE}...")
        global_ny, global_nx = load_global_grid_dimensions(Config.GRID_FILE)
        print(f"    Global grid: {global_ny} x {global_nx}")
    else:
        global_ny, global_nx = None, None
    global_ny = comm.bcast(global_ny, root=0)
    global_nx = comm.bcast(global_nx, root=0)
    stage.end("grid_dimensions", extra=f"global={global_ny}x{global_nx}")
    
    # Initialize MPI manager
    stage.start("mpi_manager_init")
    mpi = MPIManager(global_ny, global_nx, halo_width=Config.halo_width)
    timer = MPITimer(mpi)
    stage.end("mpi_manager_init", extra=f"ranks={size}")
    
    # Initialize parallel grid
    stage.start("grid_init")
    timer.start('grid_init')
    grid = RotatedGridMPI(mpi)
    timer.stop('grid_init')
    stage.end("grid_init")
    
    stage.start("grid_diagnostics")
    check_grid_health_parallel(grid, mpi)
    check_cfl_condition_parallel(grid, mpi, Config.dt, Config.g)
    stage.end("grid_diagnostics")
    
    # Allocate state variables
    stage.start("state_allocation")
    u = mpi.allocate_local_array()
    v = mpi.allocate_local_array()
    zeta = mpi.allocate_local_array()
    zeta_sal = mpi.allocate_local_array()
    
    # Viscosity AB3 History
    visc_u_old = mpi.allocate_local_array()
    visc_u_old2 = mpi.allocate_local_array()
    visc_v_old = mpi.allocate_local_array()
    visc_v_old2 = mpi.allocate_local_array()
    curr_visc_u = mpi.allocate_local_array()
    curr_visc_v = mpi.allocate_local_array()

    # Advection AB3 History - Only allocate if advection is enabled
    if Config.enable_advection:
        adv_u_old = mpi.allocate_local_array()
        adv_u_old2 = mpi.allocate_local_array()
        adv_v_old = mpi.allocate_local_array()
        adv_v_old2 = mpi.allocate_local_array()
        curr_adv_u = mpi.allocate_local_array() 
        curr_adv_v = mpi.allocate_local_array()
    else:
        # Pre-allocate zeros that won't be modified
        adv_u_old = adv_u_old2 = adv_v_old = adv_v_old2 = None
        curr_adv_u = mpi.allocate_local_array()  # Still needed for AB3 weights
        curr_adv_v = mpi.allocate_local_array() 
    
    # Effective terms after AB3
    visc_u_eff = mpi.allocate_local_array()
    visc_v_eff = mpi.allocate_local_array()
    adv_u_eff = mpi.allocate_local_array()
    adv_v_eff = mpi.allocate_local_array()
    stage.end("state_allocation")
    
    # Hot start logic
    stage.start("hot_start")
    timer.start('hot_start')
    is_hot_start, start_step, hs_u, hs_v, hs_zeta, hs_visc, hs_base_date_str = \
        attempt_hot_start_parallel(mpi, grid, Config.OUTPUT_DIR, Config.dt)
    timer.stop('hot_start')
    stage.end("hot_start", extra=f"enabled={is_hot_start}")
    
    force_physics_warmup = False
    
    if is_hot_start:
        u[:] = hs_u[:]
        v[:] = hs_v[:]
        zeta[:] = hs_zeta[:]
        
        if hs_base_date_str and rank == 0:
            try:
                file_start_time = datetime.strptime(hs_base_date_str, "%Y-%m-%d %H:%M:%S")
                if file_start_time != Config.START_TIME:
                    print(f"!!! [Hot Start] Overwriting Config.START_TIME to {file_start_time}")
                    Config.START_TIME = file_start_time
            except:
                pass
        Config.START_TIME = mpi.broadcast(Config.START_TIME, root=0)
        
        if hs_visc:
            curr_visc_u[:] = hs_visc['curr_u'][:]
            curr_visc_v[:] = hs_visc['curr_v'][:]
            visc_u_old[:] = hs_visc['u_old'][:]
            visc_u_old2[:] = hs_visc['u_old2'][:]
            visc_v_old[:] = hs_visc['v_old'][:]
            visc_v_old2[:] = hs_visc['v_old2'][:]
        else:
            if rank == 0: print(">>> [Hot Start] Physics history missing. Enforcing warm-up.")
            force_physics_warmup = True
    
    # Time logic
    steps_to_add = int(round((Config.run_days * 86400) / Config.dt))
    total_steps = start_step + steps_to_add
    
    # Initialize managers
    stage.start("forcing_init")
    timer.start('forcing_init')
    forcing = ForcingManagerMPI(grid, mpi)
    timer.stop('forcing_init')
    stage.end("forcing_init")
    
    stage.start("solver_init")
    timer.start('solver_init')
    solver = ImplicitSolverMPI(grid, mpi, Config.dt)
    timer.stop('solver_init')
    stage.end("solver_init")
    
    stage.start("io_init")
    io_manager = ParallelIO(mpi, grid, Config.OUTPUT_DIR, Config.START_TIME)
    stage.end("io_init")
    
    # Work arrays
    u_new = mpi.allocate_local_array()
    v_new = mpi.allocate_local_array()
    u_star = mpi.allocate_local_array()
    v_star = mpi.allocate_local_array()
    u_pred = mpi.allocate_local_array()
    v_pred = mpi.allocate_local_array()
    # grad_zeta_u/v removed - now computed inline in fused predictor kernel
    Ah_map = mpi.allocate_local_array()
    div_Hu_star = mpi.allocate_local_array()
    
    # [NEW] Intermediate arrays for Vector Invariant Advection
    KE_center = mpi.allocate_local_array()
    Zeta_corner = mpi.allocate_local_array()
    
    # Intervals
    save_step_interval = max(1, int(Config.output_interval / Config.dt))
    log_step_interval = max(1, int(3600.0 / Config.dt))
    sal_step_interval = max(1, int(Config.sal_update_interval / Config.dt))
    
    # Physics settings
    use_manning = (Config.friction_scheme == 'manning')
    use_smag = (Config.viscosity_scheme == 'smagorinsky')
    
    # Background Ah for Smagorinsky (kept constant as per typical usage, or could be ramped if desired, but here we focus on Cs)
    Ah_base_val = Config.A_h / 10.0 if use_smag else Config.A_h
    
    # Initialize Ah_map with start values to be safe
    Ah_map[:] = Config.A_h
    
    # Pre-compute ramp duration in seconds
    ramp_duration_sec = Config.ramp_up_days * 86400.0
    
    j_start = mpi.j_offset
    j_end = mpi.j_offset + mpi.local_ny
    
    if rank == 0:
        print(f"\n>>> Starting Simulation Loop...")
        print(f"    Ramp-up duration: {Config.ramp_up_days} days ({ramp_duration_sec:.1f} s)")
        if use_smag:
            print(f"    Viscosity Scheme: Smagorinsky (Ramping Cs: 0.1 -> {Config.smag_constant})")
        else:
            print(f"    Viscosity Scheme: Constant (Ramping Ah: 100.0 -> {Config.A_h})")
            
        if Config.enable_advection:
            print(f"    Advection Scheme: Vector Invariant (Optimized for Rotated Grid)")
            print(f"    Note: Using Centered Metrics (dx_c/dy_c) for KE Gradient")
        else:
            print(f"    Advection: Disabled")
        
        if Config.wave_drag_min_depth > 0:
            print(f"    Wave Drag: Shallow water limit at H < {Config.wave_drag_min_depth}m")
    
    stage.start("simulation_loop", extra=f"start_step={start_step}, total_steps={total_steps}")
    mpi.barrier()
    sim_start_clock = time.time()
    early_exit_reason = None
    
    try:
        for step in range(start_step + 1, total_steps + 1):
            t = step * Config.dt
            
            # --- 0. Ramp Logic ---
            # Calculate ramp factor (0.0 to 1.0)
            if t < ramp_duration_sec:
                ramp_factor = t / ramp_duration_sec
            else:
                ramp_factor = 1.0
            
            # --- A. Forcing ---
            timer.start('forcing')
            if Config.enable_sal:
                if step % sal_step_interval == 0:
                    if trace_sal_update:
                        stage.start("sal_update", extra=f"step={step}, sim_t={t:.1f}s")
                    zeta_sal[:] = forcing.compute_sal(zeta)[:]
                    if trace_sal_update:
                        stage.end("sal_update", extra=f"step={step}")
            else:
                zeta_sal[:] = 0.0
            
            zeta_eq = forcing.get_equilibrium_tide(t) * ramp_factor
            zeta_eff = zeta - (zeta_eq + zeta_sal)
            timer.stop('forcing')
            
            # --- B. Diagnostics (Extended version for logging) ---
            if step % log_step_interval == 0:
                timer.start('diagnostics')
                # Compute max zeta for stability check
                local_max_z = np.max(np.abs(mpi.get_interior_view(zeta)))
                max_z = mpi.global_max(local_max_z)
                
                # Compute max velocity magnitude (Umax)
                speed_local = np.sqrt(u[j_start:j_end, :]**2 + v[j_start:j_end, :]**2)
                local_max_u = np.max(speed_local * grid.mask[j_start:j_end, :])
                max_u = mpi.global_max(local_max_u)
                
                # Compute total global dissipation
                global_diss_total = None
                if heartbeat_with_diss:
                    d_bot, d_wave, d_visc = compute_dissipation_diagnostics(
                        u, v, grid.H, grid.mask, grid.C_xx, grid.C_yy, grid.C_xy,
                        curr_visc_u, curr_visc_v,
                        Config.r_fric, Config.rho_w, Config.enable_drag_cap, Config.drag_cap_value,
                        Config.wave_drag_scale,
                        use_manning, Config.manning_n,
                        j_start, j_end
                    )
                    # Sum dissipation over local domain (W) and convert to TW
                    local_diss_total = np.sum(
                        (d_bot[j_start:j_end, :] + d_wave[j_start:j_end, :] + d_visc[j_start:j_end, :])
                        * grid.area[j_start:j_end, :]
                    )
                    global_diss_total = mpi.global_sum(local_diss_total) / 1e12  # Convert to TW
                
                timer.stop('diagnostics')
                
                if rank == 0:
                    elapsed = time.time() - sim_start_clock
                    steps_done = step - start_step
                    eta = "..."
                    if steps_done > 0:
                        speed = elapsed / steps_done
                        rem_sec = speed * (total_steps - step)
                        eta = f"{int(rem_sec//3600):02d}:{int((rem_sec%3600)//60):02d}"
                    stage.mark("heartbeat", extra=f"step={step}, sim_t={t:.1f}s, elapsed={elapsed:.1f}s")
                    if global_diss_total is None:
                        print(f"Step {step:06d} | Z_max={max_z:.2f}m | U_max={max_u:.2f}m/s | ETA={eta}")
                    else:
                        print(
                            f"Step {step:06d} | Z_max={max_z:.2f}m | U_max={max_u:.2f}m/s | "
                            f"Diss={global_diss_total:.2f}TW | ETA={eta}"
                        )
                
                if mpi.broadcast((max_z > 50.0), root=0):
                    if rank == 0: print("!!! Instability Detected (Z > 50m).")
                    break
            
            # --- C. Physics ---
            timer.start('physics')
            
            # 1. Halo Exchange (Pre-requisite for derivatives)
            mpi.halo_exchange_multiple([u, v, zeta_eff])
            
            # 2. Viscosity (Smagorinsky + Laplacian)
            # [MODIFIED] Dynamic Ramp-Up for Viscosity Parameters
            if use_smag:
                # Ramp Cs from 0.1 to Config.smag_constant
                current_smag_c = 0.1 + (Config.smag_constant - 0.1) * ramp_factor
                
                compute_smagorinsky_coeff(
                    u, v, grid.mask, grid.dx_c, grid.dy_c, grid.dx_u, grid.dy_u, grid.dx_v, grid.dy_v,
                    current_smag_c, Ah_base_val, Ah_map, j_start, j_end
                )
                mpi.halo_exchange(Ah_map)
            else:
                # Ramp Ah from 100.0 to Config.A_h
                current_Ah = 100.0 + (Config.A_h - 100.0) * ramp_factor
                Ah_map[:] = current_Ah
            
            compute_viscosity_only(
                u, v, grid.mask, grid.dx_c, grid.dy_c, grid.dx_u, grid.dy_u, grid.dx_v, dy_v=grid.dy_v,
                Ah_map=Ah_map, out_visc_u=curr_visc_u, out_visc_v=curr_visc_v, j_start=j_start, j_end=j_end
            )
            
            # 3. Advection (Nonlinear) - Vector Invariant Form
            # [OPTIMIZED] Only compute if advection is enabled
            if Config.enable_advection:
                # Step 3a: Pre-compute Kinetic Energy (at centers)
                compute_kinetic_energy(u, v, grid.mask, KE_center, j_start, j_end)
                
                # Step 3b: Pre-compute Relative Vorticity (at corners)
                compute_relative_vorticity(u, v, grid.mask, grid.dx_u, grid.dy_v, grid.area, 
                                          Zeta_corner, j_start, j_end)
                
                # Step 3c: Halo Exchange for intermediate fields
                mpi.halo_exchange_multiple([KE_center, Zeta_corner])
                
                # Step 3d: Compute Fluxes using pre-computed fields
                compute_advection_fluxes(
                    u, v, grid.mask, grid.dx_c, grid.dy_c, 
                    KE_center, Zeta_corner,
                    curr_adv_u, curr_adv_v, 
                    j_start, j_end
                )
            # [OPTIMIZED] Skip zeroing arrays when advection disabled (already zero initialized)

            # 4. AB3 Time Stepping
            rel_step = step - start_step if force_physics_warmup else step
            
            if rel_step == 1: # Euler
                c1, c2, c3 = 1.0, 0.0, 0.0
            elif rel_step == 2: # AB2
                c1, c2, c3 = 1.5, -0.5, 0.0
            else: # AB3
                c1, c2, c3 = 23./12., -16./12., 5./12.
            
            # Apply weights
            visc_u_eff[j_start:j_end, :] = (c1 * curr_visc_u[j_start:j_end, :] + 
                                            c2 * visc_u_old[j_start:j_end, :] + 
                                            c3 * visc_u_old2[j_start:j_end, :])
            visc_v_eff[j_start:j_end, :] = (c1 * curr_visc_v[j_start:j_end, :] + 
                                            c2 * visc_v_old[j_start:j_end, :] + 
                                            c3 * visc_v_old2[j_start:j_end, :])
            
            # [OPTIMIZED] Skip advection AB3 if disabled
            if Config.enable_advection:
                adv_u_eff[j_start:j_end, :] = (c1 * curr_adv_u[j_start:j_end, :] + 
                                               c2 * adv_u_old[j_start:j_end, :] + 
                                               c3 * adv_u_old2[j_start:j_end, :])
                adv_v_eff[j_start:j_end, :] = (c1 * curr_adv_v[j_start:j_end, :] + 
                                               c2 * adv_v_old[j_start:j_end, :] + 
                                               c3 * adv_v_old2[j_start:j_end, :])
            # else: adv_u_eff/adv_v_eff already zero from initialization
            
            # Update History - [OPTIMIZED] Use reference swap instead of array copy
            # This avoids expensive memory copies every timestep
            visc_u_old2, visc_u_old, curr_visc_u = visc_u_old, curr_visc_u, visc_u_old2
            visc_v_old2, visc_v_old, curr_visc_v = visc_v_old, curr_visc_v, visc_v_old2
            
            if Config.enable_advection:
                adv_u_old2, adv_u_old, curr_adv_u = adv_u_old, curr_adv_u, adv_u_old2
                adv_v_old2, adv_v_old, curr_adv_v = adv_v_old, curr_adv_v, adv_v_old2
            
            # 5+6. [OPTIMIZED] Fused Pressure Gradient + Predictor Step
            compute_predictor_fused(
                u, v, zeta_eff, grid.mask, grid.dx_u, grid.dy_v, Config.g, Config.dt,
                visc_u_eff, visc_v_eff, adv_u_eff, adv_v_eff,
                u_pred, v_pred, j_start, j_end
            ) 
            
            mpi.halo_exchange_multiple([u_pred, v_pred])
            
            # 7. Implicit Coriolis
            apply_implicit_coriolis_friction(
                u_pred, v_pred, grid.H, grid.mask, grid.C_xx, grid.C_yy, grid.C_xy, 
                grid.f, Config.dt, Config.r_fric, Config.manning_n, use_manning,
                Config.rho_w, Config.enable_drag_cap, Config.drag_cap_value, Config.wave_drag_scale,
                u_star, v_star, j_start, j_end
            )
            mpi.halo_exchange_multiple([u_star, v_star])
            
            timer.stop('physics')
            
            # --- D. Solver ---
            timer.start('solver')
            div_result = calculate_div_Hu(u_star, v_star, grid.H, grid.mask, grid.area, grid.dy_u, grid.dx_v, j_start, j_end)
            div_Hu_star[j_start:j_end, :] = div_result[j_start:j_end, :]
            
            rhs = -Config.dt * div_Hu_star
            d_zeta = solver.solve(rhs)
            
            zeta[j_start:j_end, :] += d_zeta[j_start:j_end, :]
            mpi.halo_exchange(zeta); mpi.halo_exchange(d_zeta)
            
            update_velocity_correction(u_star, v_star, d_zeta, grid.mask, u_new, v_new, Config.g, Config.dt, Config.theta, grid.dx_u, grid.dy_v, j_start, j_end)
            u[j_start:j_end, :] = u_new[j_start:j_end, :]
            v[j_start:j_end, :] = v_new[j_start:j_end, :]
            mpi.halo_exchange_multiple([u, v])
            timer.stop('solver')
            
            # --- F. Filter ---
            if Config.enable_shapiro:
                timer.start('filter')
                zeta[:] = apply_shapiro_filter_zeta(zeta, grid.mask, Config.shapiro_strength, j_start, j_end)[:]
                u[:] = apply_shapiro_filter_u(u, grid.mask, Config.shapiro_strength, j_start, j_end)[:]
                v[:] = apply_shapiro_filter_v(v, grid.mask, Config.shapiro_strength, j_start, j_end)[:]
                mpi.halo_exchange_multiple([zeta, u, v])
                timer.stop('filter')
            
            # --- G. Output ---
            if step % save_step_interval == 0:
                skip_output_for_guard = False
                guard_extra = None
                if rank == 0 and output_guard_enabled:
                    elapsed_wall = time.time() - job_start_epoch
                    remaining_wall = walltime_limit_sec - elapsed_wall
                    if remaining_wall < output_guard_min_remaining:
                        skip_output_for_guard = True
                        guard_extra = (
                            f"step={step}, sim_t={t:.1f}s, "
                            f"remaining={remaining_wall:.1f}s < guard={output_guard_min_remaining}s"
                        )
                skip_output_for_guard = mpi.broadcast(skip_output_for_guard, root=0)
                guard_extra = mpi.broadcast(guard_extra, root=0)
                if skip_output_for_guard:
                    if rank == 0:
                        stage.mark("output_frame", extra="SKIP_GUARD")
                        if guard_extra:
                            print(f">>> [Output Guard] {guard_extra}")
                        print(">>> [Output Guard] Skip output_frame and exit loop for graceful handoff.")
                    early_exit_reason = "output_guard"
                    break

                stage.start("output_frame", extra=f"step={step}, sim_t={t:.1f}s")
                timer.start('output')
                d_bot, d_wave, d_visc = compute_dissipation_diagnostics(
                    u, v, grid.H, grid.mask, grid.C_xx, grid.C_yy, grid.C_xy,
                    curr_visc_u, curr_visc_v,
                    Config.r_fric, Config.rho_w, Config.enable_drag_cap, Config.drag_cap_value,
                    Config.wave_drag_scale,
                    use_manning, Config.manning_n,
                    j_start, j_end
                )
                io_manager.save_frame(t, zeta, u, v, curr_visc_u, curr_visc_v,
                                     d_bot, d_wave, d_visc,
                                     visc_u_old, visc_u_old2, visc_v_old, visc_v_old2)
                timer.stop('output')
                stage.end("output_frame", extra=f"step={step}")
    
    finally:
        stage.start("io_finalize")
        io_manager.close_file()
        stage.end("io_finalize")
    
    mpi.barrier()
    stage.end("simulation_loop")
    total_time = time.time() - sim_start_clock
    if rank == 0:
        print(f"\n>>> Simulation Finished.")
        print(f"    Total wall time: {total_time:.1f} s")
        if early_exit_reason == "output_guard":
            print("    Exit reason: output guard (preserve walltime budget)")
    timer.report()
    mpi.finalize()


if __name__ == "__main__":
    main()
