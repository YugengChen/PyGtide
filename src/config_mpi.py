# config_mpi.py
"""
MPI-Parallel Global Tide Model Configuration
Designed for DKRZ Levante HPC System
"""
import os
import sys
from datetime import datetime

try:
    import tomllib  # Python 3.11+
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        print("Error: standard library 'tomllib' (Python 3.11+) or 'tomli' package is required.")
        print("Pip install tomli")
        sys.exit(1)

class Config:
    """
    Configuration container for the MPI version.
    """
    # ==========================
    # Defaults
    # ==========================
    GRID_FILE = "grid.nc"
    BATHY_FILE = "bathy.nc"
    DRAG_FILE = "drag.nc"
    OUTPUT_DIR = "output"
    
    # [NEW] Love Number File Path
    LOVE_FILE = "PREM-LLNs-truncated.dat"
    
    START_TIME = "2024-01-01 00:00:00"
    dt = 100.0
    run_days = 1.0
    ramp_up_days = 0.5
    output_interval = 3600.0
    
    g = 9.81
    r_earth = 6371000.0
    omega = 7.292115e-5
    rho_w = 1025.0
    rho_e = 5517.0
    
    theta = 0.6
    love_factor = 0.69
    
    # --- Tide Constituent Settings ---
    use_harmonic_constituents = True
    constituents = ["M2"]

    # --- Friction Settings ---
    friction_scheme = 'linear' 
    r_fric = 0.0025      
    manning_n = 0.025    
    
    # --- Viscosity Settings ---
    viscosity_scheme = 'constant'
    A_h = 500.0          
    smag_constant = 0.1  
    
    # --- Nonlinear Advection (NEW) ---
    enable_advection = False  # off by default; enabling it adds computational cost
    
    min_depth = 10.0
    
    # --- Wave Drag Settings ---
    enable_drag_cap = True       # cap the local wave-drag power (W/m^2)
    drag_cap_value = 10.0
    wave_drag_scale = 1.0 
    wave_drag_min_depth = 100.0  # wave drag set to zero where depth < this value (m)
    
    # --- Shapiro Filter Settings ---
    enable_shapiro = False   
    shapiro_strength = 0.05  
    
    # --- SAL Settings ---
    enable_sal = True
    sal_update_interval = 100.0 
    sal_approximation = False 
    sal_linear_coeff = 0.10   
    sal_lmax = 60
    
    use_ephemerides = True
    enable_wave_drag = True

    # ==========================
    # MPI Parallel Settings
    # ==========================
    # Iterative solver settings for parallel computation
    solver_max_iter = 500       # Maximum PCG iterations
    solver_tolerance = 1e-8     # Convergence tolerance
    solver_precond = 'jacobi'   # Preconditioner: 'jacobi' or 'none'
    
    # Domain decomposition settings
    decomp_method = 'latitude'  # 'latitude' (1D) or '2d' (not implemented yet)
    
    # Halo exchange width
    halo_width = 1              # Number of ghost cells on each side
    
    
    
    @classmethod
    def load_from_toml(cls, config_path, rank=0):
        """
        Load configuration from TOML file.
        
        Args:
            config_path: Path to the TOML configuration file
            rank: MPI rank (only rank 0 prints messages). Default is 0 for non-MPI usage.
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        if rank == 0:
            print(f">>> Loading configuration from: {config_path}")
        
        with open(config_path, "rb") as f:
            data = tomllib.load(f)
        
        for section, values in data.items():
            for key, value in values.items():
                if hasattr(cls, key) or key.isupper() or key.islower(): 
                    setattr(cls, key, value)
        
        if isinstance(cls.START_TIME, str):
            try:
                cls.START_TIME = datetime.fromisoformat(cls.START_TIME)
            except ValueError:
                cls.START_TIME = datetime.strptime(cls.START_TIME, "%Y-%m-%d %H:%M:%S")

        if rank == 0:
            print(">>> Configuration loaded successfully.")
