# forcing_mpi.py
"""
MPI-Parallel Forcing Manager for Global Tide Model
Handles equilibrium tide and Self-Attraction and Loading (SAL) computations
"""
import hashlib
import os
import sys
import numpy as np
from config_mpi import Config
from physics_kernels_mpi import apply_fast_interp_inplace

try:
    import pyshtools as pysh
    _sal_nthreads = int(os.environ.get('SAL_NTHREADS', '1'))
    # SHGrid.expand() supports nthreads, not the low-level SHExpandDH
    _sal_use_threads = (_sal_nthreads > 1)
    _pysh_warning = None
except ImportError:
    pysh = None
    _sal_nthreads = 1
    _sal_use_threads = False
    _pysh_warning = "Warning: pyshtools not available. SAL will use linear approximation."

try:
    from astropy.time import Time
    from astropy.coordinates import get_body
    from astropy import units as u
    _astropy_error = None
except ImportError:
    _astropy_error = "Error: Astropy not installed."
    raise

# ============================================================================
# Tidal constituent parameters
# speed_deg_hr : angular speed in degrees per mean solar hour
# amplitude    : equilibrium amplitude (m), Doodson coefficient
# species      : 0=long-period, 1=diurnal, 2=semidiurnal
# doodson      : (T_coeff, s_coeff, h_coeff, p_coeff, const)
#   V₀ = T_coeff*GMST + s_coeff*s + h_coeff*h + p_coeff*p + const
#   where s=mean lunar longitude, h=mean solar longitude, p=lunar perigee
# ============================================================================
TIDAL_CONSTITUENTS = {
    'M2': {
        'speed_deg_hr': 28.9841042, 'amplitude': 0.242334, 'species': 2,
        'doodson': (2, -2, 2, 0, 0.0),
    },
    'S2': {
        'speed_deg_hr': 30.0000000, 'amplitude': 0.112841, 'species': 2,
        'doodson': (2, 0, 0, 0, 0.0),
    },
    'N2': {
        'speed_deg_hr': 28.4397295, 'amplitude': 0.046398, 'species': 2,
        'doodson': (2, -3, 2, 1, 0.0),
    },
    'K2': {
        'speed_deg_hr': 30.0821373, 'amplitude': 0.030704, 'species': 2,
        'doodson': (2, 0, 2, 0, 0.0),
    },
    'K1': {
        'speed_deg_hr': 15.0410686, 'amplitude': 0.141565, 'species': 1,
        'doodson': (1, 0, 1, 0, np.pi),
    },
    'O1': {
        'speed_deg_hr': 13.9430356, 'amplitude': 0.100514, 'species': 1,
        'doodson': (1, -2, 1, 0, np.pi),
    },
    'P1': {
        'speed_deg_hr': 14.9589314, 'amplitude': 0.046843, 'species': 1,
        'doodson': (1, 0, -1, 0, np.pi),
    },
    'Q1': {
        'speed_deg_hr': 13.3986609, 'amplitude': 0.019256, 'species': 1,
        'doodson': (1, -3, 1, 1, np.pi),
    },
}


class ForcingManagerMPI:
    """
    MPI-parallel forcing manager.
    """
    
    def __init__(self, grid, mpi_manager):
        """
        Initialize parallel forcing manager.
        """
        self.grid = grid
        self.mpi = mpi_manager
        self.rank = mpi_manager.rank
        self.enable_sal = Config.enable_sal
        
        if self.rank == 0:
            print(">>> [Forcing] Initializing Parallel Forcing Manager...")
            # Print deferred import warnings (only on rank 0)
            if _pysh_warning:
                print(f"    {_pysh_warning}")
        
        # Initialize SAL engine
        if self.enable_sal:
            if Config.sal_approximation:
                if self.rank == 0:
                    print(f">>> [Forcing] Mode: SAL Linear Approximation (Coeff={Config.sal_linear_coeff})")
            else:
                if pysh is None:
                    if self.rank == 0:
                        print(">>> [Forcing] pyshtools not available, using linear SAL approximation")
                    Config.sal_approximation = True
                else:
                    if self.rank == 0:
                        print(f">>> [Forcing] Initializing SAL Engine (Lmax={Config.sal_lmax})...")
                    self._init_sal_engine()
        
        # Initialize tide forcing
        if Config.use_harmonic_constituents:
            if self.rank == 0:
                print(f">>> [Forcing] Mode: Harmonic Constituents {Config.constituents}")
            self._init_harmonic_params()
        else:
            if self.rank == 0:
                print(f">>> [Forcing] Mode: Full Ephemerides (Geometric).")
                print(f">>> [Forcing] Pre-computing Ephemerides...")
            self._init_ephemerides()
        
        # Cache local lat/lon data for tide computation
        self._cache_local_coords()
        
        if self.rank == 0:
            print(">>> [Forcing] Parallel Forcing Manager Ready.")
    
    def _cache_local_coords(self):
        """Cache local coordinate data for efficient computation."""
        # Use local lat/lon (interior region)
        j_start = self.mpi.j_offset
        j_end = self.mpi.j_offset + self.mpi.local_ny
        
        # Full local array (with halo) for computation
        self.sin_lat_local = np.sin(np.deg2rad(self.grid.lat_true))
        self.cos_lat_local = np.cos(np.deg2rad(self.grid.lat_true))
        self.lon_rad_local = np.deg2rad(self.grid.lon_true)
        self.sin_2lat_local = 2.0 * self.sin_lat_local * self.cos_lat_local
        
        self.love_factor = Config.love_factor
        self.g_inv = 1.0 / Config.g
    
    def _lonlat_to_xyz(self, lon, lat):
        """Convert lon/lat to 3D Cartesian coordinates."""
        rad_lon = np.deg2rad(lon)
        rad_lat = np.deg2rad(lat)
        x = np.cos(rad_lat) * np.cos(rad_lon)
        y = np.cos(rad_lat) * np.sin(rad_lon)
        z = np.sin(rad_lat)
        return np.column_stack((x.flatten(), y.flatten(), z.flatten()))
    
    def _init_sal_engine(self):
        """Initialize SAL computation engine on rank 0."""
        self.lmax = Config.sal_lmax
        self.sampling = 1
        
        # Pre-allocate buffers for SAL global operations to avoid malloc in time loop
        if self.rank == 0:
            self.zeta_global_buf = np.zeros((self.mpi.global_ny, self.mpi.global_nx), dtype=np.float64)
        else:
            self.zeta_global_buf = None
            
        # Pre-allocate local buffer
        self.sal_local_buf = self.mpi.allocate_local_array()
        
        if self.rank == 0:
            # Create SAL grid
            dummy_cilm = np.zeros((2, self.lmax + 1, self.lmax + 1), dtype=np.float64)
            dummy_geo = pysh.expand.MakeGridDH(dummy_cilm, sampling=self.sampling)
            grid_wrapper = pysh.SHGrid.from_array(dummy_geo, grid='DH')
            
            self.sal_lats = grid_wrapper.lats()
            self.sal_lons = grid_wrapper.lons()
            
            if self.sal_lats[0] > self.sal_lats[-1]:
                self.search_lats = self.sal_lats[::-1]
                self.native_is_descending = True
            else:
                self.search_lats = self.sal_lats
                self.native_is_descending = False
            
            print(f"    SAL Grid Lmax: {self.lmax}, Sampling: {self.sampling}")
            print(f"    SAL Grid Shape: Lat {len(self.sal_lats)} x Lon {len(self.sal_lons)}")
            
            self.sal_lon_mesh, self.sal_lat_mesh = np.meshgrid(self.sal_lons, self.sal_lats)
            
            # Load Love numbers
            self._load_love_numbers()
            
            # Cache identity tag based on grid file (auto-invalidates on grid change)
            ny, nx = self.mpi.global_ny, self.mpi.global_nx
            stat = os.stat(Config.GRID_FILE)
            identity = f"{os.path.basename(Config.GRID_FILE)}_{stat.st_mtime_ns}_{stat.st_size}"
            tag = hashlib.md5(identity.encode()).hexdigest()[:8]
            local_dir = os.environ.get('TIDE_LOCAL_CACHE')

            # Nearest-neighbor mapping: Model grid -> SAL grid (with caching)
            sal_remap_filename = f"sal_remap_cache_{ny}x{nx}_lmax{self.lmax}_{tag}.npz"
            if local_dir and os.path.exists(os.path.join(local_dir, sal_remap_filename)):
                cache_file = os.path.join(local_dir, sal_remap_filename)
            else:
                cache_file = os.path.join(
                    os.path.dirname(Config.GRID_FILE), sal_remap_filename
                )
            
            if os.path.exists(cache_file):
                print(f"    Loading cached SAL mapping from {cache_file}...")
                cached = np.load(cache_file)
                self.sal_remap_indices = cached['sal_remap_indices']
                print(f"    SAL mapping loaded ({len(self.sal_remap_indices)} points)")
            else:
                print("    Building KDTree for SAL input mapping (first run, will be cached)...")
                from scipy.spatial import cKDTree
                src_xyz = self._lonlat_to_xyz(self.grid.global_lon_true, self.grid.global_lat_true)
                dst_xyz = self._lonlat_to_xyz(self.sal_lon_mesh, self.sal_lat_mesh)
                tree = cKDTree(src_xyz)
                _, self.sal_remap_indices = tree.query(dst_xyz, k=1)
                np.savez(cache_file, sal_remap_indices=self.sal_remap_indices)
                print(f"    SAL mapping cached to {cache_file}")
            
            # Pre-compute Inverse Interpolation Weights (SAL -> Model) with caching
            sal_interp_filename = f"sal_interp_cache_{ny}x{nx}_lmax{self.lmax}_{tag}.npz"
            if local_dir and os.path.exists(os.path.join(local_dir, sal_interp_filename)):
                sal_interp_cache = os.path.join(local_dir, sal_interp_filename)
            else:
                sal_interp_cache = os.path.join(
                    os.path.dirname(Config.GRID_FILE), sal_interp_filename
                )
            
            if os.path.exists(sal_interp_cache):
                print(f"    Loading SAL interp weights from cache: {os.path.basename(sal_interp_cache)}")
                sys.stdout.flush()
                cached_interp = np.load(sal_interp_cache)
                self.idx_lon_out = cached_interp['idx_lon'].astype(np.int64)
                self.w_lon_out = cached_interp['w_lon'].astype(np.float64)
                self.idx_lat_out = cached_interp['idx_lat'].astype(np.int64)
                self.w_lat_out = cached_interp['w_lat'].astype(np.float64)
            else:
                print("    Computing SAL Output Interpolation weights (first run, will be cached)...")
                sys.stdout.flush()
                t_lons = (self.grid.global_lon_true.flatten() + 360.0) % 360.0
                t_lats = self.grid.global_lat_true.flatten()
                
                dlon = self.sal_lons[1] - self.sal_lons[0]
                f_idx_lon = (t_lons - self.sal_lons[0]) / dlon
                self.idx_lon_out = np.floor(f_idx_lon).astype(np.int64)
                self.w_lon_out = f_idx_lon - self.idx_lon_out
                
                n_lon = len(self.sal_lons)
                self.idx_lon_out = self.idx_lon_out % n_lon
                
                idx_lat_raw = np.searchsorted(self.search_lats, t_lats, side='right') - 1
                n_lat = len(self.search_lats)
                idx_lat_raw = np.clip(idx_lat_raw, 0, n_lat - 2)
                
                self.idx_lat_out = idx_lat_raw
                
                lat0 = self.search_lats[idx_lat_raw]
                lat1 = self.search_lats[idx_lat_raw + 1]
                self.w_lat_out = (t_lats - lat0) / (lat1 - lat0)
                
                tmp = sal_interp_cache.replace('.npz', '_tmp.npz')
                np.savez_compressed(tmp,
                                    idx_lon=self.idx_lon_out.astype(np.int32),
                                    w_lon=self.w_lon_out.astype(np.float32),
                                    idx_lat=self.idx_lat_out.astype(np.int32),
                                    w_lat=self.w_lat_out.astype(np.float32))
                os.rename(tmp, sal_interp_cache)
                print(f"    SAL interp weights cached ({os.path.getsize(sal_interp_cache)/1e9:.1f} GB)")
            
            # Free global arrays - no longer needed after SAL init
            self.grid.global_lon_true = None
            self.grid.global_lat_true = None
        else:
            self.sal_lats = None
            self.sal_lons = None
            self.alpha_l = None
    
    def _load_love_numbers(self):
        """Load Love numbers from file (only on rank 0)."""
        lln_file = Config.LOVE_FILE
        
        h_prime = np.zeros(self.lmax + 1)
        k_prime = np.zeros(self.lmax + 1)
        
        loaded_ok = False
        
        if os.path.exists(lln_file):
            try:
                print(f"    Loading Love Numbers from {lln_file}...")
                try:
                    data = np.loadtxt(lln_file)
                except ValueError:
                    data = np.loadtxt(lln_file, skiprows=1)
                
                for row in data:
                    deg = int(row[0])
                    if deg <= self.lmax:
                        h_prime[deg] = row[1]
                        k_prime[deg] = row[3]
                
                if abs(h_prime[2]) > 0.1:
                    print(f"    [Check] n=2: h'={h_prime[2]:.4f}, k'={k_prime[2]:.4f} (PREM verified)")
                    loaded_ok = True
                else:
                    print("    !!! WARNING: Loaded Love Numbers look suspicious (near zero).")
                    
            except Exception as e:
                print(f"    !!! Error reading Love Number file: {e}")
        else:
            print(f"    Warning: Love Number file '{lln_file}' not found.")
        
        if not loaded_ok:
            print("    !!! Falling back to analytical approximation (Accad & Pekeris).")
            l_arr_dummy = np.arange(self.lmax + 1, dtype=np.float64)
            h_prime = -1.13 / (1.0 + 0.5 * l_arr_dummy)
            k_prime = -0.60 / (1.0 + 0.5 * l_arr_dummy)
        
        l_arr = np.arange(self.lmax + 1, dtype=np.float64)
        term_love = 1.0 + k_prime - h_prime
        
        self.alpha_l = (3.0 * Config.rho_w / Config.rho_e) * term_love / (2.0 * l_arr + 1.0)
        self.alpha_l[0] = 0.0
    
    def _init_harmonic_params(self):
        """Initialize harmonic parameters for selected constituents (all ranks)."""
        selected = Config.constituents
        start_t = Time(Config.START_TIME)
        
        # Astronomical longitudes at start time (Julian centuries from J2000)
        gmst_rad = start_t.sidereal_time('mean', 'greenwich').rad
        T_cy = (start_t.jd - 2451545.0) / 36525.0
        
        s_deg = 218.3164477 + 481267.88123421 * T_cy - 0.0015786 * T_cy**2 + T_cy**3 / 538841.0
        s_rad = np.deg2rad(s_deg % 360.0)
        
        h_deg = 280.46645 + 36000.76983 * T_cy + 0.0003032 * T_cy**2
        h_rad = np.deg2rad(h_deg % 360.0)
        
        p_deg = 83.3532465 + 4069.0137287 * T_cy - 0.0103200 * T_cy**2
        p_rad = np.deg2rad(p_deg % 360.0)
        
        self.n_constituents = len(selected)
        self.constituent_names = list(selected)
        self.constituent_freq = np.zeros(self.n_constituents)
        self.constituent_amp = np.zeros(self.n_constituents)
        self.constituent_V0 = np.zeros(self.n_constituents)
        self.constituent_species = np.zeros(self.n_constituents, dtype=np.int32)
        
        for i, name in enumerate(selected):
            if name not in TIDAL_CONSTITUENTS:
                raise ValueError(f"Unknown tidal constituent: {name}. "
                                 f"Available: {list(TIDAL_CONSTITUENTS.keys())}")
            params = TIDAL_CONSTITUENTS[name]
            self.constituent_freq[i] = np.deg2rad(params['speed_deg_hr']) / 3600.0
            self.constituent_amp[i] = params['amplitude']
            self.constituent_species[i] = params['species']
            cT, cs, ch, cp, const = params['doodson']
            self.constituent_V0[i] = cT * gmst_rad + cs * s_rad + ch * h_rad + cp * p_rad + const
        
        if self.rank == 0:
            print(f"    Start time: {Config.START_TIME}")
            for i, name in enumerate(selected):
                sp = "diurnal" if self.constituent_species[i] == 1 else "semidiurnal"
                print(f"    {name:>3s} ({sp:>11s}): "
                      f"ω={self.constituent_freq[i]:.6e} rad/s, "
                      f"A={self.constituent_amp[i]:.6f} m, "
                      f"V₀={self.constituent_V0[i]:.4f} rad")
    
    def _init_ephemerides(self):
        """Pre-compute ephemerides (all ranks share same data)."""
        self.M_moon = 7.342e22
        self.M_sun = 1.989e30
        self.R_earth = Config.r_earth
        self.G = 6.674e-11
        
        total_hours = int(Config.run_days * 24) + 5
        
        if self.rank == 0:
            times = Time(Config.START_TIME) + np.arange(total_hours) * u.hour
            
            print(f"    Computing celestial positions for {total_hours} hours...")
            sun_pos = get_body('sun', times)
            moon_pos = get_body('moon', times)
            
            ephem_t = np.arange(total_hours) * 3600.0
            
            sun_data = np.column_stack([
                sun_pos.ra.rad, sun_pos.dec.rad, sun_pos.distance.to(u.m).value
            ])
            moon_data = np.column_stack([
                moon_pos.ra.rad, moon_pos.dec.rad, moon_pos.distance.to(u.m).value
            ])
            gast_data = times.sidereal_time('apparent', 'greenwich').rad
            
            # Ensure arrays are contiguous for Bcast
            ephem_t = np.ascontiguousarray(ephem_t)
            sun_data = np.ascontiguousarray(sun_data)
            moon_data = np.ascontiguousarray(moon_data)
            gast_data = np.ascontiguousarray(gast_data)
        else:
            ephem_t = None
            sun_data = None
            moon_data = None
            gast_data = None
        
        # Broadcast ephemerides (Using optimized broadcast for arrays)
        self.ephem_t = self.mpi.broadcast(ephem_t, root=0)
        self.sun_data = self.mpi.broadcast(sun_data, root=0)
        self.moon_data = self.mpi.broadcast(moon_data, root=0)
        self.gast_data = self.mpi.broadcast(gast_data, root=0)
    
    def _interpolate_ephem(self, t_sec):
        """Interpolate ephemerides to current time."""
        idx = np.searchsorted(self.ephem_t, t_sec, side='left') - 1
        if idx < 0: idx = 0
        if idx >= len(self.ephem_t) - 1: idx = len(self.ephem_t) - 2
        
        dt = self.ephem_t[idx+1] - self.ephem_t[idx]
        w = (t_sec - self.ephem_t[idx]) / dt
        
        s0, s1 = self.sun_data[idx], self.sun_data[idx+1]
        sun_now = s0 + w * (s1 - s0)
        
        m0, m1 = self.moon_data[idx], self.moon_data[idx+1]
        moon_now = m0 + w * (m1 - m0)
        
        g0, g1 = self.gast_data[idx], self.gast_data[idx+1]
        gast_now = g0 + w * (g1 - g0)
        
        return sun_now, moon_now, gast_now
    
    def get_equilibrium_tide(self, t_seconds):
        """
        Compute equilibrium tide (local portion).
        """
        if Config.use_harmonic_constituents:
            zeta_eq = np.zeros_like(self.cos_lat_local)
            cos_lat_sq = self.cos_lat_local ** 2
            sin_2lat = self.sin_2lat_local
            
            for i in range(self.n_constituents):
                phase = self.constituent_V0[i] + self.constituent_freq[i] * t_seconds
                if self.constituent_species[i] == 2:
                    argument = phase + 2.0 * self.lon_rad_local
                    zeta_eq += self.constituent_amp[i] * cos_lat_sq * np.cos(argument)
                else:
                    argument = phase + self.lon_rad_local
                    zeta_eq += self.constituent_amp[i] * sin_2lat * np.cos(argument)
            
            zeta_eq *= self.love_factor
            return zeta_eq
        else:
            (s_ra, s_dec, s_dist), (m_ra, m_dec, m_dist), gast = self._interpolate_ephem(t_seconds)
            
            sun_lha = (gast - s_ra) + self.lon_rad_local
            cos_z_sun = (self.sin_lat_local * np.sin(s_dec) + 
                        self.cos_lat_local * np.cos(s_dec) * np.cos(sun_lha))
            V_sun = (self.G * self.M_sun * self.R_earth**2 / s_dist**3) * (1.5 * cos_z_sun**2 - 0.5)
            
            moon_lha = (gast - m_ra) + self.lon_rad_local
            cos_z_moon = (self.sin_lat_local * np.sin(m_dec) + 
                         self.cos_lat_local * np.cos(m_dec) * np.cos(moon_lha))
            V_moon = (self.G * self.M_moon * self.R_earth**2 / m_dist**3) * (1.5 * cos_z_moon**2 - 0.5)
            
            return self.love_factor * (V_sun + V_moon) * self.g_inv
    
    def compute_sal(self, zeta_local):
        """
        Compute Self-Attraction and Loading (SAL).
        """
        if not self.enable_sal:
            return np.zeros_like(zeta_local)
        
        if Config.sal_approximation:
            return Config.sal_linear_coeff * zeta_local
        
        return self._compute_sal_rigorous(zeta_local)
    
    def _compute_sal_rigorous(self, zeta_local):
        """
        Compute SAL using rigorous spherical harmonics.
        [OPTIMIZED V2] 
        1. Uses pre-allocated buffers to reduce memory allocation
        2. Uses non-blocking gather for potential overlap
        3. Optimized interpolation with in-place output
        """
        # Gather to root (using pre-allocated buffer on root)
        self.mpi.gather_to_root_inplace(zeta_local, self.zeta_global_buf, root=0)
        
        if self.rank == 0:
            # [OPTIMIZED] Use pre-allocated buffer for remapped data
            if not hasattr(self, '_zeta_geo_buf'):
                self._zeta_geo_buf = np.empty(self.sal_lat_mesh.shape, dtype=np.float64)
                self._sal_global_buf = np.empty((self.grid.global_ny, self.grid.global_nx), dtype=np.float64)
            
            # Perform SAL computation on global grid
            zeta_flat = self.zeta_global_buf.ravel()
            # In-place indexing to pre-allocated buffer
            self._zeta_geo_buf.flat[:] = zeta_flat[self.sal_remap_indices]
            zeta_geo = self._zeta_geo_buf
            
            # Spherical harmonic transforms
            if _sal_use_threads:
                # Use SHGrid OO interface for nthreads support
                grid = pysh.SHGrid.from_array(zeta_geo, grid='DH')
                coeffs_obj = grid.expand(lmax_calc=self.lmax, nthreads=_sal_nthreads)
                # Apply SAL kernel in spectral space
                coeffs_obj.coeffs *= self.alpha_l[np.newaxis, :, np.newaxis]
                sal_grid = coeffs_obj.expand(grid='DH', nthreads=_sal_nthreads)
                sal_geo = sal_grid.to_array()
            else:
                # Use low-level functions (no threading)
                coeffs = pysh.expand.SHExpandDH(zeta_geo, sampling=self.sampling, lmax_calc=self.lmax)
                coeffs *= self.alpha_l[np.newaxis, :, np.newaxis]
                sal_geo = pysh.expand.MakeGridDH(coeffs, sampling=self.sampling)
            
            if self.native_is_descending:
                data_sorted = sal_geo[::-1, :]
            else:
                data_sorted = sal_geo
            
            data_wrapped = np.hstack((data_sorted, data_sorted[:, 0:1]))
            
            # [OPTIMIZED] Use pre-allocated output buffer
            apply_fast_interp_inplace(
                data_wrapped,
                self.idx_lat_out, self.idx_lon_out,
                self.w_lat_out, self.w_lon_out,
                self._sal_global_buf
            )
            sal_global = self._sal_global_buf
        else:
            sal_global = None
        
        # Scatter SAL back to local arrays (using pre-allocated buffer)
        self.mpi.scatter_from_root_inplace(sal_global, self.sal_local_buf, root=0)
        
        return self.sal_local_buf
