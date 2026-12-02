# grid_mpi.py
"""
MPI-Parallel Grid Manager for Global Tide Model
Handles domain decomposition, local grid allocation, and metric terms
"""
import hashlib
import xarray as xr
import numpy as np
from config_mpi import Config
import os
import sys


def _cache_path_for(nc_file, prefix, ny, nx):
    """Generate cache path tied to source file identity.
    
    Encodes basename + mtime + size into a short hash so that
    any change to the source file automatically invalidates the cache.
    Checks TIDE_LOCAL_CACHE (/dev/shm) first for staged copies.
    """
    stat = os.stat(nc_file)
    identity = f"{os.path.basename(nc_file)}_{stat.st_mtime_ns}_{stat.st_size}"
    tag = hashlib.md5(identity.encode()).hexdigest()[:8]
    filename = f"{prefix}_{ny}x{nx}_{tag}.npz"
    
    local_dir = os.environ.get('TIDE_LOCAL_CACHE')
    if local_dir:
        local_path = os.path.join(local_dir, filename)
        if os.path.exists(local_path):
            return local_path
    
    return os.path.join(os.path.dirname(nc_file), filename)


class RotatedGridMPI:
    """
    MPI-parallel grid class with domain decomposition.
    """
    
    def __init__(self, mpi_manager):
        self.mpi = mpi_manager
        self.rank = mpi_manager.rank
        self.size = mpi_manager.size
        
        if self.rank == 0:
            print(">>> [Grid] Initializing Parallel Grid System...")
            sys.stdout.flush()
        
        self._check_files()
        self._load_grid_params_parallel()
        self._load_bathymetry_parallel()
        self._load_drag_coefficients_parallel()
        self._compute_coriolis()
        
        self.global_ny = mpi_manager.global_ny
        self.global_nx = mpi_manager.global_nx
        
        if self.rank == 0:
            print(">>> [Grid] Parallel Grid Initialization Complete.")
            sys.stdout.flush()
    
    def _check_files(self):
        files = [Config.GRID_FILE, Config.BATHY_FILE]
        if Config.enable_wave_drag:
            files.append(Config.DRAG_FILE)
        
        if self.rank == 0:
            for f in files:
                if not os.path.exists(f):
                    print(f"ERROR: Input file not found: {f}")
                    sys.exit(1)
        self.mpi.barrier()
    
    def _sanitize_periodic_metric(self, arr, name):
        """
        Sanitize periodic metrics (MPI-Aware).
        Uses MPI halo exchange inside the fix loop to ensure boundary consistency.
        Removed 'break' to avoid MPI deadlock.
        """
        arr_clean = arr.copy()
        
        valid_vals = arr_clean[(arr_clean > 1e-5) & (~np.isnan(arr_clean))]
        if len(valid_vals) == 0:
            if self.rank == 0:
                print(f"    [Error] {name} contains no valid data!")
            return arr_clean
            
        median_val = np.median(valid_vals)
        threshold_high = 10.0 * median_val
        threshold_low = 1e-2 
        
        max_iter = 5
        
        # Helper to get views without negative indexing risk on Rank 0
        j_start = self.mpi.j_offset
        j_end = self.mpi.j_offset + self.mpi.local_ny
        
        # Safer slicing logic
        interior_view = arr_clean[j_start:j_end, :]
        
        for k in range(max_iter):
            # Exchange halos BEFORE checking neighbors.
            self.mpi.halo_exchange(arr_clean)
            
            mask_high = arr_clean > threshold_high
            mask_low = (arr_clean < threshold_low) | np.isnan(arr_clean)
            bad_mask = mask_high | mask_low
            
            # Use West neighbor (periodic in X - fully local)
            neighbor_W = np.roll(arr_clean, 1, axis=1)
            neighbor_W_is_good = (neighbor_W >= threshold_low) & \
                                 (neighbor_W <= threshold_high) & \
                                 (~np.isnan(neighbor_W))
            
            can_fix_W = bad_mask & neighbor_W_is_good
            arr_clean[can_fix_W] = neighbor_W[can_fix_W]
            
            # Recalculate bad mask
            bad_mask = (arr_clean < threshold_low) | (arr_clean > threshold_high) | np.isnan(arr_clean)
            
            # Use East neighbor
            neighbor_E = np.roll(arr_clean, -1, axis=1)
            neighbor_E_is_good = (neighbor_E >= threshold_low) & \
                                 (neighbor_E <= threshold_high) & \
                                 (~np.isnan(neighbor_E))
            
            can_fix_E = bad_mask & neighbor_E_is_good
            arr_clean[can_fix_E] = neighbor_E[can_fix_E]
            
            # Use South neighbor (via Halo)
            if self.mpi.has_south_neighbor:
                # South halo is at indices [0 : j_start]
                south_view = arr_clean[j_start-1 : j_end-1, :]
                
                bad_mask_int = bad_mask[j_start:j_end, :]
                neighbor_S_is_good = (south_view >= threshold_low) & \
                                     (south_view <= threshold_high) & \
                                     (~np.isnan(south_view))
                
                can_fix_S = bad_mask_int & neighbor_S_is_good
                interior_view[can_fix_S] = south_view[can_fix_S]
            
            # Use North neighbor (via Halo)
            if self.mpi.has_north_neighbor:
                north_view = arr_clean[j_start+1 : j_end+1, :]
                
                bad_mask_int = bad_mask[j_start:j_end, :]
                neighbor_N_is_good = (north_view >= threshold_low) & \
                                     (north_view <= threshold_high) & \
                                     (~np.isnan(north_view))
                
                can_fix_N = bad_mask_int & neighbor_N_is_good
                interior_view[can_fix_N] = north_view[can_fix_N]

        final_bad = (arr_clean < threshold_low) | (arr_clean > threshold_high) | np.isnan(arr_clean)
        if np.any(final_bad):
            arr_clean[final_bad] = median_val
            
        return arr_clean
    
    def _load_grid_params_parallel(self):
        """
        Load grid metrics in parallel.
        Reads strictly local slice + available halo from file.
        """
        if self.rank == 0:
            print(f"    Loading grid metrics from {Config.GRID_FILE}")
            sys.stdout.flush()
        
        # 1. Rank 0 loads grid data (from numpy cache or NetCDF)
        if self.rank == 0:
            ny, nx = self.mpi.global_ny, self.mpi.global_nx
            cache_file = _cache_path_for(Config.GRID_FILE, "grid_metric_cache", ny, nx)
            if os.path.exists(cache_file):
                print(f"    Loading from cache: {os.path.basename(cache_file)}")
                sys.stdout.flush()
                cached = np.load(cache_file)
                lon_g = cached['lon_eta'].astype(np.float64)
                lat_g = cached['lat_eta'].astype(np.float64)
                lat_rot_g = cached['lat_rot'].astype(np.float64)
                area_g = cached['area_eta'].astype(np.float64)
                dx_u_g = cached['dx_u'].astype(np.float64)
                dy_u_g = cached['dy_u'].astype(np.float64)
                dx_v_g = cached['dx_v'].astype(np.float64)
                dy_v_g = cached['dy_v'].astype(np.float64)
            else:
                print(f"    Reading from NetCDF (first run, will be cached)...")
                sys.stdout.flush()
                with xr.open_dataset(Config.GRID_FILE) as ds:
                    gnx = ds.sizes['i_eta']
                    lon_g = ds['lon_eta'].values.astype(np.float64)
                    lat_g = ds['lat_eta'].values.astype(np.float64)
                    if 'lat_rot' in ds:
                        lat_rot_g = ds['lat_rot'].values.astype(np.float64)
                    else:
                        print("!!! [WARNING] 'lat_rot' not found. Using True Latitude.")
                        lat_rot_g = lat_g.copy()
                    area_g = ds['area_eta'].values.astype(np.float64)
                    dx_u_g = ds['dx_u'][:, :gnx].values.astype(np.float64)
                    dy_u_g = ds['dy_u'][:, :gnx].values.astype(np.float64)
                    dx_v_g = ds['dx_v'][:, :gnx].values.astype(np.float64)
                    dy_v_g = ds['dy_v'][:, :gnx].values.astype(np.float64)
                tmp_cache = cache_file.replace('.npz', '_tmp.npz')
                np.savez_compressed(tmp_cache,
                         lon_eta=lon_g.astype(np.float32),
                         lat_eta=lat_g.astype(np.float32),
                         lat_rot=lat_rot_g.astype(np.float32),
                         area_eta=area_g.astype(np.float32),
                         dx_u=dx_u_g.astype(np.float32),
                         dy_u=dy_u_g.astype(np.float32),
                         dx_v=dx_v_g.astype(np.float32),
                         dy_v=dy_v_g.astype(np.float32))
                os.rename(tmp_cache, cache_file)
                print(f"    Cached to {os.path.basename(cache_file)} ({os.path.getsize(cache_file)/1e9:.1f} GB)")
            
            self.global_lon_true = lon_g
            self.global_lat_true = lat_g
        else:
            lon_g = lat_g = lat_rot_g = None
            area_g = dx_u_g = dy_u_g = dx_v_g = dy_v_g = None
            self.global_lon_true = None
            self.global_lat_true = None
        
        # 2. Allocate local arrays
        self.lon_true = self.mpi.allocate_local_array()
        self.lat_true = self.mpi.allocate_local_array()
        self.lat_rot = self.mpi.allocate_local_array()
        self.area = self.mpi.allocate_local_array()
        self.dx_u = self.mpi.allocate_local_array()
        self.dy_u = self.mpi.allocate_local_array()
        self.dx_v = self.mpi.allocate_local_array()
        self.dy_v = self.mpi.allocate_local_array()
        
        # 3. Scatter via MPI (InfiniBand, ~0.2s per variable vs minutes on Lustre)
        for g_arr, l_arr in [
            (lon_g, self.lon_true), (lat_g, self.lat_true),
            (lat_rot_g, self.lat_rot), (area_g, self.area),
            (dx_u_g, self.dx_u), (dy_u_g, self.dy_u),
            (dx_v_g, self.dx_v), (dy_v_g, self.dy_v),
        ]:
            self.mpi.scatter_from_root_inplace(g_arr, l_arr)
        
        # 4. Sanitize Metrics (on Interior + Halo via method)
        if self.rank == 0:
            print("    Sanitizing Metric Terms...")
            sys.stdout.flush()
        
        self.dx_u = self._sanitize_periodic_metric(self.dx_u, "dx_u")
        self.dy_u = self._sanitize_periodic_metric(self.dy_u, "dy_u")
        self.dx_v = self._sanitize_periodic_metric(self.dx_v, "dx_v")
        self.dy_v = self._sanitize_periodic_metric(self.dy_v, "dy_v")
        self.area = self._sanitize_periodic_metric(self.area, "area")
        
        self.mpi.halo_exchange_multiple([
            self.dx_u, self.dy_u, self.dx_v, self.dy_v, self.area
        ])
        
        # 5. Compute Centered Metrics
        self.dx_c = 0.5 * (self.dx_u + np.roll(self.dx_u, 1, axis=1))
        self.mpi.halo_exchange(self.dx_c)
        
        # dy_c needs Shift-Y (dy_v(j) + dy_v(j-1))
        dy_v_shifted = np.zeros_like(self.dy_v)
        
        j_start = self.mpi.j_offset
        j_end = self.mpi.j_offset + self.mpi.local_ny
        
        if self.mpi.has_south_neighbor:
            dy_v_shifted[j_start:j_end, :] = self.dy_v[j_start-1:j_end-1, :]
        else:
            dy_v_shifted[j_start, :] = self.dy_v[j_start, :]
            if self.mpi.local_ny > 1:
                dy_v_shifted[j_start+1:j_end, :] = self.dy_v[j_start:j_end-1, :]
        
        self.dy_c = 0.5 * (self.dy_v + dy_v_shifted)
        self.mpi.halo_exchange(self.dy_c)

        # global_lon_true / global_lat_true already set during initial file read
            
    def _load_bathymetry_parallel(self):
        if self.rank == 0:
            print(f"    Loading bathymetry from {Config.BATHY_FILE}")
            sys.stdout.flush()
            ny, nx = self.mpi.global_ny, self.mpi.global_nx
            cache_file = _cache_path_for(Config.BATHY_FILE, "bathy_cache", ny, nx)
            if os.path.exists(cache_file):
                print(f"    Loading from cache: {os.path.basename(cache_file)}")
                raw_h_g = np.load(cache_file)['h_b'].astype(np.float64)
            else:
                with xr.open_dataset(Config.BATHY_FILE) as ds:
                    gnx = ds.sizes['i_eta'] if 'i_eta' in ds.sizes else ds['h_b'].shape[1]
                    raw_h_g = ds['h_b'][:, :gnx].values.astype(np.float64)
                tmp_cache = cache_file.replace('.npz', '_tmp.npz')
                np.savez_compressed(tmp_cache, h_b=raw_h_g.astype(np.float32))
                os.rename(tmp_cache, cache_file)
                print(f"    Cached to {os.path.basename(cache_file)}")
        else:
            raw_h_g = None
        
        self.H = self.mpi.allocate_local_array()
        self.mask = self.mpi.allocate_local_array()
        
        self.mpi.scatter_from_root_inplace(raw_h_g, self.H)
        
        j_start_idx = self.mpi.j_offset
        j_end_idx = self.mpi.j_offset + self.mpi.local_ny
        interior = self.H[j_start_idx:j_end_idx, :]
        is_water = interior > 0.0
        interior[is_water & (interior < Config.min_depth)] = Config.min_depth
        interior[~is_water] = 0.0
        self.mpi.halo_exchange(self.H)
        
        self.mask[:] = np.where(self.H > 0.0, 1.0, 0.0)
        
        # Sync before Despeckling
        self.mpi.barrier()

        if self.rank == 0:
            print("    Running Grid Despeckling...")
            sys.stdout.flush()
        
        removed_total = 0
        
        # Vectorized Despeckling
        for pass_num in range(3):
            self.mpi.halo_exchange(self.mask)
            
            mask_view = self.mask[j_start_idx:j_end_idx, :]
            
            n_neighbors = np.zeros_like(mask_view, dtype=np.int32)
            
            # [FIX] Safe check for South neighbor (Rank 0 has no south neighbor)
            if self.mpi.has_south_neighbor:
                n_neighbors += (self.mask[j_start_idx-1:j_end_idx-1, :] > 0.5).astype(np.int32)
            
            # [FIX] Safe check for North neighbor (Last Rank has no north neighbor)
            if self.mpi.has_north_neighbor:
                n_neighbors += (self.mask[j_start_idx+1:j_end_idx+1, :] > 0.5).astype(np.int32)
                
            n_neighbors += (np.roll(mask_view, 1, axis=1) > 0.5).astype(np.int32)
            n_neighbors += (np.roll(mask_view, -1, axis=1) > 0.5).astype(np.int32)
            
            to_remove = (mask_view > 0.5) & (n_neighbors < 2)
            
            local_removed_count = np.sum(to_remove)
            
            if local_removed_count > 0:
                mask_view[to_remove] = 0.0
                self.H[j_start_idx:j_end_idx, :][to_remove] = 0.0
                removed_total += local_removed_count

        total_removed = self.mpi.global_sum(removed_total)
        self.mpi.halo_exchange_multiple([self.H, self.mask])
        
        if self.rank == 0:
            print(f"    -> Removed {int(total_removed)} isolated points.")
            sys.stdout.flush()
            
    def _load_drag_coefficients_parallel(self):
        if Config.enable_wave_drag:
            if self.rank == 0:
                print(f"    Loading Wave Drag Tensor from {Config.DRAG_FILE}")
                sys.stdout.flush()
                ny, nx = self.mpi.global_ny, self.mpi.global_nx
                cache_file = _cache_path_for(Config.DRAG_FILE, "drag_cache", ny, nx)
                if os.path.exists(cache_file):
                    print(f"    Loading from cache: {os.path.basename(cache_file)}")
                    cached = np.load(cache_file)
                    C_xx_g = cached['C_xx'].astype(np.float64)
                    C_yy_g = cached['C_yy'].astype(np.float64)
                    C_xy_g = cached['C_xy'].astype(np.float64)
                else:
                    with xr.open_dataset(Config.DRAG_FILE) as ds:
                        C_xx_g = ds['C_xx'].values.astype(np.float64)
                        C_yy_g = ds['C_yy'].values.astype(np.float64)
                        C_xy_g = ds['C_xy'].values.astype(np.float64)
                    tmp_cache = cache_file.replace('.npz', '_tmp.npz')
                    np.savez_compressed(tmp_cache,
                                        C_xx=C_xx_g.astype(np.float32),
                                        C_yy=C_yy_g.astype(np.float32),
                                        C_xy=C_xy_g.astype(np.float32))
                    os.rename(tmp_cache, cache_file)
                    print(f"    Cached to {os.path.basename(cache_file)}")
            else:
                C_xx_g = C_yy_g = C_xy_g = None
            
            self.C_xx = self.mpi.allocate_local_array()
            self.C_yy = self.mpi.allocate_local_array()
            self.C_xy = self.mpi.allocate_local_array()
            
            self.mpi.scatter_from_root_inplace(C_xx_g, self.C_xx)
            self.mpi.scatter_from_root_inplace(C_yy_g, self.C_yy)
            self.mpi.scatter_from_root_inplace(C_xy_g, self.C_xy)
            
            if Config.wave_drag_min_depth > 0:
                shallow_mask = (self.H < Config.wave_drag_min_depth)
                self.C_xx[shallow_mask] = 0.0
                self.C_yy[shallow_mask] = 0.0
                self.C_xy[shallow_mask] = 0.0
                if self.rank == 0:
                    print(f"    [Wave Drag] Applied shallow water limit: H < {Config.wave_drag_min_depth}m -> C=0")
                    sys.stdout.flush()
            
            self.C_xx *= self.mask
            self.C_yy *= self.mask
            self.C_xy *= self.mask
            
            self.mpi.halo_exchange_multiple([self.C_xx, self.C_yy, self.C_xy])
        else:
            self.C_xx = self.mpi.allocate_local_array()
            self.C_yy = self.mpi.allocate_local_array()
            self.C_xy = self.mpi.allocate_local_array()

    def _compute_coriolis(self):
        lat_rad = np.deg2rad(self.lat_true)
        self.f = 2 * Config.omega * np.sin(lat_rad)
        
    def get_local_interior_slice(self):
        return self.mpi.get_interior_slice()
    
    def get_local_interior_view(self, arr):
        return self.mpi.get_interior_view(arr)

def load_global_grid_dimensions(grid_file):
    with xr.open_dataset(grid_file) as ds:
        global_nx = ds.sizes['i_eta']
        global_ny = ds.sizes['j_eta']
    return global_ny, global_nx
