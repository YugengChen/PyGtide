# physics_kernels_mpi.py
"""
MPI-Parallel Physics Kernels for Global Tide Model
Optimized for High-Resolution Rotated Grid (1/16 - 1/20 deg)
Includes Energy Conserving Vector Invariant Advection with Free-Slip Boundaries
"""
import numpy as np
from numba import jit, prange

# [KEEP] apply_fast_interp
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def apply_fast_interp(src_data, idx_lat, idx_lon, w_lat, w_lon, ny_out, nx_out):
    n_pts = idx_lat.shape[0]
    out_flat = np.zeros(n_pts, dtype=np.float64)
    ny_src, nx_src = src_data.shape
    for k in prange(n_pts):
        j0 = idx_lat[k]; i0 = idx_lon[k]
        j1 = j0 + 1; i1 = i0 + 1
        # Clamp indices to be safe
        if j1 >= ny_src: j1 = ny_src - 1
        
        v00 = src_data[j0, i0]; v01 = src_data[j0, i1]
        v10 = src_data[j1, i0]; v11 = src_data[j1, i1]
        
        val_j0 = v00 * (1 - w_lon[k]) + v01 * w_lon[k]
        val_j1 = v10 * (1 - w_lon[k]) + v11 * w_lon[k]
        out_flat[k] = val_j0 * (1 - w_lat[k]) + val_j1 * w_lat[k]
    return out_flat.reshape(ny_out, nx_out)

# [NEW] In-place version to avoid allocation
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def apply_fast_interp_inplace(src_data, idx_lat, idx_lon, w_lat, w_lon, out_2d):
    """
    [OPTIMIZED] In-place bilinear interpolation - avoids memory allocation.
    """
    ny_out, nx_out = out_2d.shape
    ny_src, nx_src = src_data.shape
    n_pts = idx_lat.shape[0]
    
    for k in prange(n_pts):
        j0 = idx_lat[k]; i0 = idx_lon[k]
        j1 = j0 + 1; i1 = i0 + 1
        # Clamp indices to be safe
        if j1 >= ny_src: j1 = ny_src - 1
        
        v00 = src_data[j0, i0]; v01 = src_data[j0, i1]
        v10 = src_data[j1, i0]; v11 = src_data[j1, i1]
        
        val_j0 = v00 * (1 - w_lon[k]) + v01 * w_lon[k]
        val_j1 = v10 * (1 - w_lon[k]) + v11 * w_lon[k]
        
        # Convert flat index to 2D index
        j_out = k // nx_out
        i_out = k % nx_out
        out_2d[j_out, i_out] = val_j0 * (1 - w_lat[k]) + val_j1 * w_lat[k]

# [KEEP] compute_smagorinsky_coeff
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def compute_smagorinsky_coeff(u, v, mask, dx_c, dy_c, dx_u, dy_u, dx_v, dy_v, C_s, A_h_min, out_Ah, j_start, j_end):
    ny, nx = u.shape
    for j in prange(j_start, j_end):
        for i in range(nx):
            if mask[j, i] < 0.5:
                out_Ah[j, i] = A_h_min
                continue
            inv_dx_c = 1.0 / dx_c[j, i]
            inv_dy_c = 1.0 / dy_c[j, i]
            delta_sq = (C_s * np.sqrt(dx_c[j, i] * dy_c[j, i]))**2
            i_west = (i - 1 + nx) % nx
            du_dx = (u[j, i] - u[j, i_west]) * inv_dx_c
            j_south = j - 1 if j > 0 else j
            dv_dy = (v[j, i] - v[j_south, i]) * inv_dy_c
            tension = du_dx - dv_dy
            u_north = u[j+1, i] if j+1 < ny else u[j, i]
            u_south = u[j-1, i] if j-1 >= 0 else u[j, i]
            du_dy = (u_north - u_south) / (2.0 * dy_u[j, i] + 1e-12)
            v_east = v[j, (i+1) % nx]
            v_west = v[j, (i-1+nx) % nx]
            dv_dx = (v_east - v_west) / (2.0 * dx_v[j, i] + 1e-12)
            shear = du_dy + dv_dx
            val = delta_sq * np.sqrt(tension**2 + shear**2)
            if val < A_h_min: val = A_h_min
            out_Ah[j, i] = val

# [KEEP] compute_viscosity_only
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def compute_viscosity_only(u, v, mask, dx_c, dy_c, dx_u, dy_u, dx_v, dy_v, Ah_map, out_visc_u, out_visc_v, j_start, j_end):
    ny, nx = u.shape
    for j in prange(j_start, j_end):
        for i in range(nx):
            i_east = (i + 1) % nx
            if mask[j, i] > 0.5 and mask[j, i_east] > 0.5:
                Ah_local = 0.5 * (Ah_map[j, i] + Ah_map[j, i_east])
                i_west = (i - 1 + nx) % nx
                u_C = u[j, i]; u_E = u[j, i_east]; u_W = u[j, i_west] if mask[j, i_west] > 0.5 else u_C
                term_x = (u_E - 2*u_C + u_W) / (dx_u[j, i]**2)
                u_N = u[j+1, i] if (j + 1 < ny and mask[j+1, i] > 0.5 and mask[j+1, i_east] > 0.5) else u_C
                u_S = u[j-1, i] if (j - 1 >= 0 and mask[j-1, i] > 0.5 and mask[j-1, i_east] > 0.5) else u_C
                term_y = (u_N - 2*u_C + u_S) / (dy_c[j, i]**2)
                out_visc_u[j, i] = Ah_local * (term_x + term_y)
            else:
                out_visc_u[j, i] = 0.0

    for j in prange(j_start, j_end):
        for i in range(nx):
            j_north = j + 1
            if j_north < ny and mask[j, i] > 0.5 and mask[j_north, i] > 0.5:
                Ah_local = 0.5 * (Ah_map[j, i] + Ah_map[j_north, i])
                i_east = (i + 1) % nx
                i_west = (i - 1 + nx) % nx
                v_C = v[j, i]
                mask_NE = (mask[j, i_east] > 0.5 and mask[j_north, i_east] > 0.5)
                mask_NW = (mask[j, i_west] > 0.5 and mask[j_north, i_west] > 0.5)
                v_E = v[j, i_east] if mask_NE else v_C
                v_W = v[j, i_west] if mask_NW else v_C
                term_x = (v_E - 2*v_C + v_W) / (dx_c[j, i]**2)
                v_N = v[j+1, i] if (j+1 < ny and mask[j+1, i] > 0.5) else v_C
                v_S = v[j-1, i] if (j-1 >= 0 and mask[j-1, i] > 0.5) else v_C
                term_y = (v_N - 2*v_C + v_S) / (dy_v[j, i]**2)
                out_visc_v[j, i] = Ah_local * (term_x + term_y)
            else:
                out_visc_v[j, i] = 0.0

# [KEEP] compute_pressure_gradient
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def compute_pressure_gradient(zeta, mask, dx_u, dy_v, g, out_grad_u, out_grad_v, j_start, j_end):
    ny, nx = zeta.shape
    for j in prange(j_start, j_end):
        for i in range(nx):
            i_east = (i + 1) % nx
            if mask[j, i] > 0.5 and mask[j, i_east] > 0.5:
                out_grad_u[j, i] = -g * ((zeta[j, i_east] - zeta[j, i]) / dx_u[j, i])
            else:
                out_grad_u[j, i] = 0.0
    for j in prange(j_start, j_end):
        for i in range(nx):
            j_north = j + 1
            if j_north < ny and mask[j, i] > 0.5 and mask[j_north, i] > 0.5:
                out_grad_v[j, i] = -g * ((zeta[j_north, i] - zeta[j, i]) / dy_v[j, i])
            else:
                out_grad_v[j, i] = 0.0


# [NEW] Fused predictor kernel - combines pressure gradient + explicit terms
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def compute_predictor_fused(u, v, zeta_eff, mask, dx_u, dy_v, g, dt,
                            visc_u_eff, visc_v_eff, adv_u_eff, adv_v_eff,
                            out_u_pred, out_v_pred, j_start, j_end):
    """
    [OPTIMIZED] Fused kernel: computes pressure gradient and predictor in one pass.
    Reduces memory bandwidth by avoiding intermediate arrays.
    """
    ny, nx = u.shape
    
    # U-component predictor
    for j in prange(j_start, j_end):
        for i in range(nx):
            i_east = (i + 1) % nx
            if mask[j, i] > 0.5 and mask[j, i_east] > 0.5:
                # Inline pressure gradient
                grad_u = -g * ((zeta_eff[j, i_east] - zeta_eff[j, i]) / dx_u[j, i])
                # Predictor: u + dt*(visc + grad - adv)
                out_u_pred[j, i] = u[j, i] + dt * (visc_u_eff[j, i] + grad_u - adv_u_eff[j, i])
            else:
                out_u_pred[j, i] = 0.0
    
    # V-component predictor
    for j in prange(j_start, j_end):
        for i in range(nx):
            j_north = j + 1
            if j_north < ny and mask[j, i] > 0.5 and mask[j_north, i] > 0.5:
                # Inline pressure gradient
                grad_v = -g * ((zeta_eff[j_north, i] - zeta_eff[j, i]) / dy_v[j, i])
                # Predictor: v + dt*(visc + grad - adv)
                out_v_pred[j, i] = v[j, i] + dt * (visc_v_eff[j, i] + grad_v - adv_v_eff[j, i])
            else:
                out_v_pred[j, i] = 0.0

# Optional power cap on the wave drag (enable_cap, cap_val in W/m^2): where the
# local wave-drag power rho_w*H*|u*a_wave| on a velocity face exceeds cap_val,
# both wave-drag components (diagonal and cross term) are scaled by cap_val/power.
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def apply_implicit_coriolis_friction(u_pred, v_pred, H, mask, C_xx, C_yy, C_xy, f, dt, r_fric, manning_n, use_manning, rho_w, enable_cap, cap_val, wave_drag_scale, out_u, out_v, j_start, j_end):
    ny, nx = u_pred.shape
    g = 9.81
    for j in prange(j_start, j_end):
        for i in range(nx):
            if mask[j, i] > 0.5: 
                i_east = (i + 1) % nx; j_south = j - 1 if j > 0 else 0
                v_at_u = 0.25 * (v_pred[j, i] + v_pred[j, i_east] + v_pred[j_south, i] + v_pred[j_south, i_east])
                f_at_u = 0.5 * (f[j, i] + f[j, i_east])
                h_at_u = 0.5 * (H[j, i] + H[j, i_east])
                if h_at_u < 1.0: h_at_u = 1.0
                speed_u = np.sqrt(u_pred[j, i]**2 + v_at_u**2)
                if use_manning: r_bot = (g * manning_n**2 * speed_u) / (h_at_u**1.3333333)
                else: r_bot = (r_fric * speed_u) / h_at_u
                
                # Wave drag terms
                Cxx_u = 0.5 * (C_xx[j, i] + C_xx[j, i_east])
                Cxy_u = 0.5 * (C_xy[j, i] + C_xy[j, i_east])
                
                # Total wave drag acceleration (before scaling)
                drag_acc_diag_u = -(Cxx_u * u_pred[j, i]) / h_at_u * wave_drag_scale
                drag_acc_cross_u = -(Cxy_u * v_at_u) / h_at_u * wave_drag_scale
                
                # Power-based cap (cap_val in W/m^2)
                if enable_cap:
                    power_u = rho_w * h_at_u * np.abs(u_pred[j, i] * (drag_acc_diag_u + drag_acc_cross_u))
                    if power_u > cap_val and power_u > 1e-12:
                        scale_factor = cap_val / power_u
                        drag_acc_diag_u *= scale_factor
                        drag_acc_cross_u *= scale_factor
                
                # Convert diagonal acceleration back to damping rate for implicit scheme
                # a_diag = -r_wave * u  =>  r_wave = -a_diag / u
                r_wave_diag = np.abs(drag_acc_diag_u) / (np.abs(u_pred[j, i]) + 1e-12)
                drag_force_cross_u = drag_acc_cross_u
                
                r_total = r_bot + r_wave_diag
                lam = 1.0 + r_total * dt; alpha = f_at_u * dt; det_inv = 1.0 / (lam**2 + alpha**2)
                u_rhs = u_pred[j, i] + dt * drag_force_cross_u
                out_u[j, i] = (lam * u_rhs + alpha * v_at_u) * det_inv
            else: out_u[j, i] = 0.0

            j_north = j + 1
            if j_north < ny and mask[j, i] > 0.5:
                i_west = (i - 1 + nx) % nx; i_east = (i + 1) % nx
                u_at_v = 0.25 * (u_pred[j, i] + u_pred[j_north, i] + u_pred[j, i_west] + u_pred[j_north, i_west])
                f_at_v = 0.5 * (f[j, i] + f[j_north, i])
                h_at_v = 0.5 * (H[j, i] + H[j_north, i])
                if h_at_v < 1.0: h_at_v = 1.0
                speed_v = np.sqrt(u_at_v**2 + v_pred[j, i]**2)
                if use_manning: r_bot = (g * manning_n**2 * speed_v) / (h_at_v**1.3333333)
                else: r_bot = (r_fric * speed_v) / h_at_v
                
                # Wave drag terms
                Cyy_v = 0.5 * (C_yy[j, i] + C_yy[j_north, i])
                Cxy_v = 0.5 * (C_xy[j, i] + C_xy[j_north, i])
                
                # Total wave drag acceleration (before scaling)
                drag_acc_diag_v = -(Cyy_v * v_pred[j, i]) / h_at_v * wave_drag_scale
                drag_acc_cross_v = -(Cxy_v * u_at_v) / h_at_v * wave_drag_scale
                
                # Power-based cap (cap_val in W/m^2)
                if enable_cap:
                    power_v = rho_w * h_at_v * np.abs(v_pred[j, i] * (drag_acc_diag_v + drag_acc_cross_v))
                    if power_v > cap_val and power_v > 1e-12:
                        scale_factor = cap_val / power_v
                        drag_acc_diag_v *= scale_factor
                        drag_acc_cross_v *= scale_factor
                
                # Convert back to damping rate
                r_wave_diag = np.abs(drag_acc_diag_v) / (np.abs(v_pred[j, i]) + 1e-12)
                drag_force_cross_v = drag_acc_cross_v
                
                r_total = r_bot + r_wave_diag
                lam = 1.0 + r_total * dt; alpha = f_at_v * dt; det_inv = 1.0 / (lam**2 + alpha**2)
                v_rhs = v_pred[j, i] + dt * drag_force_cross_v
                out_v[j, i] = (lam * v_rhs - alpha * u_at_v) * det_inv
            else: out_v[j, i] = 0.0

# [KEEP] calculate_div_Hu
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def calculate_div_Hu(u, v, H, mask, area, dy_u, dx_v, j_start, j_end):
    ny, nx = u.shape
    div = np.zeros((ny, nx))
    for j in prange(j_start, j_end):
        for i in range(nx):
            if mask[j, i] < 0.5: continue
            i_east = i; i_west = (i - 1 + nx) % nx
            flux_e = u[j, i_east] * 0.5*(H[j,i]+H[j,(i+1)%nx]) * dy_u[j,i] if mask[j, (i+1)%nx] > 0.5 else 0.0
            flux_w = u[j, i_west] * 0.5*(H[j,i]+H[j,(i-1+nx)%nx]) * dy_u[j,i_west] if mask[j, (i-1+nx)%nx] > 0.5 else 0.0
            flux_n = v[j, i] * 0.5*(H[j,i]+H[j+1,i]) * dx_v[j,i] if (j+1 < ny) and (mask[j+1,i] > 0.5) else 0.0
            flux_s = v[j-1, i] * 0.5*(H[j,i]+H[j-1,i]) * dx_v[j-1,i] if (j-1 >= 0) and (mask[j-1,i] > 0.5) else 0.0
            div[j, i] = (flux_e - flux_w + flux_n - flux_s) / area[j, i]
    return div

# [KEEP] update_velocity_correction
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def update_velocity_correction(u_star, v_star, d_zeta, mask, u_new, v_new, g, dt, theta, dx_u, dy_v, j_start, j_end):
    ny, nx = u_star.shape
    coeff = theta * g * dt
    for j in prange(j_start, j_end):
        for i in range(nx):
            if mask[j, i] > 0.5 and mask[j, (i+1) % nx] > 0.5:
                grad_x = (d_zeta[j, (i+1) % nx] - d_zeta[j, i]) / dx_u[j, i]
                u_new[j, i] = u_star[j, i] - coeff * grad_x
            else: u_new[j, i] = 0.0 
            if j+1 < ny and mask[j, i] > 0.5 and mask[j+1, i] > 0.5:
                grad_y = (d_zeta[j+1, i] - d_zeta[j, i]) / dy_v[j, i]
                v_new[j, i] = v_star[j, i] - coeff * grad_y
            else: v_new[j, i] = 0.0

@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def compute_dissipation_diagnostics(u, v, H, mask, C_xx, C_yy, C_xy, visc_u_input, visc_v_input, r_fric, rho_w, enable_cap, cap_val, wave_drag_scale, use_manning, manning_n, j_start, j_end):
    ny, nx = u.shape
    d_bot_u = np.zeros((ny, nx)); d_wave_u = np.zeros((ny, nx)); d_visc_u = np.zeros((ny, nx))
    d_bot_v = np.zeros((ny, nx)); d_wave_v = np.zeros((ny, nx)); d_visc_v = np.zeros((ny, nx))
    g = 9.81
    for j in prange(j_start, j_end):
        for i in range(nx):
            i_east = (i + 1) % nx
            if mask[j, i] > 0.5 and mask[j, i_east] > 0.5:
                j_south = j - 1 if j > 0 else 0
                v_avg = 0.25 * (v[j, i] + v[j, i_east] + v[j_south, i] + v[j_south, i_east])
                h_u = 0.5 * (H[j, i] + H[j, i_east])
                if h_u < 1.0: h_u = 1.0
                speed_u = np.sqrt(u[j, i]**2 + v_avg**2)
                if use_manning: stress = rho_w * g * manning_n**2 * speed_u * u[j, i] / (h_u**0.3333333)
                else: stress = rho_w * r_fric * speed_u * u[j, i]
                d_bot_u[j, i] = np.abs(stress * u[j, i])
                Cxx_u = 0.5 * (C_xx[j, i] + C_xx[j, i_east]); Cxy_u = 0.5 * (C_xy[j, i] + C_xy[j, i_east])
                drag_x_acc = (Cxx_u * u[j, i] + Cxy_u * v_avg) / h_u * wave_drag_scale
                raw_power = np.abs(rho_w * h_u * u[j, i] * drag_x_acc)
                d_wave_u[j, i] = cap_val if (enable_cap and raw_power > cap_val) else raw_power
                d_visc_u[j, i] = np.abs(rho_w * h_u * visc_u_input[j, i] * u[j, i])
    for j in prange(j_start, j_end):
        for i in range(nx):
            j_north = j + 1
            if j_north < ny and mask[j, i] > 0.5 and mask[j_north, i] > 0.5:
                i_west = (i - 1 + nx) % nx; i_east = (i + 1) % nx
                u_avg = 0.25 * (u[j, i] + u[j_north, i] + u[j, i_west] + u[j_north, i_west])
                h_v = 0.5 * (H[j, i] + H[j_north, i])
                if h_v < 1.0: h_v = 1.0
                speed_v = np.sqrt(u_avg**2 + v[j, i]**2)
                if use_manning: stress = rho_w * g * manning_n**2 * speed_v * v[j, i] / (h_v**0.3333333)
                else: stress = rho_w * r_fric * speed_v * v[j, i]
                d_bot_v[j, i] = np.abs(stress * v[j, i])
                Cyy_v = 0.5 * (C_yy[j, i] + C_yy[j_north, i]); Cxy_v = 0.5 * (C_xy[j, i] + C_xy[j_north, i])
                drag_y_acc = (Cxy_v * u_avg + Cyy_v * v[j, i]) / h_v * wave_drag_scale
                raw_power = np.abs(rho_w * h_v * v[j, i] * drag_y_acc)
                d_wave_v[j, i] = cap_val if (enable_cap and raw_power > cap_val) else raw_power
                d_visc_v[j, i] = np.abs(rho_w * h_v * visc_v_input[j, i] * v[j, i])
    D_bot = np.zeros((ny, nx)); D_wave = np.zeros((ny, nx)); D_visc = np.zeros((ny, nx))
    for j in prange(j_start, j_end):
        for i in range(nx):
            if mask[j, i] > 0.5:
                i_west = (i - 1 + nx) % nx
                bot_u_term = 0.5 * (d_bot_u[j, i_west] + d_bot_u[j, i])
                wave_u_term = 0.5 * (d_wave_u[j, i_west] + d_wave_u[j, i])
                visc_u_term = 0.5 * (d_visc_u[j, i_west] + d_visc_u[j, i])
                j_south = j - 1
                if j_south >= 0:
                    bot_v_term = 0.5 * (d_bot_v[j_south, i] + d_bot_v[j, i])
                    wave_v_term = 0.5 * (d_wave_v[j_south, i] + d_wave_v[j, i])
                    visc_v_term = 0.5 * (d_visc_v[j_south, i] + d_visc_v[j, i])
                else:
                    bot_v_term = 0.5 * d_bot_v[j, i]
                    wave_v_term = 0.5 * d_wave_v[j, i]
                    visc_v_term = 0.5 * d_visc_v[j, i]
                D_bot[j, i] = bot_u_term + bot_v_term
                D_wave[j, i] = wave_u_term + wave_v_term
                D_visc[j, i] = visc_u_term + visc_v_term
    return D_bot, D_wave, D_visc

# [KEEP] apply_shapiro_filter_zeta
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def apply_shapiro_filter_zeta(zeta, mask, eps, j_start, j_end):
    ny, nx = zeta.shape
    zeta_new = np.zeros_like(zeta)
    for j in prange(j_start, j_end):
        for i in range(nx):
            if mask[j, i] < 0.5:
                zeta_new[j, i] = 0.0
                continue
            val_c = zeta[j, i]
            i_E = (i + 1) % nx; i_W = (i - 1 + nx) % nx
            val_E = zeta[j, i_E] if mask[j, i_E] > 0.5 else val_c
            val_W = zeta[j, i_W] if mask[j, i_W] > 0.5 else val_c
            val_N = zeta[j+1, i] if (j + 1 < ny and mask[j+1, i] > 0.5) else val_c
            val_S = zeta[j-1, i] if (j - 1 >= 0 and mask[j-1, i] > 0.5) else val_c
            zeta_new[j, i] = val_c + eps * (val_E + val_W + val_N + val_S - 4.0 * val_c)
    return zeta_new

# [KEEP] apply_shapiro_filter_u
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def apply_shapiro_filter_u(u, mask, eps, j_start, j_end):
    ny, nx = u.shape
    u_new = np.zeros_like(u)
    for j in prange(j_start, j_end):
        for i in range(nx):
            i_next = (i + 1) % nx
            if not (mask[j, i] > 0.5 and mask[j, i_next] > 0.5):
                u_new[j, i] = 0.0
                continue
            val_c = u[j, i]
            i_E = (i + 1) % nx
            val_E = u[j, i_E] if (mask[j, i_E] > 0.5 and mask[j, (i+2)%nx] > 0.5) else val_c
            i_W = (i - 1 + nx) % nx
            val_W = u[j, i_W] if (mask[j, i_W] > 0.5 and mask[j, i] > 0.5) else val_c
            val_N = u[j+1, i] if (j+1 < ny and mask[j+1, i] > 0.5 and mask[j+1, i_next] > 0.5) else val_c
            val_S = u[j-1, i] if (j-1 >= 0 and mask[j-1, i] > 0.5 and mask[j-1, i_next] > 0.5) else val_c
            u_new[j, i] = val_c + eps * (val_E + val_W + val_N + val_S - 4.0 * val_c)
    return u_new

# [KEEP] apply_shapiro_filter_v
@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def apply_shapiro_filter_v(v, mask, eps, j_start, j_end):
    ny, nx = v.shape
    v_new = np.zeros_like(v)
    for j in prange(j_start, j_end):
        for i in range(nx):
            j_north = j + 1
            if j_north >= ny: continue
            if not (mask[j, i] > 0.5 and mask[j_north, i] > 0.5):
                v_new[j, i] = 0.0
                continue
            val_c = v[j, i]
            i_E = (i + 1) % nx
            val_E = v[j, i_E] if (mask[j, i_E] > 0.5 and mask[j_north, i_E] > 0.5) else val_c
            i_W = (i - 1 + nx) % nx
            val_W = v[j, i_W] if (mask[j, i_W] > 0.5 and mask[j_north, i_W] > 0.5) else val_c
            val_N = v[j+1, i] if (j_north+1 < ny and mask[j_north, i] > 0.5 and mask[j_north+1, i] > 0.5) else val_c
            val_S = v[j-1, i] if (j-1 >= 0 and mask[j-1, i] > 0.5 and mask[j, i] > 0.5) else val_c
            v_new[j, i] = val_c + eps * (val_E + val_W + val_N + val_S - 4.0 * val_c)
    return v_new

# ==============================================================================
#  [OPTIMIZED] Vector Invariant Advection Scheme (Split Kernels)
#  1. Compute Kinetic Energy (Center) - [UPDATED: Energy Conserving Form]
#  2. Compute Relative Vorticity (Corner)
#  3. Compute Fluxes (Adv_u, Adv_v)
# ==============================================================================

@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def compute_kinetic_energy(u, v, mask, out_KE, j_start, j_end):
    """
    Compute Kinetic Energy per unit mass at scalar points (Cell Centers).
    [UPDATED] Uses 'Average of Squares' method (simpler Energy Conserving form).
    K = 0.5 * ( avg(u^2) + avg(v^2) )
    This is more stable than (avg(u))^2 on C-grids with high-freq waves.
    """
    ny, nx = u.shape
    for j in prange(j_start, j_end):
        for i in range(nx):
            if mask[j, i] < 0.5:
                out_KE[j, i] = 0.0
                continue
            
            i_west = (i - 1 + nx) % nx
            # MPI Boundary Check
            j_south = j - 1
            
            # --- U Component (Average of Squares) ---
            # u[j, i] is East face, u[j, i_west] is West face.
            u_sq_east = u[j, i]**2
            u_sq_west = u[j, i_west]**2
            
            # --- V Component (Average of Squares) ---
            # v[j, i] is North face, v[j_south, i] is South face.
            v_sq_north = v[j, i]**2
            if j_south < 0:
                v_sq_south = 0.0
            else:
                v_sq_south = v[j_south, i]**2
                
            # KE = 0.5 * ( (u^2)_bar + (v^2)_bar )
            # u_sq_avg = 0.5 * (uE^2 + uW^2)
            out_KE[j, i] = 0.25 * (u_sq_east + u_sq_west + v_sq_north + v_sq_south)

@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def compute_relative_vorticity(u, v, mask, dx_u, dy_v, area_c, out_zeta, j_start, j_end):
    """
    Compute Relative Vorticity at Corners (q-points).
    Zeta(j, i) is at the North-East corner of cell (j, i).
    
    Robustness for Rotated Grid:
    - Uses circulation definition: Gamma / Area_corner.
    """
    ny, nx = u.shape
    for j in prange(j_start, j_end):
        for i in range(nx):
            j_north = j + 1
            # Boundary safety (North Halo check)
            if j_north >= ny:
                out_zeta[j, i] = 0.0
                continue
            
            i_east = (i + 1) % nx
            
            # [ROBUSTNESS] Free-Slip Boundary: requires 4 surrounding wet cells
            if (mask[j, i] < 0.5 or mask[j, i_east] < 0.5 or 
                mask[j_north, i] < 0.5 or mask[j_north, i_east] < 0.5):
                out_zeta[j, i] = 0.0
                continue
            
            # Corner Area approximation: Average of 4 surrounding center areas
            A_corner = 0.25 * (area_c[j, i] + area_c[j, i_east] + 
                               area_c[j_north, i] + area_c[j_north, i_east])
            
            if A_corner < 1e-6:
                out_zeta[j, i] = 0.0
                continue
            
            # Circulation: Line Integral counter-clockwise
            # Top Edge (North): u[j+1, i] * dx_u[j+1, i]
            term_u_N = u[j_north, i] * dx_u[j_north, i]
            # Bottom Edge (South): u[j, i] * dx_u[j, i]
            term_u_S = u[j, i] * dx_u[j, i]
            # Right Edge (East): v[j, i+1] * dy_v[j, i+1]
            term_v_E = v[j, i_east] * dy_v[j, i_east]
            # Left Edge (West): v[j, i] * dy_v[j, i]
            term_v_W = v[j, i] * dy_v[j, i]
            
            gamma = (term_v_E - term_v_W) - (term_u_N - term_u_S)
            out_zeta[j, i] = gamma / A_corner

@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def compute_advection_fluxes(u, v, mask, dx_c, dy_c, KE, Zeta, out_adv_u, out_adv_v, j_start, j_end):
    """
    Compute Advection Terms (Adv_u, Adv_v) using Vector Invariant Form.
    
    [CRITICAL CHANGE for Rotated Grid]:
    - The gradient of KE (Scalar at center) must use the distance between centers.
    - Previous version used dx_u/dy_v (interface lengths), which is geometrically
      incorrect for gradients on distorted/rotated grids.
    - New args: dx_c, dy_c (Centered Metrics).
    
    Adv_u = dK/dx - (Zeta_avg * v_avg)
    Adv_v = dK/dy + (Zeta_avg * u_avg)
    """
    ny, nx = u.shape
    
    for j in prange(j_start, j_end):
        for i in range(nx):
            # --- Adv_u (at u-point j, i) ---
            i_east = (i + 1) % nx
            
            if (mask[j, i] > 0.5 and mask[j, i_east] > 0.5):
                # 1. dK/dx
                # KE is at centers. u[j,i] is between center[j,i] and center[j, i+1].
                # The distance between these centers is dx_c[j, i] (approximately).
                dK_dx = (KE[j, i_east] - KE[j, i]) / dx_c[j, i]
                
                # 2. Rotational term: Zeta * V
                # Need Zeta at NE corner (j,i) and SE corner (j-1, i)
                zeta_N = Zeta[j, i]
                j_south = j - 1
                
                # MPI Halo Safety
                if j_south < 0:
                    zeta_S = 0.0
                    v_s = 0.0
                    v_s_e = 0.0
                else:
                    zeta_S = Zeta[j_south, i]
                    v_s = v[j_south, i]
                    v_s_e = v[j_south, i_east]
                
                zeta_avg = 0.5 * (zeta_N + zeta_S)
                
                # V interpolated to U-point (Average of 4 surrounding V points)
                v_avg_at_u = 0.25 * (v[j, i] + v[j, i_east] + v_s + v_s_e)
                
                out_adv_u[j, i] = dK_dx - zeta_avg * v_avg_at_u
            else:
                out_adv_u[j, i] = 0.0
            
            # --- Adv_v (at v-point j, i) ---
            j_north = j + 1
            if j_north < ny and (mask[j, i] > 0.5 and mask[j_north, i] > 0.5):
                # 1. dK/dy
                # dy_c[j, i] is distance between center[j, i] and center[j+1, i]
                dK_dy = (KE[j_north, i] - KE[j, i]) / dy_c[j, i]
                
                # 2. Rotational term: Zeta * U
                # Need Zeta at NE corner (j,i) and NW corner (j, i-1)
                i_west = (i - 1 + nx) % nx
                zeta_E = Zeta[j, i]
                zeta_W = Zeta[j, i_west]
                
                zeta_avg = 0.5 * (zeta_E + zeta_W)
                
                # U interpolated to V-point
                u_avg_at_v = 0.25 * (u[j, i] + u[j, i_west] + u[j_north, i] + u[j_north, i_west])
                
                out_adv_v[j, i] = dK_dy + zeta_avg * u_avg_at_v
            else:
                out_adv_v[j, i] = 0.0
