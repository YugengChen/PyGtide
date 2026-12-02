# solver_mpi.py
"""
MPI-Parallel Implicit Solver for Global Tide Model
Uses Preconditioned Conjugate Gradient (PCG) method for parallel scalability.
Optimized for high-resolution vectorization (branchless kernels).
"""
import numpy as np
from numba import jit, prange
from mpi4py import MPI
from config_mpi import Config


class ImplicitSolverMPI:
    """
    MPI-parallel implicit solver using Preconditioned Conjugate Gradient.
    """
    
    def __init__(self, grid, mpi_manager, dt):
        """
        Initialize parallel solver.
        """
        self.grid = grid
        self.mpi = mpi_manager
        self.dt = dt
        self.theta = Config.theta
        self.g = Config.g
        
        # Solver parameters
        self.max_iter = Config.solver_max_iter
        self.tolerance = Config.solver_tolerance
        self.precond_type = Config.solver_precond
        
        if self.mpi.rank == 0:
            print(">>> [Solver] Initializing Parallel PCG Solver...")
            print(f"    Max iterations: {self.max_iter}")
            print(f"    Tolerance: {self.tolerance}")
            print(f"    Preconditioner: {self.precond_type}")
        
        # Pre-compute coefficients for matrix-free operator
        self._precompute_coefficients()
        
        # Pre-allocate work arrays
        self._allocate_work_arrays()
        
        if self.mpi.rank == 0:
            print(">>> [Solver] Parallel Solver Ready.")
    
    def _precompute_coefficients(self):
        """
        Pre-compute the matrix coefficients for the implicit operator.
        """
        ny_h = self.mpi.local_ny_with_halo
        nx = self.mpi.local_nx
        
        # Allocate coefficient arrays (local with halo)
        self.coeff_C = np.zeros((ny_h, nx), dtype=np.float64)  # Center
        self.coeff_E = np.zeros((ny_h, nx), dtype=np.float64)  # East
        self.coeff_W = np.zeros((ny_h, nx), dtype=np.float64)  # West
        self.coeff_N = np.zeros((ny_h, nx), dtype=np.float64)  # North
        self.coeff_S = np.zeros((ny_h, nx), dtype=np.float64)  # South
        
        alpha_base = self.theta * self.g * (self.dt ** 2)
        
        H = self.grid.H
        mask = self.grid.mask
        area = self.grid.area
        dx_u = self.grid.dx_u
        dy_v = self.grid.dy_v
        dy_u = self.grid.dy_u
        dx_v = self.grid.dx_v
        
        j_start = self.mpi.j_offset
        j_end = self.mpi.j_offset + self.mpi.local_ny
        
        # Compute coefficients for interior region
        _compute_matrix_coeffs(
            H, mask, area, dx_u, dy_v, dy_u, dx_v,
            alpha_base, nx, ny_h,
            j_start, j_end,
            self.coeff_C, self.coeff_E, self.coeff_W, 
            self.coeff_N, self.coeff_S
        )
        
        # Compute Jacobi preconditioner (inverse of diagonal)
        self.precond_diag = np.zeros((ny_h, nx), dtype=np.float64)
        mask_nz = self.coeff_C > 1e-12
        self.precond_diag[mask_nz] = 1.0 / self.coeff_C[mask_nz]
        self.precond_diag[~mask_nz] = 1.0 # Avoid div by zero
    
    def _allocate_work_arrays(self):
        """Pre-allocate work arrays for PCG iteration."""
        ny_h = self.mpi.local_ny_with_halo
        nx = self.mpi.local_nx
        
        self.r = np.zeros((ny_h, nx), dtype=np.float64)   # Residual
        self.z = np.zeros((ny_h, nx), dtype=np.float64)   # Preconditioned residual
        self.p = np.zeros((ny_h, nx), dtype=np.float64)   # Search direction
        self.Ap = np.zeros((ny_h, nx), dtype=np.float64)  # Matrix-vector product
        self.x = np.zeros((ny_h, nx), dtype=np.float64)   # Solution
        
        # [OPTIMIZATION] Cache previous solution for warm start
        self.x_prev = np.zeros((ny_h, nx), dtype=np.float64)
        self.use_warm_start = True  # Enable warm start by default
    
    def _apply_operator(self, x, out):
        """
        Apply the implicit operator A * x.
        This is the matrix-free matvec operation.
        Requires halo exchange of x before calling.
        """
        j_start = self.mpi.j_offset
        j_end = self.mpi.j_offset + self.mpi.local_ny
        
        # High-performance branchless kernel
        _apply_operator_kernel(
            x, self.grid.mask,
            self.coeff_C, self.coeff_E, self.coeff_W,
            self.coeff_N, self.coeff_S,
            out, j_start, j_end, self.mpi.local_nx
        )
    
    def _apply_precond(self, r, z):
        """Apply Jacobi preconditioner: z = M^{-1} * r."""
        j_start = self.mpi.j_offset
        j_end = self.mpi.j_offset + self.mpi.local_ny
        
        if self.precond_type == 'jacobi':
            _apply_jacobi_precond(r, self.precond_diag, z, 
                                  j_start, j_end, self.mpi.local_nx)
        else:
            # No preconditioning
            z[j_start:j_end, :] = r[j_start:j_end, :]
    
    def _dot_product(self, a, b):
        """
        Compute global dot product of two arrays (interior only).
        Optimized to use a kernel to avoid creating temporary (a*b*mask) array.
        """
        j_start = self.mpi.j_offset
        j_end = self.mpi.j_offset + self.mpi.local_ny
        
        # [OPTIMIZATION] Use JIT kernel to reduce memory bandwidth
        local_dot = _compute_dot_kernel(a, b, self.grid.mask, j_start, j_end, self.mpi.local_nx)
        
        return self.mpi.global_sum(local_dot)
    
    def _batch_dot_products(self, pairs):
        """
        [OPTIMIZATION] Compute multiple dot products with a single Allreduce.
        pairs: list of (a, b) tuples
        Returns: list of global dot product results
        """
        j_start = self.mpi.j_offset
        j_end = self.mpi.j_offset + self.mpi.local_ny
        nx = self.mpi.local_nx
        mask = self.grid.mask
        
        # Compute all local dot products
        local_dots = np.array([
            _compute_dot_kernel(a, b, mask, j_start, j_end, nx) 
            for a, b in pairs
        ], dtype=np.float64)
        
        # Single Allreduce for all dot products
        global_dots = np.empty_like(local_dots)
        self.mpi.comm.Allreduce(local_dots, global_dots, op=MPI.SUM)
        
        return global_dots
    
    def solve(self, rhs_zeta):
        """
        Solve A * x = rhs using Preconditioned Conjugate Gradient.
        [OPTIMIZED V2] 
        1. Uses warm start from previous solution
        2. Batched Allreduce to reduce communication overhead
        3. Delayed convergence check (every 5 iterations)
        """
        j_start = self.mpi.j_offset
        j_end = self.mpi.j_offset + self.mpi.local_ny
        mask = self.grid.mask
        
        # Apply mask to RHS
        rhs = rhs_zeta * mask
        
        # [OPTIMIZATION] Warm start: use previous solution as initial guess
        if self.use_warm_start:
            self.x[:] = self.x_prev[:]
            # Need halo exchange for initial guess
            self.mpi.halo_exchange(self.x)
            # Compute initial residual: r = rhs - A*x
            self._apply_operator(self.x, self.Ap)
            self.r[j_start:j_end, :] = rhs[j_start:j_end, :] - self.Ap[j_start:j_end, :]
        else:
            # Cold start: x = 0
            self.x[:] = 0.0
            # Initial residual: r = rhs - A*x = rhs (since x=0)
            self.r[j_start:j_end, :] = rhs[j_start:j_end, :]
        
        # Apply preconditioner: z = M^{-1} * r
        self._apply_precond(self.r, self.z)
        
        # Initial search direction: p = z
        self.p[j_start:j_end, :] = self.z[j_start:j_end, :]
        
        # [OPTIMIZED] Batch initial dot products: rz and rr
        init_dots = self._batch_dot_products([(self.r, self.z), (self.r, self.r)])
        rz_old = init_dots[0]
        r_norm_init = np.sqrt(init_dots[1])
        
        if r_norm_init < 1e-20:
            # Already converged or zero RHS
            if self.mpi.rank == 0:
                print(f"    [PCG] RHS is zero/tiny (r_norm_init={r_norm_init:.2e}), skipping solve.")
            return self.x.copy()
        
        # [FIX] Use relative breakdown threshold based on initial residual
        # This prevents false breakdown when RHS is very small (e.g., small dt)
        breakdown_threshold = max(1e-30, 1e-20 * r_norm_init * r_norm_init)
        
        converged = False
        check_interval = 5  # [OPTIMIZED] Check convergence every 5 iterations
        
        for k in range(self.max_iter):
            # Halo exchange for p (needed for operator application)
            self.mpi.halo_exchange(self.p)
            
            # Ap = A * p
            self._apply_operator(self.p, self.Ap)
            
            # [OPTIMIZED] Batch pAp with rz_new computation
            # First get pAp
            pAp = self._dot_product(self.p, self.Ap)
            
            # [FIX] Check for true breakdown vs. already converged
            if abs(pAp) < breakdown_threshold:
                # Check if we've actually converged (residual is small)
                r_norm_check = np.sqrt(self._dot_product(self.r, self.r))
                if r_norm_check / r_norm_init < self.tolerance:
                    converged = True  # Not breakdown, just converged
                    break
                elif r_norm_check < 1e-14:
                    converged = True  # Absolute convergence
                    break
                else:
                    if self.mpi.rank == 0:
                        print(f"    [PCG] Breakdown at iteration {k}, pAp={pAp:.2e}, r_norm={r_norm_check:.2e}")
                    break  # True breakdown - exit loop
            
            alpha = rz_old / pAp
            
            # x = x + alpha * p
            self.x[j_start:j_end, :] += alpha * self.p[j_start:j_end, :]
            
            # r = r - alpha * Ap
            self.r[j_start:j_end, :] -= alpha * self.Ap[j_start:j_end, :]
            
            # Apply preconditioner: z = M^{-1} * r
            self._apply_precond(self.r, self.z)
            
            # [OPTIMIZED] Check convergence only every check_interval iterations
            if (k + 1) % check_interval == 0:
                # Batch rz_new and rr computation
                batch_dots = self._batch_dot_products([(self.r, self.z), (self.r, self.r)])
                rz_new = batch_dots[0]
                r_norm = np.sqrt(batch_dots[1])
                
                if r_norm / r_norm_init < self.tolerance:
                    converged = True
                    break
            else:
                # Just compute rz_new (single Allreduce)
                rz_new = self._dot_product(self.r, self.z)
            
            # beta = rz_new / rz_old
            beta = rz_new / rz_old
            
            # p = z + beta * p
            self.p[j_start:j_end, :] = (self.z[j_start:j_end, :] + 
                                        beta * self.p[j_start:j_end, :])
            
            rz_old = rz_new
        
        if not converged and self.mpi.rank == 0:
            r_norm = np.sqrt(self._dot_product(self.r, self.r))
            print(f"    [PCG] WARNING: Did not converge in {self.max_iter} iterations!")
            print(f"    [PCG] Final residual: {r_norm:.2e}, relative: {r_norm/r_norm_init:.2e}")
        
        # Apply mask to solution
        self.x *= mask
        
        # Halo exchange for solution
        self.mpi.halo_exchange(self.x)
        
        # [OPTIMIZATION] Cache solution for warm start in next time step
        if self.use_warm_start:
            self.x_prev[:] = self.x[:]
        
        return self.x.copy()


@jit(nopython=True, cache=True, parallel=True)
def _compute_matrix_coeffs(H, mask, area, dx_u, dy_v, dy_u, dx_v,
                           alpha_base, nx, ny_h,
                           j_start, j_end,
                           coeff_C, coeff_E, coeff_W, coeff_N, coeff_S):
    """
    Compute matrix coefficients for the implicit operator.
    Coefficients are explicitly set to 0.0 where connections are invalid (land/boundary).
    """
    for j in prange(j_start, j_end):
        for i in range(nx):
            if mask[j, i] < 0.5:
                coeff_C[j, i] = 1.0  # Diagonal = 1 for masked points
                # All other coeffs remain 0.0 from initialization
                continue
            
            # Get neighbor indices
            i_east = (i + 1) % nx
            i_west = (i - 1 + nx) % nx
            # Safe boundary check logic for computing coefficients
            j_north = j + 1
            j_south = j - 1
            
            a = area[j, i]
            if a < 1e-10:
                coeff_C[j, i] = 1.0
                continue
            
            trans_sum = 0.0
            
            # East neighbor
            if mask[j, i_east] > 0.5:
                h_e = 0.5 * (H[j, i] + H[j, i_east])
                len_e = dy_u[j, i]
                dist_e = dx_u[j, i]
                if dist_e > 1e-6:
                    t_e = alpha_base * h_e * len_e / (dist_e * a)
                    coeff_E[j, i] = t_e
                    trans_sum += t_e
            
            # West neighbor
            if mask[j, i_west] > 0.5:
                h_w = 0.5 * (H[j, i] + H[j, i_west])
                len_w = dy_u[j, i_west]
                dist_w = dx_u[j, i_west]
                if dist_w > 1e-6:
                    t_w = alpha_base * h_w * len_w / (dist_w * a)
                    coeff_W[j, i] = t_w
                    trans_sum += t_w
            
            # North neighbor (Check physical boundary)
            if j_north < ny_h and mask[j_north, i] > 0.5:
                h_n = 0.5 * (H[j, i] + H[j_north, i])
                len_n = dx_v[j, i]
                dist_n = dy_v[j, i]
                if dist_n > 1e-6:
                    t_n = alpha_base * h_n * len_n / (dist_n * a)
                    coeff_N[j, i] = t_n
                    trans_sum += t_n
            
            # South neighbor
            if j_south >= 0 and mask[j_south, i] > 0.5:
                h_s = 0.5 * (H[j, i] + H[j_south, i])
                len_s = dx_v[j_south, i]
                dist_s = dy_v[j_south, i]
                if dist_s > 1e-6:
                    t_s = alpha_base * h_s * len_s / (dist_s * a)
                    coeff_S[j, i] = t_s
                    trans_sum += t_s
            
            # Diagonal coefficient: 1 + sum of off-diagonal
            coeff_C[j, i] = 1.0 + trans_sum


@jit(nopython=True, cache=True, parallel=True)
def _apply_operator_kernel(x, mask, coeff_C, coeff_E, coeff_W, coeff_N, coeff_S,
                           out, j_start, j_end, nx):
    """
    Apply the implicit operator: out = A * x
    Optimized for vectorization: No IF statements inside the inner loop.
    Assumes halos in 'x' are valid (exchanged) and coeffs are 0.0 for invalid links.
    """
    for j in prange(j_start, j_end):
        for i in range(nx):
            # Standard stencil with halos
            i_east = (i + 1) % nx
            i_west = (i - 1 + nx) % nx
            j_north = j + 1
            j_south = j - 1
            
            val = coeff_C[j, i] * x[j, i]
            val -= coeff_E[j, i] * x[j, i_east]
            val -= coeff_W[j, i] * x[j, i_west]
            val -= coeff_N[j, i] * x[j_north, i]
            val -= coeff_S[j, i] * x[j_south, i]
            
            out[j, i] = val


@jit(nopython=True, cache=True, parallel=True)
def _apply_jacobi_precond(r, precond_diag, z, j_start, j_end, nx):
    """
    Apply Jacobi preconditioner: z = D^{-1} * r
    """
    for j in prange(j_start, j_end):
        for i in range(nx):
            z[j, i] = precond_diag[j, i] * r[j, i]

@jit(nopython=True, cache=True, fastmath=True, parallel=True)
def _compute_dot_kernel(a, b, mask, j_start, j_end, nx):
    """
    [OPTIMIZED] Compute local dot product using thread-local reduction.
    Uses explicit loop for better vectorization and parallel reduction.
    """
    # Thread-local partial sums (numba handles reduction automatically with prange)
    total = 0.0
    for j in prange(j_start, j_end):
        row_sum = 0.0
        for i in range(nx):
            # Branchless: multiply by mask to avoid conditional
            row_sum += a[j, i] * b[j, i] * mask[j, i]
        total += row_sum
    return total
