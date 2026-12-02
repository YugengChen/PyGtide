# mpi_comm.py
"""
MPI Communication Manager for Domain Decomposition
Handles halo exchange, global reductions, and parallel I/O coordination.
Optimized to use MPI primitives (Isend/Irecv) to avoid deadlocks.
"""
import numpy as np
from mpi4py import MPI
import sys
import time
import os

class MPIManager:
    """
    Manages MPI communication for 1D domain decomposition (latitude direction).
    """
    
    def __init__(self, global_ny, global_nx, halo_width=1):
        """
        Initialize MPI manager with domain decomposition parameters.
        """
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()
        
        self.global_ny = global_ny
        self.global_nx = global_nx
        self.halo_width = halo_width
        
        if self.size > self.global_ny:
            if self.rank == 0:
                print(f"ERROR: Too many MPI tasks ({self.size}) for grid NY ({self.global_ny}).")
            sys.exit(1)
        
        # Compute domain decomposition
        self._compute_decomposition()
        
        # Pre-compute Gatherv/Scatterv counts and displacements
        self._compute_counts_displs()
        self._check_mpi_safety()
        
        # Setup neighbor ranks for halo exchange
        self._setup_neighbors()
        
        # Pre-allocate communication buffers
        self._allocate_buffers()
        
        # Limit outstanding point-to-point requests to reduce request-list overhead
        # and root-rank memory pressure on very large task counts.
        try:
            self.p2p_window = max(1, int(os.environ.get("TIDE_P2P_WINDOW", "256")))
        except Exception:
            self.p2p_window = 256
        
        if self.rank == 0:
            print(f">>> [MPI] Initialized with {self.size} processes")
            print(f">>> [MPI] Global grid: {global_ny} x {global_nx}")
            print(f">>> [MPI] Halo width: {halo_width}")
            print(f">>> [MPI] Communication mode: Non-blocking (Isend/Irecv)")
    
    def _compute_decomposition(self):
        """
        Compute 1D domain decomposition along latitude (y) direction.
        """
        base_rows = self.global_ny // self.size
        remainder = self.global_ny % self.size
        
        self.local_ny_list = []
        self.j_start_list = []
        
        j_current = 0
        for r in range(self.size):
            local_ny = base_rows + (1 if r < remainder else 0)
            self.local_ny_list.append(local_ny)
            self.j_start_list.append(j_current)
            j_current += local_ny
        
        # Local dimensions for this rank
        self.local_ny = self.local_ny_list[self.rank]
        self.local_nx = self.global_nx
        
        # Global indices
        self.j_start = self.j_start_list[self.rank]
        self.j_end = self.j_start + self.local_ny
        
        # Halo settings
        self.has_south_neighbor = (self.rank > 0)
        self.has_north_neighbor = (self.rank < self.size - 1)
        
        self.south_halo = self.halo_width if self.has_south_neighbor else 0
        self.north_halo = self.halo_width if self.has_north_neighbor else 0
        
        self.local_ny_with_halo = self.local_ny + self.south_halo + self.north_halo
        self.j_offset = self.south_halo
        
    def _compute_counts_displs(self):
        """
        Compute sendcounts and displacements for Gatherv/Scatterv operations.
        Ensures types are compatible with MPI C-API (int32).
        """
        # sendcounts and displs for Gatherv must be integers (elements, not bytes)
        self.sendcounts = np.array([ny * self.global_nx for ny in self.local_ny_list], dtype=np.int64)
        self.displs = np.array([j0 * self.global_nx for j0 in self.j_start_list], dtype=np.int64)
        
        self.local_count = self.local_ny * self.local_nx
        
    def _check_mpi_safety(self):
        """Check for potential integer overflows in MPI communications."""
        total_elements = self.global_ny * self.global_nx
        limit_32bit = 2147483647 # 2^31 - 1
        
        # Standard MPI Gatherv uses 32-bit ints for counts.
        # If total_elements exceeds this, Gatherv will fail or corrupt memory.
        if total_elements > limit_32bit:
            if self.rank == 0:
                print(f"!!! [MPI CRITICAL] Total grid size ({total_elements}) exceeds 32-bit integer limit.")
                print("    Standard MPI_Gatherv (used for 'gather_to_root') DOES NOT support >2B elements.")
                print("    SOLUTION: You MUST use 'use_parallel_io = True' in config.")
                print("    Gather/Scatter functionality will likely crash.")
            
            # Warning only, as Parallel I/O might be enabled which bypasses Gatherv
            sys.stdout.flush()

    def _setup_neighbors(self):
        self.south_rank = self.rank - 1 if self.has_south_neighbor else MPI.PROC_NULL
        self.north_rank = self.rank + 1 if self.has_north_neighbor else MPI.PROC_NULL
    
    def _allocate_buffers(self):
        hw = self.halo_width
        nx = self.local_nx
        # Use contiguous arrays for reliable MPI transfer
        self.send_south_buf = np.zeros((hw, nx), dtype=np.float64)
        self.send_north_buf = np.zeros((hw, nx), dtype=np.float64)
        self.recv_south_buf = np.zeros((hw, nx), dtype=np.float64)
        self.recv_north_buf = np.zeros((hw, nx), dtype=np.float64)
        
        # [OPTIMIZATION] Persistent buffer for Gather/Scatter operations
        # Must be contiguous for reliable underlying C access
        self.gather_send_buf = np.zeros((self.local_ny, self.local_nx), dtype=np.float64)
    
    def get_interior_slice(self):
        j_start = self.j_offset
        j_end = self.j_offset + self.local_ny
        return (slice(j_start, j_end), slice(None))
    
    def get_interior_view(self, arr):
        j_start = self.j_offset
        j_end = self.j_offset + self.local_ny
        return arr[j_start:j_end, :]
    
    def halo_exchange(self, arr):
        """
        Perform halo exchange for a 2D array using Non-Blocking Communication.
        Optimized order: Irecv -> Isend -> Waitall.
        """
        hw = self.halo_width
        j_int_start = self.j_offset
        j_int_end = self.j_offset + self.local_ny
        
        # 0. Request handles list
        reqs = []
        
        # 1. Post Non-Blocking Receives FIRST
        if self.has_south_neighbor:
            reqs.append(self.comm.Irecv(self.recv_south_buf, source=self.south_rank, tag=102))
        if self.has_north_neighbor:
            reqs.append(self.comm.Irecv(self.recv_north_buf, source=self.north_rank, tag=101))
            
        # 2. Pack Buffers & Post Non-Blocking Sends
        if self.has_south_neighbor:
            self.send_south_buf[:] = arr[j_int_start:j_int_start+hw, :]
            reqs.append(self.comm.Isend(self.send_south_buf, dest=self.south_rank, tag=101))
            
        if self.has_north_neighbor:
            self.send_north_buf[:] = arr[j_int_end-hw:j_int_end, :]
            reqs.append(self.comm.Isend(self.send_north_buf, dest=self.north_rank, tag=102))
        
        # 3. Wait for all
        if reqs:
            MPI.Request.Waitall(reqs)
        
        # 4. Unpack Buffers into Halo regions
        if self.has_south_neighbor:
            arr[:hw, :] = self.recv_south_buf
        if self.has_north_neighbor:
            arr[j_int_end:j_int_end+hw, :] = self.recv_north_buf
    
    def halo_exchange_multiple(self, arrays):
        """
        [OPTIMIZED V2] Batch halo exchange for multiple arrays.
        Uses separate non-blocking operations per array but posts all receives first.
        This is safer than packing into a single buffer.
        """
        n_arr = len(arrays)
        if n_arr == 0:
            return
        
        # For single array, use simple exchange
        if n_arr == 1:
            self.halo_exchange(arrays[0])
            return
        
        hw = self.halo_width
        nx = self.local_nx
        j_int_start = self.j_offset
        j_int_end = self.j_offset + self.local_ny
        
        # Allocate per-array buffers (lazily cached)
        if not hasattr(self, '_multi_send_south') or len(self._multi_send_south) != n_arr:
            self._multi_send_south = [np.zeros((hw, nx), dtype=np.float64) for _ in range(n_arr)]
            self._multi_send_north = [np.zeros((hw, nx), dtype=np.float64) for _ in range(n_arr)]
            self._multi_recv_south = [np.zeros((hw, nx), dtype=np.float64) for _ in range(n_arr)]
            self._multi_recv_north = [np.zeros((hw, nx), dtype=np.float64) for _ in range(n_arr)]
        
        reqs = []
        
        # 1. Post ALL Non-Blocking Receives FIRST (critical for avoiding deadlock)
        for idx in range(n_arr):
            if self.has_south_neighbor:
                reqs.append(self.comm.Irecv(self._multi_recv_south[idx], source=self.south_rank, tag=200+idx*2))
            if self.has_north_neighbor:
                reqs.append(self.comm.Irecv(self._multi_recv_north[idx], source=self.north_rank, tag=201+idx*2))
        
        # 2. Pack data and Post ALL Non-Blocking Sends
        for idx, arr in enumerate(arrays):
            if self.has_south_neighbor:
                self._multi_send_south[idx][:] = arr[j_int_start:j_int_start+hw, :]
                reqs.append(self.comm.Isend(self._multi_send_south[idx], dest=self.south_rank, tag=201+idx*2))
            if self.has_north_neighbor:
                self._multi_send_north[idx][:] = arr[j_int_end-hw:j_int_end, :]
                reqs.append(self.comm.Isend(self._multi_send_north[idx], dest=self.north_rank, tag=200+idx*2))
        
        # 3. Wait for ALL communications to complete
        if reqs:
            MPI.Request.Waitall(reqs)
        
        # 4. Unpack buffers into halo regions
        for idx, arr in enumerate(arrays):
            if self.has_south_neighbor:
                arr[:hw, :] = self._multi_recv_south[idx]
            if self.has_north_neighbor:
                arr[j_int_end:j_int_end+hw, :] = self._multi_recv_north[idx]
    
    def global_sum(self, local_value):
        return self.comm.allreduce(local_value, op=MPI.SUM)
    
    def global_max(self, local_value):
        return self.comm.allreduce(local_value, op=MPI.MAX)
    
    def global_min(self, local_value):
        return self.comm.allreduce(local_value, op=MPI.MIN)
    
    def global_dot(self, local_arr1, local_arr2, mask=None):
        if mask is not None:
            local_dot = np.sum(local_arr1 * local_arr2 * mask)
        else:
            local_dot = np.sum(local_arr1 * local_arr2)
        return self.comm.allreduce(local_dot, op=MPI.SUM)
    
    def broadcast(self, data, root=0):
        if isinstance(data, np.ndarray):
            if self.rank == root:
                meta = (data.shape, data.dtype)
            else:
                meta = None
            shape, dtype = self.comm.bcast(meta, root=root)
            
            if self.rank != root:
                data = np.empty(shape, dtype=dtype)
            
            # Ensure contiguous for Bcast
            if self.rank == root:
                data = np.ascontiguousarray(data)
                
            self.comm.Bcast(data, root=root)
            return data
        else:
            return self.comm.bcast(data, root=root)
    
    def allocate_global_buffer(self, dtype=np.float64):
        """Allocate a global-sized buffer on Rank 0, None on others."""
        if self.rank == 0:
            return np.empty((self.global_ny, self.global_nx), dtype=dtype)
        return None
    
    def allocate_local_array(self, dtype=np.float64, fill_value=0.0):
        arr = np.full((self.local_ny_with_halo, self.local_nx), 
                      fill_value, dtype=dtype)
        return arr

    def _wait_requests_with_timeout(self, requests, timeout_sec=None, context="MPI wait"):
        """Wait for requests, optionally with timeout-based fast-fail."""
        if not requests:
            return

        if timeout_sec is None or timeout_sec <= 0:
            MPI.Request.Waitall(requests)
            return

        pending = list(requests)
        t0 = time.time()
        while pending:
            next_pending = []
            for req in pending:
                if not req.Test():
                    next_pending.append(req)
            pending = next_pending

            if not pending:
                break

            elapsed = time.time() - t0
            if elapsed > timeout_sec:
                if self.rank == 0:
                    print(
                        f">>> [MPI][Timeout] {context} exceeded "
                        f"{timeout_sec:.1f}s (elapsed={elapsed:.1f}s). Aborting."
                    )
                    sys.stdout.flush()
                self.comm.Abort(110)
            time.sleep(0.01)

    def gather_to_root_inplace(self, local_arr, global_out_buffer, root=0, timeout_sec=None, timeout_label=None):
        """
        Gather local arrays to a pre-allocated root buffer.
        
        [V3 FIX] Uses non-blocking point-to-point communication instead of Gatherv
        to avoid 32-bit integer overflow for large grids (>2B elements).
        """
        # Ensure data is from interior (skip halos)
        if local_arr.shape[0] == self.local_ny_with_halo:
            interior_view = self.get_interior_view(local_arr)
        else:
            interior_view = local_arr
        
        # Make contiguous copy
        send_data = np.ascontiguousarray(interior_view, dtype=np.float64)
        
        if self.rank == root:
            if global_out_buffer is None:
                raise ValueError("Rank 0 must provide global_out_buffer")
            
            # Copy local data directly
            j0 = self.j_start_list[root]
            j1 = j0 + self.local_ny_list[root]
            global_out_buffer[j0:j1, :] = send_data
            
            # Receive in batches to avoid creating very large request lists.
            other_ranks = [r for r in range(self.size) if r != root]
            win = self.p2p_window
            for k in range(0, len(other_ranks), win):
                batch = other_ranks[k:k + win]
                requests = []
                for src_rank in batch:
                    src_j0 = self.j_start_list[src_rank]
                    src_j1 = src_j0 + self.local_ny_list[src_rank]
                    recv_buf = global_out_buffer[src_j0:src_j1, :]
                    req = self.comm.Irecv(recv_buf, source=src_rank, tag=1000 + src_rank)
                    requests.append(req)
                if requests:
                    label = timeout_label or "gather_to_root_inplace(root_recv)"
                    self._wait_requests_with_timeout(
                        requests,
                        timeout_sec=timeout_sec,
                        context=f"{label} batch={k//win + 1}"
                    )
        else:
            # Use non-blocking send + timeout guard for fast-fail behavior.
            req = self.comm.Isend(send_data, dest=root, tag=1000 + self.rank)
            label = timeout_label or "gather_to_root_inplace(non_root_send)"
            self._wait_requests_with_timeout(
                [req],
                timeout_sec=timeout_sec,
                context=f"{label} rank={self.rank}"
            )

    def scatter_from_root_inplace(self, global_arr, local_arr_out, root=0):
        """
        Scatter global array to a pre-allocated local array (including Halo exchange).
        
        [V3 FIX] Uses non-blocking point-to-point communication instead of Scatterv
        to avoid 32-bit integer overflow for large grids.
        """
        if self.rank == root:
            if global_arr is None:
                raise ValueError("Root must provide global_arr")
            
            # Ensure contiguous
            if not global_arr.flags.c_contiguous:
                global_arr = np.ascontiguousarray(global_arr, dtype=np.float64)
            
            # Copy local data
            j0 = self.j_start_list[root]
            j1 = j0 + self.local_ny_list[root]
            recv_data = global_arr[j0:j1, :].copy()
            
            # Send in batches and avoid full-array copies per destination rank.
            # Row slices are already contiguous for C-order 2D arrays.
            other_ranks = [r for r in range(self.size) if r != root]
            win = self.p2p_window
            for k in range(0, len(other_ranks), win):
                batch = other_ranks[k:k + win]
                requests = []
                send_views = []  # Keep references alive until Waitall returns
                for dst_rank in batch:
                    dst_j0 = self.j_start_list[dst_rank]
                    dst_j1 = dst_j0 + self.local_ny_list[dst_rank]
                    send_view = global_arr[dst_j0:dst_j1, :]
                    if (not send_view.flags.c_contiguous) or (send_view.dtype != np.float64):
                        send_view = np.ascontiguousarray(send_view, dtype=np.float64)
                    send_views.append(send_view)
                    req = self.comm.Isend(send_view, dest=dst_rank, tag=2000 + dst_rank)
                    requests.append(req)
                if requests:
                    MPI.Request.Waitall(requests)
        else:
            # Receive from root
            recv_data = np.empty((self.local_ny, self.local_nx), dtype=np.float64)
            self.comm.Recv(recv_data, source=root, tag=2000 + self.rank)
        
        # Copy to local array interior
        j_start = self.j_offset
        j_end = self.j_offset + self.local_ny
        local_arr_out[j_start:j_end, :] = recv_data
        
        # Exchange halos
        self.halo_exchange(local_arr_out)

    def barrier(self):
        self.comm.Barrier()
    
    def start_async_gather(self, local_arr, global_out_buffer, root=0):
        """
        [OPTIMIZATION] Start non-blocking gather operation.
        Returns request handles that must be waited on before using the result.
        """
        # Get interior data
        if local_arr.shape[0] == self.local_ny_with_halo:
            interior_view = self.get_interior_view(local_arr)
        else:
            interior_view = local_arr
        
        send_data = np.ascontiguousarray(interior_view, dtype=np.float64)
        
        if self.rank == root:
            # Copy local data
            j0 = self.j_start_list[root]
            j1 = j0 + self.local_ny_list[root]
            global_out_buffer[j0:j1, :] = send_data
            
            # Post non-blocking receives
            requests = []
            for src_rank in range(self.size):
                if src_rank == root:
                    continue
                src_j0 = self.j_start_list[src_rank]
                src_j1 = src_j0 + self.local_ny_list[src_rank]
                recv_buf = global_out_buffer[src_j0:src_j1, :]
                req = self.comm.Irecv(recv_buf, source=src_rank, tag=3000 + src_rank)
                requests.append(req)
            
            return requests, send_data
        else:
            # Non-blocking send
            req = self.comm.Isend(send_data, dest=root, tag=3000 + self.rank)
            return [req], send_data
    
    def wait_async_gather(self, requests_and_buf):
        """Wait for async gather to complete."""
        requests, _ = requests_and_buf
        if requests:
            MPI.Request.Waitall(requests)
        
    def finalize(self):
        pass


class MPITimer:
    """
    Parallel timer with global reporting capabilities.
    """
    def __init__(self, mpi_manager):
        self.mpi = mpi_manager
        self.timers = {}
        self.accumulated = {}
    
    def start(self, name):
        """Start a timer by name."""
        self.timers[name] = time.time()
        if name not in self.accumulated:
            self.accumulated[name] = 0.0
            
    def stop(self, name):
        """Stop a timer and accumulate time."""
        if name in self.timers:
            t_now = time.time()
            dt = t_now - self.timers[name]
            self.accumulated[name] += dt
    
    def report(self):
        """Collect and print timing statistics from all ranks."""
        self.mpi.barrier()
        
        if self.mpi.rank == 0:
            print("\n" + "="*60)
            print("  PERFORMANCE REPORT (MPI-Parallel)")
            print("="*60)
            print(f"  {'Section':<20} | {'Min (s)':<10} | {'Max (s)':<10} | {'Avg (s)':<10}")
            print("-" * 60)
            
        # Sort keys to ensure consistent order across ranks
        keys = sorted(list(self.accumulated.keys()))
        
        for k in keys:
            local_val = self.accumulated[k]
            
            # Global reductions
            min_val = self.mpi.global_min(local_val)
            max_val = self.mpi.global_max(local_val)
            sum_val = self.mpi.global_sum(local_val)
            avg_val = sum_val / self.mpi.size
            
            if self.mpi.rank == 0:
                print(f"  {k:<20} | {min_val:<10.4f} | {max_val:<10.4f} | {avg_val:<10.4f}")
        
        if self.mpi.rank == 0:
            print("="*60 + "\n")
