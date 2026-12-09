import numba
import numpy as np

try:
    import cupy  # type: ignore
    import cupyx  # type: ignore
    import cupyx.jit  # type: ignore # CuPy 14 no longer imports it with cupyx
except ImportError:
    cupy = None
    cupyx = None


@numba.njit(fastmath=True, parallel=True)
def get_A_induced_numba(
    J_site: np.ndarray,
    site_areas: np.ndarray,
    sites: np.ndarray,
    edge_centers: np.ndarray,
    A_induced: np.ndarray,
) -> None:
    """Calculates the induced vector potential on the mesh edges.

    Args:
        J_site: The current density on the sites, shape ``(n, )``
        site_areas: The mesh site areas, shape ``(n, )``
        sites: The mesh site coordinates, shape ``(n, 2)``
        edge_centers: The coordinates of the edge centers, shape ``(m, 2)``
        A_induced: The output array, shape ``(m, 2)``
    """
    assert J_site.ndim == 2
    assert J_site.shape[1] == 2
    assert sites.shape == J_site.shape
    assert edge_centers.ndim == 2
    assert edge_centers.shape[1] == 2
    for i in numba.prange(edge_centers.shape[0]):
        for k in range(J_site.shape[1]):
            tmp = 0.0
            for j in range(J_site.shape[0]):
                dx = edge_centers[i, 0] - sites[j, 0]
                dy = edge_centers[i, 1] - sites[j, 1]
                dr = np.sqrt(dx * dx + dy * dy)
                tmp += J_site[j, k] * site_areas[j] / dr
            A_induced[i, k] = tmp


get_A_induced_cupy = None

if cupy is not None:

    @cupyx.jit.rawkernel()
    def get_A_induced_cupy(
        J_site: cupy.ndarray,
        site_areas: cupy.ndarray,
        sites: cupy.ndarray,
        edge_centers: cupy.ndarray,
        A_induced: cupy.ndarray,
    ) -> None:
        """Calculates the induced vector potential on the mesh edges.

        Args:
            J_site: The current density on the sites, shape ``(n, )``
            site_areas: The mesh site areas, shape ``(n, )``
            sites: The mesh site coordinates, shape ``(n, 2)``
            edge_centers: The coordinates of the edge centers, shape ``(m, 2)``
            A_induced: The induced vector potential on the mesh edges,
                i.e. the output array, shape ``(m, 2)``.
        """
        i, k = cupyx.jit.grid(2)
        if i < edge_centers.shape[0] and k < J_site.shape[1]:
            # cupyx.jit types a bare 0.0 as float32, so the sum would run in single precision.
            tmp = cupy.float64(0.0)
            for j in cupyx.jit.range(sites.shape[0]):
                dx = edge_centers[i, 0] - sites[j, 0]
                dy = edge_centers[i, 1] - sites[j, 1]
                dr = cupy.sqrt(dx * dx + dy * dy)
                tmp += J_site[j, k] * site_areas[j] / dr
            A_induced[i, k] = tmp


@numba.njit(cache=True)
def _lagrange_weights(u: float, order: int, out: np.ndarray) -> int:
    """Lagrange interpolation weights on ``order`` unit-spaced grid nodes.

    Returns the first node index, with ``u`` in grid units.
    """
    base = int(np.floor(u - 0.5 * (order - 1) + 0.5))
    t = u - base
    for k in range(order):
        w = 1.0
        for m in range(order):
            if m != k:
                w *= (t - m) / (k - m)
        out[k] = w
    return base


@numba.njit(cache=True)
def _stencils(points, origin, spacing, order):
    n = points.shape[0]
    base = np.empty((n, 2), dtype=np.int64)
    weights = np.empty((n, 2, order))
    for i in range(n):
        for d in range(2):
            u = (points[i, d] - origin[d]) / spacing
            base[i, d] = _lagrange_weights(u, order, weights[i, d])
    return base, weights


@numba.njit(parallel=True, cache=True)
def _count_near(target_base, cell_start, ny_cells, radius):
    m = target_base.shape[0]
    nx_cells = cell_start.shape[0] // ny_cells
    counts = np.zeros(m + 1, dtype=np.int64)
    for i in numba.prange(m):
        bx, by = target_base[i, 0], target_base[i, 1]
        y0 = max(by - radius, 0)
        y1 = min(by + radius, ny_cells - 1)
        c = 0
        for x in range(max(bx - radius, 0), min(bx + radius, nx_cells - 1) + 1):
            c += cell_start[x * ny_cells + y1 + 1] - cell_start[x * ny_cells + y0]
        counts[i + 1] = c
    return counts


@numba.njit(parallel=True, cache=True)
def _near_field(
    targets,
    target_base,
    target_weights,
    sources,
    source_base,
    source_weights,
    order,
    cell_start,
    cell_sites,
    ny_cells,
    radius,
    kernel,
    indptr,
    indices,
    data,
):
    """Fills the near-field correction: exact 1 / r minus the grid's own value."""
    m = targets.shape[0]
    nx_cells = cell_start.shape[0] // ny_cells
    width = 2 * radius + order
    # kernel[i, j] holds the grid kernel at offset (i - kc, j - kc).
    kc = radius + order - 1
    chunk = 256
    num_chunks = (m + chunk - 1) // chunk
    for ic in numba.prange(num_chunks):
        tmp = np.empty((2 * kc + 1, width))
        u = np.empty((width, width))
        for i in range(ic * chunk, min((ic + 1) * chunk, m)):
            gx = target_weights[i, 0]
            gy = target_weights[i, 1]
            # u[t1, t2] = sum_a gx[a1] gy[a2] K(a - t), t in [-radius, radius + order - 1]
            for r in range(2 * kc + 1):
                for t2 in range(width):
                    s = 0.0
                    for a2 in range(order):
                        s += gy[a2] * kernel[r, a2 - (t2 - radius) + kc]
                    tmp[r, t2] = s
            for t1 in range(width):
                for t2 in range(width):
                    s = 0.0
                    for a1 in range(order):
                        s += gx[a1] * tmp[a1 - (t1 - radius) + kc, t2]
                    u[t1, t2] = s
            bx, by = target_base[i, 0], target_base[i, 1]
            y0 = max(by - radius, 0)
            y1 = min(by + radius, ny_cells - 1)
            k = indptr[i]
            for x in range(max(bx - radius, 0), min(bx + radius, nx_cells - 1) + 1):
                for p in range(
                    cell_start[x * ny_cells + y0], cell_start[x * ny_cells + y1 + 1]
                ):
                    j = cell_sites[p]
                    dx = targets[i, 0] - sources[j, 0]
                    dy = targets[i, 1] - sources[j, 1]
                    exact = 1.0 / np.sqrt(dx * dx + dy * dy)
                    ox = source_base[j, 0] - bx + radius
                    oy = source_base[j, 1] - by + radius
                    sx = source_weights[j, 0]
                    sy = source_weights[j, 1]
                    grid = 0.0
                    for b1 in range(order):
                        s = 0.0
                        for b2 in range(order):
                            s += sy[b2] * u[ox + b1, oy + b2]
                        grid += sx[b1] * s
                    indices[k] = j
                    data[k] = exact - grid
                    k += 1


@numba.njit(parallel=True, cache=True)
def _add_csr_matvec(indptr, indices, data, x, out):
    for i in numba.prange(out.shape[0]):
        s0 = 0.0
        s1 = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            s0 += data[k] * x[j, 0]
            s1 += data[k] * x[j, 1]
        out[i, 0] += s0
        out[i, 1] += s1


@numba.njit(parallel=True, cache=True)
def _spread(q, base, weights, order, cell_start, cell_sites, ny_cells, grid):
    grid[:] = 0.0
    nx_cells = cell_start.shape[0] // ny_cells
    num_stripes = (nx_cells + order - 1) // order
    # A stripe of order x-cells writes to at most 2 * order - 1 grid columns, so
    # stripes of equal parity never touch the same node.
    for parity in range(2):
        for k in numba.prange((num_stripes - parity + 1) // 2):
            stripe = 2 * k + parity
            x0 = stripe * order
            x1 = min(x0 + order, nx_cells)
            for p in range(cell_start[x0 * ny_cells], cell_start[x1 * ny_cells]):
                j = cell_sites[p]
                bx, by = base[j, 0], base[j, 1]
                for b1 in range(order):
                    wx = weights[j, 0, b1]
                    for b2 in range(order):
                        w = wx * weights[j, 1, b2]
                        grid[0, bx + b1, by + b2] += w * q[j, 0]
                        grid[1, bx + b1, by + b2] += w * q[j, 1]


@numba.njit(parallel=True, cache=True)
def _gather(grid, base, weights, order, out):
    for i in numba.prange(out.shape[0]):
        bx, by = base[i, 0], base[i, 1]
        for c in range(2):
            s = 0.0
            for a1 in range(order):
                t = 0.0
                for a2 in range(order):
                    t += weights[i, 1, a2] * grid[c, bx + a1, by + a2]
                s += weights[i, 0, a1] * t
            out[i, c] = s


class FFTInducedVectorPotential:
    """Evaluates the induced vector potential with a precorrected FFT.

    The sum in :func:`get_A_induced_numba` is a 2D convolution of point charges
    ``J_site * site_areas`` with the kernel ``1 / r``. This class spreads the charges
    onto a uniform grid with Lagrange interpolation, convolves them with the kernel
    on a zero-padded grid by FFT, and interpolates the result back to the edge
    centers. For each pair of edge and site whose stencils start at most ``radius``
    grid cells apart in each direction, a sparse correction replaces the grid's
    value with the exact ``1 / r``. All of this depends only on the mesh, so it is
    built once. The error falls as ``order`` and ``radius`` grow.

    Args:
        sites: The mesh site coordinates, shape ``(n, 2)``
        edge_centers: The coordinates of the edge centers, shape ``(m, 2)``
        spacing: The grid spacing, in the units of ``sites``.
        order: The number of grid nodes per dimension in the interpolation stencil.
        radius: The near-field radius in grid cells, at least ``order`` so that
            every pair whose stencils overlap is corrected.
    """

    def __init__(
        self,
        sites: np.ndarray,
        edge_centers: np.ndarray,
        spacing: float,
        order: int = 8,
        radius: int = 10,
    ):
        import scipy.fft

        if radius < order:
            raise ValueError(f"radius ({radius}) must be >= order ({order}).")
        sites = np.ascontiguousarray(sites, dtype=float)
        edge_centers = np.ascontiguousarray(edge_centers, dtype=float)
        self.spacing = h = float(spacing)
        self.order = order
        self.radius = radius
        points = np.concatenate([sites, edge_centers])
        origin = points.min(axis=0) - 0.5 * order * h
        nx, ny = np.ceil((points.max(axis=0) - origin) / h).astype(int) + order + 2
        self.grid_shape = (int(nx), int(ny))

        src_base, src_w = _stencils(sites, origin, h, order)
        self._tgt_base, self._tgt_w = _stencils(edge_centers, origin, h, order)

        # Hockney free-space convolution: the padded kernel wraps negative offsets.
        self.padded_shape = (
            scipy.fft.next_fast_len(2 * int(nx) - 1, real=True),
            scipy.fft.next_fast_len(2 * int(ny) - 1, real=True),
        )
        px, py = self.padded_shape
        ox = np.arange(px)
        ox = np.where(ox <= px // 2, ox, ox - px)
        oy = np.arange(py)
        oy = np.where(oy <= py // 2, oy, oy - py)
        r = h * np.hypot(ox[:, None], oy[None, :])
        # The zero-offset value is arbitrary, since the near-field correction cancels it.
        r[0, 0] = np.inf
        self._kernel_hat = scipy.fft.rfft2(1.0 / r)
        kc = radius + order - 1
        o = np.arange(-kc, kc + 1)
        rk = h * np.hypot(o[:, None], o[None, :])
        rk[kc, kc] = np.inf
        local_kernel = 1.0 / rk

        # Bin the sites by the first node of their stencil.
        cell = src_base[:, 0] * ny + src_base[:, 1]
        cell_sites = np.argsort(cell, kind="stable").astype(np.int64)
        cell_start = np.searchsorted(cell[cell_sites], np.arange(nx * ny + 1))
        cell_start = cell_start.astype(np.int64)
        counts = _count_near(self._tgt_base, cell_start, int(ny), radius)
        indptr = np.cumsum(counts)
        indices = np.empty(indptr[-1], dtype=np.int32)
        data = np.empty(indptr[-1], dtype=float)
        _near_field(
            edge_centers,
            self._tgt_base,
            self._tgt_w,
            sites,
            src_base,
            src_w,
            order,
            cell_start,
            cell_sites,
            int(ny),
            radius,
            local_kernel,
            indptr,
            indices,
            data,
        )
        self._near = (indptr, indices, data)
        self._src = (src_base, src_w, order, cell_start, cell_sites, int(ny))
        self._rho = np.empty((2, int(nx), int(ny)))
        self._charges = np.empty((len(sites), 2))

    @property
    def near_field_nnz(self) -> int:
        """The number of stored near-field pairs."""
        return len(self._near[1])

    @property
    def stored_bytes(self) -> int:
        """The memory held by the precomputed arrays, in bytes."""
        arrays = [*self._near, *self._src[:2], *self._src[3:5], self._kernel_hat]
        arrays += [self._tgt_base, self._tgt_w, self._rho, self._charges]
        return sum(a.nbytes for a in arrays)

    def __call__(
        self, J_site: np.ndarray, site_areas: np.ndarray, A_induced: np.ndarray
    ) -> None:
        """Calculates the induced vector potential on the mesh edges.

        Args:
            J_site: The current density on the sites, shape ``(n, 2)``
            site_areas: The mesh site areas, shape ``(n, )``
            A_induced: The output array, shape ``(m, 2)``
        """
        import scipy.fft

        workers = numba.get_num_threads()
        q = np.multiply(J_site, site_areas[:, np.newaxis], out=self._charges)
        _spread(q, *self._src, self._rho)
        rho_hat = scipy.fft.rfft2(self._rho, s=self.padded_shape, workers=workers)
        rho_hat *= self._kernel_hat
        phi = scipy.fft.irfft2(rho_hat, s=self.padded_shape, workers=workers)
        _gather(phi, self._tgt_base, self._tgt_w, self.order, A_induced)
        _add_csr_matvec(*self._near, q, A_induced)


_CUPY_FFT_KERNELS = r"""
extern "C" __global__ void spread_csr(
    const long long* indptr, const int* indices, const double* data,
    const double* q, const int rows, const int ny, const int py, const long long plane,
    double* rho)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    double s0 = 0.0, s1 = 0.0;
    for (long long k = indptr[r]; k < indptr[r + 1]; k++) {
        int j = indices[k];
        double w = data[k];
        s0 += w * q[2 * j];
        s1 += w * q[2 * j + 1];
    }
    long long o = (long long)(r / ny) * py + r % ny;
    rho[o] = s0;
    rho[plane + o] = s1;
}

extern "C" __global__ void gather_near(
    const long long* base, const double* weights, const int order,
    const double* phi, const int py, const long long plane,
    const long long* indptr, const int* indices, const double* data,
    const double* q, const int m, double* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    long long bx = base[2 * i], by = base[2 * i + 1];
    const double* wx = weights + (long long)i * 2 * order;
    const double* wy = wx + order;
    double g[2];
    for (int c = 0; c < 2; c++) {
        double s = 0.0;
        for (int a1 = 0; a1 < order; a1++) {
            const double* row = phi + c * plane + (bx + a1) * py + by;
            double t = 0.0;
            for (int a2 = 0; a2 < order; a2++) {
                t += wy[a2] * row[a2];
            }
            s += wx[a1] * t;
        }
        g[c] = s;
    }
    double s0 = 0.0, s1 = 0.0;
    for (long long k = indptr[i]; k < indptr[i + 1]; k++) {
        int j = indices[k];
        double w = data[k];
        s0 += w * q[2 * j];
        s1 += w * q[2 * j + 1];
    }
    out[2 * i] = g[0] + s0;
    out[2 * i + 1] = g[1] + s1;
}
"""


class CupyFFTInducedVectorPotential:
    """Evaluates :class:`FFTInducedVectorPotential` on the GPU.

    The setup stays on the CPU. This class copies its arrays to the device once,
    so each evaluation keeps the current density and the result on the device.
    The spread is a gather over a precomputed grid-node by site matrix, and the
    near-field correction is fused with the interpolation back to the edges, so
    every output is a fixed-order sum and the result is deterministic.

    Args:
        op: The CPU operator whose setup to reuse.
    """

    def __init__(self, op: FFTInducedVectorPotential):
        import scipy.sparse as sp

        if cupy is None:
            raise RuntimeError("CupyFFTInducedVectorPotential requires CuPy.")
        self.order = op.order
        self.grid_shape = op.grid_shape
        self.padded_shape = op.padded_shape
        nx, ny = self.grid_shape
        px, py = self.padded_shape
        src_base, src_w, order, _, _, _ = op._src
        n = src_base.shape[0]
        # Row (bx + b1) * ny + by + b2 holds the stencil weight of every site there.
        b1, b2 = np.meshgrid(np.arange(order), np.arange(order), indexing="ij")
        rows = (src_base[:, 0, None, None] + b1) * ny + src_base[:, 1, None, None] + b2
        data = src_w[:, 0, :, None] * src_w[:, 1, None, :]
        cols = np.broadcast_to(np.arange(n)[:, None, None], rows.shape)
        spread = sp.csr_matrix(
            (data.ravel(), (rows.ravel(), cols.ravel())), shape=(nx * ny, n)
        )
        spread.sort_indices()

        def csr_to_device(indptr, indices, data):
            return (
                cupy.asarray(indptr, dtype=cupy.int64),
                cupy.asarray(indices, dtype=cupy.int32),
                cupy.asarray(data, dtype=cupy.float64),
            )

        self._spread = csr_to_device(spread.indptr, spread.indices, spread.data)
        self._near = csr_to_device(*op._near)
        self._tgt_base = cupy.asarray(op._tgt_base, dtype=cupy.int64)
        self._tgt_w = cupy.asarray(op._tgt_w, dtype=cupy.float64)
        self._kernel_hat = cupy.asarray(op._kernel_hat)
        # Spread writes only the top-left (nx, ny) block, so the padding stays zero.
        self._rho = cupy.zeros((2, px, py), dtype=cupy.float64)
        self._charges = cupy.empty((n, 2), dtype=cupy.float64)
        module = cupy.RawModule(code=_CUPY_FFT_KERNELS)
        self._spread_kernel = module.get_function("spread_csr")
        self._gather_kernel = module.get_function("gather_near")

    @property
    def stored_bytes(self) -> int:
        """The device memory held by the precomputed arrays, in bytes."""
        arrays = [*self._spread, *self._near, self._tgt_base, self._tgt_w]
        arrays += [self._kernel_hat, self._rho, self._charges]
        return sum(a.nbytes for a in arrays)

    def __call__(
        self,
        J_site: "cupy.ndarray",
        site_areas: "cupy.ndarray",
        A_induced: "cupy.ndarray",
    ) -> None:
        """Calculates the induced vector potential on the mesh edges.

        Args:
            J_site: The current density on the sites, shape ``(n, 2)``
            site_areas: The mesh site areas, shape ``(n, )``
            A_induced: The C-contiguous output array, shape ``(m, 2)``
        """
        import cupyx.scipy.fft

        threads = 256
        nx, ny = self.grid_shape
        px, py = self.padded_shape
        plane = np.int64(px * py)
        q = cupy.multiply(J_site, site_areas[:, None], out=self._charges)
        rows = nx * ny
        self._spread_kernel(
            ((rows + threads - 1) // threads,),
            (threads,),
            (
                *self._spread,
                q,
                np.int32(rows),
                np.int32(ny),
                np.int32(py),
                plane,
                self._rho,
            ),
        )
        rho_hat = cupyx.scipy.fft.rfft2(self._rho)
        rho_hat *= self._kernel_hat
        phi = cupyx.scipy.fft.irfft2(rho_hat, s=self.padded_shape)
        m = A_induced.shape[0]
        self._gather_kernel(
            ((m + threads - 1) // threads,),
            (threads,),
            (
                self._tgt_base,
                self._tgt_w,
                np.int32(self.order),
                phi,
                np.int32(py),
                plane,
                *self._near,
                q,
                np.int32(m),
                A_induced,
            ),
        )
