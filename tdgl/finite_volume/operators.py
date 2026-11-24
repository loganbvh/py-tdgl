import ctypes
import os
import warnings
from typing import Callable, List, Tuple, Union

import numpy as np
import scipy.sparse as sp

try:
    import cupy  # type: ignore
except ImportError:
    cupy = None
else:
    from cupyx.scipy.sparse import csc_matrix, csr_matrix  # type: ignore
    from cupyx.scipy.sparse.linalg import factorized  # type: ignore

try:
    import pypardiso  # type: ignore
except ImportError:
    pypardiso = None

from ..solver.options import SolverOptionsError, SparseSolver
from .mesh import Mesh


def _get_spmatrix_offsets_cupy(spmatrix, i, j):
    """Calculates the sparse matrix offsets for a set of rows ``i`` and columns ``j``."""
    # See _set_many() at
    # https://github.com/cupy/cupy/blob/5c32e40af32f6f9627e09d47ecfeb7e9281ccab2/cupyx/scipy/sparse/_compressed.py#L525
    i, j, M, N = spmatrix._prepare_indices(i, j)
    new_sp = csr_matrix(
        (
            cupy.arange(spmatrix.nnz, dtype=cupy.float32),
            spmatrix.indices,
            spmatrix.indptr,
        ),
        shape=(M, N),
    )
    offsets = new_sp._get_arrayXarray(i, j, not_found_val=-1).astype(cupy.int32).ravel()
    return offsets, (i, j, M, N)


def _spmatrix_set_many(spmatrix, i, j, x):
    """spmatrix.__setitem__()"""
    if sp.issparse(spmatrix):
        spmatrix[i, j] = x
        return

    i, j = spmatrix._swap(i, j)
    offsets, (i, j, M, N) = _get_spmatrix_offsets_cupy(spmatrix, i, j)

    mask = offsets > -1
    # update where possible
    spmatrix.data[offsets[mask]] = x[mask]

    if not mask.all():
        # only insertions remain
        mask = ~mask
        i = i[mask]
        i[i < 0] += M
        j = j[mask]
        j[j < 0] += N
        spmatrix._insert_many(i, j, x[mask])


def build_divergence(mesh: Mesh) -> sp.csr_array:
    """Build the divergence matrix that takes the divergence of a function living
    on the edges onto the sites.

    Args:
        mesh: The mesh.

    Returns:
        The divergence matrix.
    """
    edge_mesh = mesh.edge_mesh
    # Indices for each edge
    edge_indices = np.arange(len(edge_mesh.edges))
    # Compute the weights for each edge
    weights = edge_mesh.dual_edge_lengths
    # Rows and cols to update
    edges0 = edge_mesh.edges[:, 0]
    edges1 = edge_mesh.edges[:, 1]
    rows = np.concatenate([edges0, edges1])
    cols = np.concatenate([edge_indices, edge_indices])
    values = np.concatenate(
        [weights / mesh.areas[edges0], -weights / mesh.areas[edges1]]
    )
    return sp.csr_array(
        (values, (rows, cols)), shape=(len(mesh.sites), len(edge_mesh.edges))
    )


def build_gradient(
    mesh: Mesh,
    link_exponents: Union[np.ndarray, None] = None,
    weights: Union[np.ndarray, None] = None,
) -> sp.csr_array:
    """Build the gradient for a function living on the sites onto the edges.

    Args:
        mesh: The mesh.
        link_exponents: The value is integrated, exponentiated and used as
            a link variable.

    Returns:
        The gradient matrix.
    """
    edge_mesh = mesh.edge_mesh
    edge_indices = np.arange(len(edge_mesh.edges))
    if weights is None:
        weights = 1 / edge_mesh.edge_lengths
    if link_exponents is None:
        link_variable_weights = np.ones(len(weights))
    else:
        link_variable_weights = np.exp(
            -1j * np.einsum("ij, ij -> i", link_exponents, edge_mesh.directions)
        )
    rows = np.concatenate([edge_indices, edge_indices])
    cols = np.concatenate([edge_mesh.edges[:, 1], edge_mesh.edges[:, 0]])
    values = np.concatenate([link_variable_weights * weights, -weights])
    return sp.csr_array(
        (values, (rows, cols)), shape=(len(edge_mesh.edges), len(mesh.sites))
    )


def build_laplacian(
    mesh: Mesh,
    link_exponents: Union[np.ndarray, None] = None,
    fixed_sites: Union[np.ndarray, None] = None,
    free_rows: Union[np.ndarray, None] = None,
    fixed_sites_eigenvalues: float = 1,
    weights: Union[np.ndarray, None] = None,
) -> Tuple[sp.csc_array, np.ndarray]:
    """Build a Laplacian matrix on a given mesh.

    The default boundary condition is homogenous Neumann conditions. To get
    Dirichlet conditions, add fixed sites. To get non-homogenous Neumann condition,
    the flux needs to be specified using a Neumann boundary Laplacian matrix.

    Args:
        mesh: The mesh.
        link_exponents: The value is integrated, exponentiated and used as a
            link variable.
        fixed_sites: The sites to hold fixed.
        fixed_sites_eigenvalues: The eigenvalues for the fixed sites.

    Returns:
        The Laplacian matrix and indices of non-fixed rows.
    """
    if fixed_sites is None:
        fixed_sites = np.array([], dtype=int)

    edge_mesh = mesh.edge_mesh
    if weights is None:
        weights = edge_mesh.dual_edge_lengths / edge_mesh.edge_lengths
    if link_exponents is None:
        link_variable_weights = np.ones(len(weights))
    else:
        link_variable_weights = np.exp(
            -1j * np.einsum("ij, ij -> i", link_exponents, edge_mesh.directions)
        )
    edges0 = edge_mesh.edges[:, 0]
    edges1 = edge_mesh.edges[:, 1]
    rows = np.concatenate([edges0, edges1, edges0, edges1])
    cols = np.concatenate([edges1, edges0, edges0, edges1])
    areas0 = mesh.areas[edges0]
    areas1 = mesh.areas[edges1]
    values = np.concatenate(
        [
            weights * link_variable_weights / areas0,
            weights * link_variable_weights.conjugate() / areas1,
            -weights / areas0,
            -weights / areas1,
        ]
    )
    # Exclude all edges connected to fixed sites and set the
    # fixed site diagonal elements separately.
    if free_rows is None:
        free_rows = np.isin(rows, fixed_sites, invert=True)
    rows = rows[free_rows]
    cols = cols[free_rows]
    values = values[free_rows]
    rows = np.concatenate([rows, fixed_sites])
    cols = np.concatenate([cols, fixed_sites])
    values = np.concatenate(
        [values, fixed_sites_eigenvalues * np.ones(len(fixed_sites))]
    )
    laplacian = sp.csc_array(
        (values, (rows, cols)), shape=(len(mesh.sites), len(mesh.sites))
    )
    return laplacian, free_rows


def build_neumann_boundary_laplacian(
    mesh: Mesh, fixed_sites: Union[np.ndarray, None] = None
) -> sp.csr_array:
    """Build extra matrix for the Laplacian to set non-homogenous Neumann
    boundary conditions.

    Args:
        mesh: The mesh.
        fixed_sites: The fixed sites.

    Returns:
        The Neumann boundary matrix.
    """

    edge_mesh = mesh.edge_mesh
    boundary_index = np.arange(len(edge_mesh.boundary_edge_indices))
    # Get the boundary edges which are stored in the beginning of
    # the edge vector
    boundary_edges = edge_mesh.edges[edge_mesh.boundary_edge_indices]
    boundary_edges_length = edge_mesh.edge_lengths[edge_mesh.boundary_edge_indices]
    # Rows and cols to update
    rows = np.concatenate([boundary_edges[:, 0], boundary_edges[:, 1]])
    cols = np.concatenate([boundary_index, boundary_index])
    # The values
    values = np.concatenate(
        [
            boundary_edges_length / (2 * mesh.areas[boundary_edges[:, 0]]),
            boundary_edges_length / (2 * mesh.areas[boundary_edges[:, 1]]),
        ]
    )
    # Build the matrix
    neumann_laplacian = sp.csr_array(
        (values, (rows, cols)), shape=(len(mesh.sites), len(boundary_index))
    )
    # Change the rows corresponding to fixed sites to identity
    if fixed_sites is not None:
        # Convert laplacian to list of lists
        # This makes it quick to do slices
        neumann_laplacian = neumann_laplacian.tolil()
        # Change the rows corresponding to the fixed sites
        neumann_laplacian[fixed_sites, :] = 0

    return neumann_laplacian.tocsr(copy=False)


class PardisoSolve:
    """MKL PARDISO with the factorization done once and only the solve phase (33) per call.

    pypardiso's ``spsolve`` compares or hashes the matrix and converts the index arrays on every call, which costs
    about as much as the solve itself for the scalar-potential system.
    """

    def __init__(self, A: sp.csr_matrix, mtype: int):
        if pypardiso is None:
            raise SolverOptionsError(
                "SparseSolver.PARDISO requires the pypardiso Python package,"
                " which is not installed. Install it with 'pip install pypardiso'."
            )

        A = sp.csr_matrix(A, dtype=float)
        A.sort_indices()
        self.A = A
        self.solver = pypardiso.PyPardisoSolver(mtype=mtype)
        self.solver.factorize(A)
        self.solver.set_phase(33)
        self.ia = A.indptr.astype(np.int32) + 1
        self.ja = A.indices.astype(np.int32) + 1

    def __call__(self, b: np.ndarray) -> np.ndarray:
        import ctypes

        s = self.solver
        b = np.asfortranarray(b, dtype=float)
        x = np.zeros_like(b)
        err = ctypes.c_int32(0)
        i32p = ctypes.POINTER(ctypes.c_int32)
        f64p = ctypes.POINTER(ctypes.c_double)
        s._mkl_pardiso(
            s.pt.ctypes.data_as(ctypes.POINTER(s._pt_type[0])),
            ctypes.byref(ctypes.c_int32(1)),
            ctypes.byref(ctypes.c_int32(1)),
            ctypes.byref(ctypes.c_int32(s.mtype)),
            ctypes.byref(ctypes.c_int32(33)),
            ctypes.byref(ctypes.c_int32(self.A.shape[0])),
            self.A.data.ctypes.data_as(f64p),
            self.ia.ctypes.data_as(i32p),
            self.ja.ctypes.data_as(i32p),
            s.perm.ctypes.data_as(i32p),
            ctypes.byref(ctypes.c_int32(1)),
            s.iparm.ctypes.data_as(i32p),
            ctypes.byref(ctypes.c_int32(s.msglvl)),
            b.ctypes.data_as(f64p),
            x.ctypes.data_as(f64p),
            ctypes.byref(err),
        )
        if err.value != 0:
            raise RuntimeError(f"PARDISO error {err.value}")
        return x


_MU_PIN = 0


def _pinned_mu_matrix(mesh: Mesh, weights: np.ndarray) -> sp.csc_matrix:
    """The positive definite ``-K`` with ``mu = 0`` pinned at site ``_MU_PIN``."""
    edges = mesh.edge_mesh.edges
    n = len(mesh.sites)
    pin = _MU_PIN
    keep = (edges[:, 0] != pin) & (edges[:, 1] != pin)
    e0, e1, w = edges[keep, 0], edges[keep, 1], weights[keep]
    diag = np.bincount(edges[:, 0], weights, minlength=n) + np.bincount(
        edges[:, 1], weights, minlength=n
    )
    diag[pin] = 1.0
    rows = np.concatenate([e0, e1, np.arange(n)])
    cols = np.concatenate([e1, e0, np.arange(n)])
    vals = np.concatenate([-w, -w, diag])
    return sp.csc_matrix((vals, (rows, cols)), shape=(n, n))


def build_symmetric_mu_solve(
    mesh: Mesh, weights: np.ndarray, sparse_solver: SparseSolver
) -> Callable:
    """Solver for the scalar potential through the symmetric form of its Laplacian.

    The ``mu`` Laplacian is ``D^-1 K`` with ``D`` the site areas and ``K`` the weighted graph Laplacian, so
    ``(D^-1 K) mu = r`` is ``(-K) mu = -D r`` with ``-K`` symmetric positive semidefinite. Its constant null space is
    removed by pinning ``mu = 0`` at one site, which leaves a positive definite system: an LDL^T-like SuperLU in
    symmetric mode, or a PARDISO Cholesky (mtype 2).
    """
    S = _pinned_mu_matrix(mesh, weights)
    pin = _MU_PIN
    areas = mesh.areas

    if sparse_solver is SparseSolver.PARDISO_SYM:
        inner = PardisoSolve(sp.triu(S, format="csr"), mtype=2)
    else:
        lu = sp.linalg.splu(
            S,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options=dict(SymmetricMode=True),
        )
        inner = lu.solve

    def solve(rhs: np.ndarray) -> np.ndarray:
        b = -areas * rhs
        b[pin] = 0.0
        return inner(b)

    return solve


CUDSS_INSTALL_HINT = (
    "Install it with 'pip install tdgl[cudss-cu13]' for CUDA 13"
    " or 'pip install tdgl[cudss-cu12]' for CUDA 12, matching your CuPy wheel."
)


def _cudss_library_candidates(cuda_major: int) -> List[str]:
    """Paths of ``libcudss`` in the ``nvidia-cudss-cu{cuda_major}`` wheel."""
    try:
        import nvidia  # type: ignore
    except ImportError:
        return []
    # cuDSS 0.x ships libcudss.so.0 and 1.x ships libcudss.so.1, both in nvidia/cu{major}/lib.
    return [
        os.path.join(root, f"cu{cuda_major}", "lib", name)
        for root in getattr(nvidia, "__path__", [])
        for name in ("libcudss.so.0", "libcudss.so.1")
    ]


def _load_cudss(cuda_major: int, dlopen: Callable = ctypes.CDLL) -> Union[str, None]:
    """Preload ``libcudss`` from the pip wheel that matches the CUDA major version of CuPy.

    nvmath-python does not always find the wheel's library in a plain virtual environment, but it picks up a
    library already loaded with ``RTLD_GLOBAL``. Returns the path loaded, or ``None`` to leave the search to
    nvmath-python, for example for a system cuDSS on ``LD_LIBRARY_PATH``.
    """
    for path in _cudss_library_candidates(cuda_major):
        if os.path.isfile(path):
            dlopen(path, mode=ctypes.RTLD_GLOBAL)
            return path
    return None


def build_cudss_mu_solve(mesh: Mesh, weights: np.ndarray) -> Callable:
    """GPU solver for the scalar potential through cuDSS, via nvmath-python.

    Factors the pinned matrix of :func:`build_symmetric_mu_solve` once on the GPU as SPD, so each call runs only
    the cuDSS solve phase. Takes and returns CuPy arrays, so ``mu`` stays on the GPU.
    """
    if cupy is None:
        raise SolverOptionsError(
            "SparseSolver.CUDSS requires the CuPy Python package. " + CUDSS_INSTALL_HINT
        )
    try:
        import nvmath  # type: ignore
    except ImportError as exc:
        raise SolverOptionsError(
            "SparseSolver.CUDSS requires the nvmath-python package and cuDSS. "
            + CUDSS_INSTALL_HINT
        ) from exc

    S = sp.csr_matrix(_pinned_mu_matrix(mesh, weights))
    S.sort_indices()
    pin = _MU_PIN
    adv = nvmath.sparse.advanced
    b = cupy.zeros(S.shape[0], dtype=float)
    try:
        _load_cudss(cupy.cuda.runtime.runtimeGetVersion() // 1000)
        solver = adv.DirectSolver(
            csr_matrix(S),
            b,
            options=adv.DirectSolverOptions(
                sparse_system_type=adv.DirectSolverMatrixType.SPD
            ),
        )
    except Exception as exc:
        raise SolverOptionsError(
            f"SparseSolver.CUDSS could not start cuDSS ({exc!r}). " + CUDSS_INSTALL_HINT
        ) from exc
    solver.plan()
    solver.factorize()
    areas = cupy.asarray(mesh.areas)

    def solve(rhs):
        # The solver reads b in place, and solve() returns its own buffer.
        b[...] = -areas * rhs
        b[pin] = 0.0
        return solver.solve().copy()

    solve.solver = solver  # keeps the cuDSS handles alive with the closure
    return solve


class MeshOperators:
    """A container for the finite volume operators for a given mesh.

    Args:
        mesh: The :class:`tdgl.finite_volume.Mesh` instance for which to construct
            operators.
        sparse_solver: The sparse solver for which to build mesh operators.
        use_cupy: Use CuPy for linear algebra.
        fixed_sites: The indices of any sites for which the value of :math:`\\psi`
            and :math:`\\mu` are fixed as boundary conditions.
    """

    def __init__(
        self,
        mesh: Mesh,
        sparse_solver: SparseSolver,
        use_cupy: bool = False,
        fixed_sites: Union[np.ndarray, None] = None,
        fix_psi: bool = True,
    ):
        self.mesh = mesh
        self.areas = mesh.areas
        edge_mesh = mesh.edge_mesh
        self.edges = edge_mesh.edges
        self.edge_directions = edge_mesh.directions
        self.use_cupy = use_cupy
        self.sparse_solver = sparse_solver
        self.fixed_sites = fixed_sites
        self.fix_psi = fix_psi
        self.laplacian_free_rows: Union[np.ndarray, None] = None
        self.divergence: Union[sp.spmatrix, None] = None
        self.mu_laplacian: Union[sp.spmatrix, None] = None
        self.mu_boundary_laplacian: Union[sp.spmatrix, None] = None
        self.mu_laplacian_lu: Union[Callable, None] = None
        self.mu_solve: Union[Callable, None] = None
        self._psi_laplacian_csr: Union[sp.csr_array, None] = None
        self.psi_gradient: Union[sp.spmatrix, None] = None
        self.psi_laplacian: Union[sp.spmatrix, None] = None
        self.link_exponents: Union[np.ndarray, None] = None
        # Compute these quantities just once, as they never change.
        self.gradient_weights = 1 / edge_mesh.edge_lengths
        self.laplacian_weights = edge_mesh.dual_edge_lengths / edge_mesh.edge_lengths
        self.gradient_link_rows = np.arange(len(edge_mesh.edges), dtype=int)
        self.gradient_link_cols = edge_mesh.edges[:, 1]
        self.laplacian_link_rows = np.concatenate(
            [edge_mesh.edges[:, 0], edge_mesh.edges[:, 1]]
        )
        self.laplacian_link_cols = np.concatenate(
            [edge_mesh.edges[:, 1], edge_mesh.edges[:, 0]]
        )

    def build_operators(self) -> None:
        """Construct the vector potential-independent operators."""
        mesh = self.mesh
        self.mu_laplacian, _ = build_laplacian(mesh, weights=self.laplacian_weights)
        self.mu_boundary_laplacian = build_neumann_boundary_laplacian(mesh)
        self.mu_gradient = build_gradient(mesh, weights=self.gradient_weights)
        self.divergence = build_divergence(mesh)
        if self.use_cupy:
            if cupy is None:
                raise SolverOptionsError(
                    "use_cupy=True requires the CuPy Python package, which is"
                    " not installed. Install it with 'pip install cupy-cuda12x'"
                    " or the wheel matching your CUDA version."
                )
            self.mu_boundary_laplacian = csr_matrix(self.mu_boundary_laplacian)
            self.mu_gradient = csr_matrix(self.mu_gradient)
            self.divergence = csr_matrix(self.divergence)
            self.areas = cupy.array(self.areas)
            self.edge_directions = cupy.array(self.edge_directions)
        if self.sparse_solver is SparseSolver.CUDSS:
            if not self.use_cupy:
                raise SolverOptionsError(
                    "SparseSolver.CUDSS requires use_cupy=True,"
                    " that is, SolverOptions.gpu = True."
                )
            self.mu_laplacian = sp.csc_matrix(self.mu_laplacian)
            self.mu_laplacian_lu = None
            self.mu_solve = build_cudss_mu_solve(mesh, self.laplacian_weights)
        elif self.sparse_solver is SparseSolver.CUPY:
            if cupy is None:
                raise SolverOptionsError(
                    "SparseSolver.CUPY requires the CuPy Python package, which"
                    " is not installed. Install it with 'pip install cupy-cuda12x'"
                    " or the wheel matching your CUDA version."
                )
            self.mu_laplacian = csc_matrix(self.mu_laplacian)
            self.mu_laplacian_lu = factorized(self.mu_laplacian)
            self.mu_solve = self.mu_laplacian_lu
        elif self.sparse_solver is SparseSolver.PARDISO:
            # https://github.com/loganbvh/py-tdgl/issues/74
            # https://github.com/haasad/PyPardiso/issues/68
            self.mu_laplacian = sp.csc_matrix(self.mu_laplacian)
            self.mu_laplacian_lu = None
            self.mu_solve = PardisoSolve(sp.csr_matrix(self.mu_laplacian), mtype=11)
        elif self.sparse_solver in (SparseSolver.SUPERLU_SYM, SparseSolver.PARDISO_SYM):
            self.mu_laplacian = sp.csc_matrix(self.mu_laplacian)
            self.mu_laplacian_lu = None
            self.mu_solve = build_symmetric_mu_solve(
                mesh, self.laplacian_weights, self.sparse_solver
            )
        else:
            use_umfpack = self.sparse_solver is SparseSolver.UMFPACK
            sp.linalg.use_solver(useUmfpack=use_umfpack)
            self.mu_laplacian_lu = sp.linalg.factorized(self.mu_laplacian)
            self.mu_solve = self.mu_laplacian_lu

    def set_link_exponents(self, link_exponents: np.ndarray) -> None:
        """Set the link variables and construct the covarient gradient
        and Laplacian for psi.

        Args:
            link_exponents: The value is integrated, exponentiated and used as
                a link variable.
        """
        mesh = self.mesh
        xp = cupy if self.use_cupy else np
        self._psi_laplacian_csr = None
        self.link_exponents = xp.asarray(link_exponents)
        if self.psi_gradient is None:
            # Build the matrices from scratch
            self.psi_gradient = build_gradient(
                mesh,
                link_exponents=link_exponents,
                weights=self.gradient_weights,
            )
            if self.fix_psi:
                fixed_sites = self.fixed_sites
                free_rows = self.laplacian_free_rows
            else:
                fixed_sites = free_rows = None
            self.psi_laplacian, self.laplacian_free_rows = build_laplacian(
                mesh,
                link_exponents=link_exponents,
                fixed_sites=fixed_sites,
                free_rows=free_rows,
                weights=self.laplacian_weights,
            )
            if self.use_cupy:
                self.psi_gradient = csr_matrix(self.psi_gradient)
                self.psi_laplacian = csr_matrix(self.psi_laplacian)
                self.gradient_weights = cupy.asarray(self.gradient_weights)
                self.laplacian_weights = cupy.asarray(self.laplacian_weights)
            return
        # Just update the link variables
        edges = self.edges
        directions = self.edge_directions
        if self.link_exponents is None:
            link_variables = xp.ones(len(directions))
        else:
            link_variables = xp.exp(
                -1j * xp.einsum("ij, ij -> i", self.link_exponents, directions)
            )
        with warnings.catch_warnings():
            # This is faster than re-creating the sparse matrices from scratch.
            warnings.filterwarnings("ignore", category=sp.SparseEfficiencyWarning)
            # Update gradient for psi
            values = self.gradient_weights * link_variables
            rows = self.gradient_link_rows
            cols = self.gradient_link_cols
            # self.psi_gradient[rows, cols] = values
            _spmatrix_set_many(self.psi_gradient, rows, cols, values)
            # Update Laplacian for psi
            areas = self.areas
            weights = self.laplacian_weights
            values = xp.concatenate(
                [
                    weights * link_variables / areas[edges[:, 0]],
                    weights * link_variables.conjugate() / areas[edges[:, 1]],
                ]
            )
            # Only update rows that are not fixed by boundary conditions
            if self.fix_psi:
                free_rows = self.laplacian_free_rows[: len(self.laplacian_link_rows)]
                rows = self.laplacian_link_rows[free_rows]
                cols = self.laplacian_link_cols[free_rows]
                values = values[free_rows]
            else:
                rows = self.laplacian_link_rows
                cols = self.laplacian_link_cols
            # self.psi_laplacian[rows, cols] = values
            _spmatrix_set_many(self.psi_laplacian, rows, cols, values)

    def psi_laplacian_csr(self) -> sp.csr_array:
        """The psi Laplacian as CSR, rebuilt only after the link variables change."""
        if self._psi_laplacian_csr is None:
            lap = sp.csr_array(self.psi_laplacian)
            lap.sort_indices()
            self._psi_laplacian_csr = lap
        return self._psi_laplacian_csr

    def get_supercurrent(self, psi: np.ndarray):
        """Compute the supercurrent on the edges.

        Args:
            psi: The value of the complex order parameter.

        Returns:
            The supercurrent at each edge.
        """
        return (psi.conjugate()[self.edges[:, 0]] * (self.psi_gradient @ psi)).imag
