from dataclasses import dataclass
from enum import Enum
from typing import Union


class SolverOptionsError(ValueError):
    pass


class SparseSolver(Enum):
    """Supported sparse linear solvers."""

    SUPERLU: str = "superlu"
    UMFPACK: str = "umfpack"
    PARDISO: str = "pardiso"
    CUPY: str = "cupy"
    SUPERLU_SYM: str = "superlu_sym"
    PARDISO_SYM: str = "pardiso_sym"
    CHOLMOD: str = "cholmod"
    CUDSS: str = "cudss"


@dataclass
class SolverOptions:
    """Options for the TDGL solver.

    Args:
        solve_time: Total simulation time, after any thermalization.
        skip_time: Amount of 'thermalization' time to simulate before recording data.
        dt_init: Initial time step.
        dt_max: Maximum adaptive time step.
        adaptive: Whether to use an adpative time step. Setting ``dt_init = dt_max``
            is equivalent to setting ``adaptive = False``.
        adaptive_window: Number of most recent solve steps to consider when
            computing the time step adaptively.
        max_solve_retries: The maximum number of times to reduce the time step in a
            given solve iteration before giving up.
        adaptive_time_step_multiplier: The factor by which to multiple the time
            step ``dt`` for each adaptive solve retry.
        terminal_psi: Fixed value for the order parameter in current terminals.
        output_file: Path to an HDF5 file in which to save the data.
            If the file name already exists, a unique name will be generated.
            If ``output_file`` is ``None``, the solver results will not be saved
            to disk.
        gpu: Use the GPU via CuPy. This option requires a GPU and the
            CuPy Python package, which can be installed via pip.
        sparse_solver: One of ``"superlu"``, ``"umfpack"``, ``"pardiso"``, ``"cupy"``, ``"superlu_sym"``,
            ``"pardiso_sym"``, ``"cholmod"``, or ``"cudss"``. The ``_sym`` solvers, ``"cholmod"``, and ``"cudss"``
            factor the symmetric (area-weighted) form of the scalar-potential Laplacian with one site pinned to
            remove its constant null space, so ``mu`` differs from the other solvers by a constant, which only
            rotates the global phase of ``psi``.
            ``"cholmod"`` is a sparse Cholesky factorization and requires scikit-sparse >= 0.5.
            ``"umfpack"`` requires suitesparse, which can be installed via conda,
            and scikit-umfpack, which can be installed via pip.
            ``"pardiso"`` requires an Intel CPU and the pypardiso package, which can be installed via pip or conda.
            ``"cupy"`` requires a GPU and the CuPy Python package, which can be installed via pip.
            ``"cudss"`` factors the ``"superlu_sym"`` system once on the GPU with NVIDIA cuDSS, so ``mu`` stays on the GPU.
            It requires ``gpu=True`` and the nvmath-python package with cuDSS.
        field_units: The units for magnetic fields.
        current_units: The units for currents.
        pause_on_interrupt: Pause the simulation in the event of a ``KeyboardInterrupt``.
        save_every: Save interval in units of solve steps.
        progress_interval: Minimum number of solve steps between progress bar updates.
        monitor: Plot data in real time as the simulation is running.
        monitor_update_interval: The monitor update interval in seconds.
        include_screening: Whether to include screening in the simulation.
        max_iterations_per_step: The maximum number of screening iterations per solve
            step.
        screening_tolerance: Relative tolerance for the induced vector potential, used
            to evaluate convergence of the screening calculation within a single time
            step.
        screening_step_size: Step size :math:`\\alpha` for Polyak's method.
        screening_step_drag: Drag parameter :math:`\\beta` for Polyak's method.
        fused_kernels: Use the fused numba kernels for the CPU time step instead of NumPy and SciPy products.
            Ignored with ``gpu=True``.
        implicit_laplacian: Treat the covariant Laplacian in the psi update implicitly (linearly implicit Euler,
            solved by Jacobi-preconditioned BiCGSTAB), which removes the explicit stability limit on ``dt``. The
            scheme stays first order and has the same static states (``mu psi = 0`` everywhere), so with a large
            ``dt_max`` it is meant for relaxing to such states. In a dynamic state (a finite voltage, moving vortices)
            the splitting error grows with ``dt``; keep ``dt_max`` near 0.02 there. ``dt_max`` above about 1 is
            unstable, since ``mu`` stays explicit. Requires ``fused_kernels`` and no GPU.
        implicit_rtol: Relative residual tolerance of the implicit solve.
        implicit_maxiter: Iteration limit of the implicit solve.
        implicit_solver: Krylov method of the implicit solve, ``"bicgstab"`` or ``"cg"``. ``"cg"`` runs CG in the
            inner product that makes the system Hermitian, at one matrix-vector product per iteration, starting from
            ``psi`` plus the previous step's increment scaled by the ratio of the time steps. It falls back to
            BiCGSTAB from the same guess if CG breaks down or misses ``implicit_rtol``. Results change at the level
            of ``implicit_rtol``.
        screening_method: How to evaluate the induced vector potential when ``include_screening`` is True.
            ``"fft"`` (the default) uses a precorrected FFT. It spreads the currents onto a uniform grid,
            convolves them with ``1 / r`` by FFT, and replaces the grid value with the exact sum for nearby site
            and edge pairs. After a one-time setup, its cost grows as ``N log N`` in the mesh size. With the
            default settings it agrees with the direct sum to about 1e-8 of the largest value, and it stores about
            3 kB per site. It runs on the CPU, so with ``gpu=True`` it copies the current density to the host and
            the result back at each screening iteration. ``"direct"`` sums over all site and edge pairs. It is
            exact, but its cost is proportional to the product of the numbers of sites and edges.
        screening_fft_spacing: Grid spacing of the ``"fft"`` method, relative to the mean site spacing
            ``sqrt(mean(mesh.areas))``. A smaller spacing stores fewer near-field pairs but uses a larger grid.
        screening_fft_order: Nodes per dimension of the ``"fft"`` interpolation stencil. A higher order is
            more accurate.
        screening_fft_radius: Near-field radius of the ``"fft"`` method in grid cells, at least
            ``screening_fft_order``. A larger radius is more accurate and stores more near-field pairs.
    """

    solve_time: float
    skip_time: float = 0.0
    dt_init: float = 1e-6
    dt_max: float = 1e-1
    adaptive: bool = True
    adaptive_window: int = 10
    max_solve_retries: int = 10
    adaptive_time_step_multiplier: float = 0.25
    output_file: Union[str, None] = None
    terminal_psi: Union[float, complex, None] = 0.0
    gpu: bool = False
    sparse_solver: Union[SparseSolver, str] = SparseSolver.SUPERLU
    pause_on_interrupt: bool = True
    save_every: int = 100
    progress_interval: int = 0
    monitor: bool = False
    monitor_update_interval: float = 1.0
    field_units: str = "mT"
    current_units: str = "uA"
    include_screening: bool = False
    max_iterations_per_step: int = 1000
    screening_tolerance: float = 1e-3
    screening_step_size: float = 0.1
    screening_step_drag: float = 0.5
    fused_kernels: bool = True
    implicit_laplacian: bool = False
    implicit_rtol: float = 1e-10
    implicit_maxiter: int = 1000
    implicit_solver: str = "bicgstab"
    screening_method: str = "fft"
    screening_fft_spacing: float = 0.35
    screening_fft_order: int = 8
    screening_fft_radius: int = 10

    def validate(self) -> None:
        if self.dt_init > self.dt_max:
            raise SolverOptionsError("dt_init must be less than or equal to dt_max.")

        if self.terminal_psi is not None and not (0 <= abs(self.terminal_psi) <= 1):
            raise SolverOptionsError(
                "terminal_psi must be None or have absolute value in [0, 1]"
                f" (got {self.terminal_psi})."
            )

        if not (0 < self.adaptive_time_step_multiplier < 1):
            raise SolverOptionsError(
                "adaptive_time_step_multiplier must be in (0, 1)"
                f" (got {self.adaptive_time_step_multiplier})."
            )

        if not (0 < self.screening_step_drag <= 1):
            raise SolverOptionsError(
                "screening_step_drag must be in (0, 1]"
                f" (got {self.screening_step_drag})."
            )

        if self.screening_step_size <= 0:
            raise SolverOptionsError(
                "screening_step_size must be in > 0"
                f" (got {self.screening_step_size})."
            )

        if self.screening_tolerance <= 0:
            raise SolverOptionsError(
                "screening_tolerance must be in > 0"
                f" (got {self.screening_tolerance})."
            )

        if self.implicit_laplacian and (self.gpu or not self.fused_kernels):
            raise SolverOptionsError(
                "implicit_laplacian requires fused_kernels=True and gpu=False."
            )
        if self.implicit_rtol <= 0:
            raise SolverOptionsError(
                f"implicit_rtol must be > 0 (got {self.implicit_rtol})."
            )
        if self.implicit_solver not in ("bicgstab", "cg"):
            raise SolverOptionsError(
                "implicit_solver must be 'bicgstab' or 'cg'"
                f" (got {self.implicit_solver!r})."
            )
        if self.implicit_maxiter < 1:
            raise SolverOptionsError(
                f"implicit_maxiter must be >= 1 (got {self.implicit_maxiter})."
            )

        if self.screening_method not in ("direct", "fft"):
            raise SolverOptionsError(
                "screening_method must be 'direct' or 'fft'"
                f" (got {self.screening_method!r})."
            )
        if self.screening_fft_spacing <= 0:
            raise SolverOptionsError(
                f"screening_fft_spacing must be > 0 (got {self.screening_fft_spacing})."
            )
        if self.screening_fft_order < 2:
            raise SolverOptionsError(
                f"screening_fft_order must be >= 2 (got {self.screening_fft_order})."
            )
        if self.screening_fft_radius < self.screening_fft_order:
            raise SolverOptionsError(
                "screening_fft_radius must be >= screening_fft_order"
                f" (got {self.screening_fft_radius} < {self.screening_fft_order})."
            )

        if self.gpu:
            try:
                import cupy  # type: ignore # noqa: F401
            except ImportError:
                raise SolverOptionsError(
                    "GPU option requires a GPU and the CuPy Python package."
                )

        solver = self.sparse_solver
        if isinstance(solver, str):
            try:
                solver = SparseSolver[solver.upper()]
            except KeyError:
                valid_solvers = list(SparseSolver.__members__.keys())
                if solver not in valid_solvers:
                    raise SolverOptionsError(
                        f"sparse solver must be one of {valid_solvers!r}, got {solver}."
                    )
            self.sparse_solver = solver

        if self.sparse_solver is SparseSolver.UMFPACK:
            try:
                from scikits import umfpack  # type: ignore # noqa: F401
            except ImportError:
                raise SolverOptionsError(
                    "SparseSolver.UMFPACK requires suitesparse and the"
                    " scikit-umfpack Python package."
                )
        if self.sparse_solver in (SparseSolver.PARDISO, SparseSolver.PARDISO_SYM):
            try:
                import pypardiso  # type: ignore # noqa: F401
            except ImportError:
                raise SolverOptionsError(
                    "SparseSolver.PARDISO requires an Intel CPU"
                    " and the pypardiso Python package."
                )
        if self.sparse_solver is SparseSolver.CHOLMOD:
            try:
                from sksparse.cholmod import cho_factor  # type: ignore # noqa: F401
            except ImportError:
                raise SolverOptionsError(
                    "SparseSolver.CHOLMOD requires scikit-sparse >= 0.5."
                )
        if self.sparse_solver is SparseSolver.CUPY:
            if not self.gpu:
                raise SolverOptionsError(
                    "SparseSolver.CUPY requires SolverOptions.gpu = True,"
                    " and therefore requires a GPU and the CuPy Python package."
                )
        if self.sparse_solver is SparseSolver.CUDSS and not self.gpu:
            raise SolverOptionsError(
                "SparseSolver.CUDSS requires SolverOptions.gpu = True."
            )
