import inspect
import itertools
import logging
import math
import numbers
import os
import time
from datetime import datetime
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp

try:
    import cupy  # type: ignore
except ImportError:
    cupy = None

try:
    import pypardiso  # type: ignore
except ImportError:
    pypardiso = None

from ..device.device import Device, TerminalInfo
from ..finite_volume.operators import MeshOperators
from ..parameter import Parameter
from ..solution.solution import Solution
from ..sources.constant import ConstantField
from . import cupy_kernels, kernels
from .options import SolverOptions, SolverOptionsError, SparseSolver
from .runner import DataHandler, Runner, RunningState
from .screening import (
    CupyFFTInducedVectorPotential,
    FFTInducedVectorPotential,
    get_A_induced_cupy,
    get_A_induced_numba,
)

logger = logging.getLogger("solver")


def validate_terminal_currents(
    terminal_currents: Union[Callable, Dict[str, float]],
    terminal_info: Sequence[TerminalInfo],
    solver_options: SolverOptions,
    num_evals: int = 100,
) -> None:
    """Ensure that the terminal currents satisfy current conservation."""

    def check_total_current(currents: Dict[str, float]):
        names = set([t.name for t in terminal_info])
        if unknown := set(currents).difference(names):
            raise ValueError(
                f"Unknown terminal(s) in terminal currents: {list(unknown)}."
            )
        total_current = sum(currents.values())
        if total_current:
            raise ValueError(
                f"The sum of all terminal currents must be 0 (got {total_current:.2e})."
            )

    if callable(terminal_currents):
        times = np.random.default_rng().random(num_evals) * solver_options.solve_time
        for t in times:
            check_total_current(terminal_currents(t))
    else:
        check_total_current(terminal_currents)


class SolverResult(NamedTuple):
    """A container for the results of a single solve step.

    dt: The time step size used for the solve step
    psi: The order parameter
    mu: The scalar potential
    supercurrent: The supercurrent density
    normal_current: The normal current density
    A_induced: The induced vector potential
    A_applied: The applied vector potential. This will be ``None`` in the case of
        a time-independent vector potential.
    epsilon: The disorder parameter, ``epsilon``. This will be ``None`` in the case of
        a time-independent ``epsilon``.
    """

    dt: float
    psi: np.ndarray
    mu: np.ndarray
    supercurrent: np.ndarray
    normal_current: np.ndarray
    A_induced: np.ndarray
    A_applied: Optional[np.ndarray] = None
    epsilon: Optional[np.ndarray] = None


class TDGLSolver:
    """Solver for a TDGL model.

    An instance of :class:`tdgl.TDGLSolver` is created and executed
    by calling :func:`tdgl.solve`.

    Args:
        device: The :class:`tdgl.Device` to solve.
        options: An instance :class:`tdgl.SolverOptions` specifying the solver
            parameters.
        applied_vector_potential: A function or :class:`tdgl.Parameter` that computes
            the applied vector potential as a function of position ``(x, y, z)``,
            or of position and time ``(x, y, z, *, t)``. If a float ``B`` is given,
            the applied vector potential will be that of a uniform magnetic field with
            strength ``B`` ``field_units``. If the applied vector potential is time-dependent,
            this argument must be a :class:`tdgl.Parameter`.
        terminal_currents: A dict of ``{terminal_name: current}`` or a callable with signature
            ``func(time: float) -> {terminal_name: current}``, where ``current`` is a float
            in units of ``current_units`` and ``time`` is the dimensionless time.
        disorder_epsilon: A float <= 1, or a function that returns
            :math:`\\epsilon\\leq 1` as a function of position ``r=(x, y)`` or
            position and time ``(x, y, *, t)``.
            Setting :math:`\\epsilon(\\mathbf{r}, t)=T_c/T - 1 < 1` suppresses the
            order parameter at position :math:`\\mathbf{r}=(x, y)`, which can be used
            to model inhomogeneity.
        seed_solution: A :class:`tdgl.Solution` instance to use as the initial state
            for the simulation.
    """

    def __init__(
        self,
        device: Device,
        options: SolverOptions,
        applied_vector_potential: Union[Callable, float] = 0.0,
        terminal_currents: Union[Callable, Dict[str, float], None] = None,
        disorder_epsilon: Union[Callable, float] = 1.0,
        seed_solution: Optional[Solution] = None,
    ):
        self.device = device
        self.options = options
        self.options.validate()
        self.terminal_currents = terminal_currents
        self.seed_solution = seed_solution

        if self.options.gpu:
            if cupy is None:
                raise SolverOptionsError(
                    "SolverOptions.gpu=True requires the CuPy Python package,"
                    " which is not installed. Install it with"
                    " 'pip install cupy-cuda12x' or the wheel matching your"
                    " CUDA version."
                )
            self.xp = cupy
            self.use_cupy = True
        else:
            self.xp = np
            self.use_cupy = False

        mesh = self.device.mesh
        ureg = self.device.ureg
        self.probe_points = device.probe_point_indices
        length_units = ureg(self.device.length_units)
        field_units = options.field_units
        current_units = options.current_units

        edges = mesh.edge_mesh.edges
        self.num_edges = len(edges)
        normalized_directions = mesh.edge_mesh.normalized_directions
        length_units = ureg(device.length_units)
        xi = device.coherence_length.magnitude
        self.u = device.layer.u
        self.gamma = device.layer.gamma
        K0 = device.K0
        A0 = device.A0
        Bc2 = device.Bc2

        # The vector potential is evaluated on the mesh edges,
        # where the edge coordinates are in dimensionful units.
        self.sites = xi * mesh.sites
        self.edge_centers = xi * mesh.edge_mesh.centers
        self.z0 = device.layer.z0 * np.ones(len(self.edge_centers), dtype=float)

        self.dynamic_vector_potential = (
            isinstance(applied_vector_potential, Parameter)
            and applied_vector_potential.time_dependent
        )
        if not callable(applied_vector_potential):
            applied_vector_potential = ConstantField(
                applied_vector_potential,
                field_units=field_units,
                length_units=device.length_units,
            )
        self.applied_vector_potential = applied_vector_potential
        # Evaluate the vector potential
        self.A_scale = (
            (ureg(field_units) * length_units / (Bc2 * xi * length_units))
            .to_base_units()
            .magnitude
        )
        A_kwargs = dict(t=0) if self.dynamic_vector_potential else dict()
        current_A_applied = self.applied_vector_potential(
            self.edge_centers[:, 0], self.edge_centers[:, 1], self.z0, **A_kwargs
        )
        current_A_applied = self.A_scale * np.asarray(current_A_applied)[:, :2]
        if current_A_applied.shape != self.edge_centers.shape:
            raise ValueError(
                f"Unexpected shape for vector_potential: {current_A_applied.shape}."
            )

        # Create the epsilon parameter, which sets the local critical temperature.
        if callable(disorder_epsilon):
            argspec = inspect.getfullargspec(disorder_epsilon)
            self.dynamic_epsilon = "t" in argspec.kwonlyargs
            self.vectorized_epsilon = (
                argspec.kwonlydefaults is not None
                and argspec.kwonlydefaults.get("vectorized", False)
            )
        else:
            # epsilon constant as a function of both position and time
            _disorder_epsilon = disorder_epsilon

            def disorder_epsilon(r):
                return _disorder_epsilon * np.ones(len(r), dtype=float)

            self.vectorized_epsilon = True
            self.dynamic_epsilon = False

        self.disorder_epsilon = disorder_epsilon
        kw = dict(t=0) if self.dynamic_epsilon else dict()
        if self.vectorized_epsilon:
            epsilon = disorder_epsilon(self.sites, **kw)
        else:
            epsilon = np.array([float(disorder_epsilon(r, **kw)) for r in self.sites])
        if np.any(epsilon > 1):
            raise ValueError("The disorder parameter epsilon must be <= 1")

        # Clear the Parameter caches
        if isinstance(self.applied_vector_potential, Parameter):
            self.applied_vector_potential._clear_cache()
        if isinstance(self.disorder_epsilon, Parameter):
            self.disorder_epsilon._clear_cache()

        # Find the current terminal sites.
        self.terminal_info = device.terminal_info()
        self.terminal_names = [term.name for term in self.terminal_info]
        for term_info in self.terminal_info:
            if term_info.length == 0:
                raise ValueError(
                    f"Terminal {term_info.name!r} does not contain any points"
                    " on the boundary of the mesh."
                )
        # Define the source-drain current.
        if terminal_currents and device.probe_points is None:
            logger.warning(
                "The terminal currents are non-null, but the device has no probe points."
            )
        terminal_names = [term.name for term in self.terminal_info]
        if terminal_currents is None:
            terminal_currents = {name: 0 for name in terminal_names}
        if callable(terminal_currents):
            current_func = terminal_currents
        else:
            terminal_currents = {
                name: terminal_currents.get(name, 0) for name in terminal_names
            }

            def current_func(t):
                return terminal_currents

        J_scale = 4 * ((ureg(current_units) / length_units) / K0).to_base_units()
        if not J_scale.dimensionless:
            raise ValueError(
                f"current_units must be a unit of current (got {current_units!r})."
            )
        J_scale = J_scale.magnitude
        self.current_func = lambda t: {
            key: J_scale * value for key, value in current_func(t).items()
        }
        validate_terminal_currents(self.current_func, self.terminal_info, self.options)
        terminal_indices = [t.site_indices for t in self.terminal_info]
        if terminal_indices:
            normal_boundary_index = np.concatenate(terminal_indices, dtype=np.int64)
        else:
            normal_boundary_index = np.array([], dtype=np.int64)
        # Cache the terminal current densities at each time step.
        # Only update the mu boundary conditions if the current has changed.
        self.terminal_current_densities = {name: 0 for name in self.terminal_names}
        # Constant terminal currents set the mu boundary condition once.
        self._constant_currents = not callable(terminal_currents)
        self._mu_boundary_current = False

        # Construct finite-volume operators
        terminal_psi = options.terminal_psi
        logger.info("Constructing finite volume operators.")
        operators = MeshOperators(
            mesh,
            options.sparse_solver,
            use_cupy=self.use_cupy,
            fixed_sites=normal_boundary_index,
            fix_psi=(terminal_psi is not None),
        )
        operators.build_operators()
        operators.set_link_exponents(current_A_applied)
        self.operators = operators
        self._mu_boundary_term = None

        if options.sparse_solver in (SparseSolver.PARDISO, SparseSolver.PARDISO_SYM):
            # Guaranteed by MeshOperators.build_operators() for the PARDISO solver.
            assert self.operators.mu_laplacian_lu is None
            if pypardiso is None:
                raise SolverOptionsError(
                    "SparseSolver.PARDISO requires the pypardiso Python package,"
                    " which is not installed. Install it with 'pip install pypardiso'."
                )

        self.fused = bool(options.fused_kernels) and not self.use_cupy
        self.implicit = bool(options.implicit_laplacian) and self.fused
        self.gpu_fused = bool(options.fused_kernels) and self.use_cupy
        # max |d|psi|^2| of the last accepted fused GPU step, read back with its retry flag
        self._gpu_d_psi_sq: Optional[float] = None
        self._gpu_edges0 = None
        if self.gpu_fused:
            self._gpu_edges0 = cupy.asarray(mesh.edge_mesh.edges[:, 0])
        self.fixed_mask = np.zeros(len(mesh.sites), dtype=np.bool_)
        if terminal_psi is not None:
            self.fixed_mask[normal_boundary_index] = True
        self.implicit_iterations = 0
        self._implicit_work = None
        self._epsilon_key = None
        self._epsilon_sites = None
        # max |d|psi|^2| of the last explicit fused step, from psi_step
        self._d_psi_sq = np.full(1, np.nan)
        self._old_sq_buffer = None
        self._edges0 = np.ascontiguousarray(mesh.edge_mesh.edges[:, 0])
        self._no_dA_dt = np.empty(0, dtype=float)
        # (dt, psi_star - psi) of the last accepted implicit step, for the CG initial guess
        self._implicit_last = None

        # Initialize the order parameter and electric potential
        psi_init = np.ones(len(mesh.sites), dtype=np.complex128)
        if terminal_psi is not None:
            psi_init[normal_boundary_index] = terminal_psi
        mu_init = np.zeros(len(mesh.sites))
        mu_boundary = np.zeros_like(mesh.edge_mesh.boundary_edge_indices, dtype=float)

        if self.use_cupy:
            epsilon = cupy.asarray(epsilon)
            mu_boundary = cupy.asarray(mu_boundary)
            normalized_directions = cupy.asarray(normalized_directions)
            current_A_applied = cupy.asarray(current_A_applied)

        self.psi_init = psi_init
        self.mu_init = mu_init
        self.epsilon = epsilon
        self.mu_boundary = mu_boundary
        self.normalized_directions = normalized_directions
        self.current_A_applied = current_A_applied

        self.new_A_induced = None
        self.areas = None
        self._fft = None
        if options.include_screening:
            A_scale = (ureg("mu_0") / (4 * np.pi) * K0 / A0).to(1 / length_units)
            self.new_A_induced = np.empty((self.num_edges, 2), dtype=float)
            self.areas = A_scale.magnitude * mesh.areas * xi**2
            if options.screening_method == "fft":
                t0 = time.perf_counter()
                self._fft = FFTInducedVectorPotential(
                    self.sites,
                    self.edge_centers,
                    spacing=options.screening_fft_spacing
                    * xi
                    * np.sqrt(np.mean(mesh.areas)),
                    order=options.screening_fft_order,
                    radius=options.screening_fft_radius,
                )
                logger.info(
                    f"FFT screening setup took {time.perf_counter() - t0:.2f} s:"
                    f" grid {self._fft.grid_shape}, padded {self._fft.padded_shape},"
                    f" {self._fft.near_field_nnz / self.num_edges:.1f} near-field"
                    f" pairs per edge, {self._fft.stored_bytes / 2**20:.1f} MiB stored."
                )
                if self.use_cupy:
                    self._fft = CupyFFTInducedVectorPotential(self._fft)
                    logger.info(
                        "FFT screening runs on the GPU:"
                        f" {self._fft.stored_bytes / 2**20:.1f} MiB on the device."
                    )
            if self.use_cupy:
                self.areas = cupy.asarray(self.areas)
                self.edge_centers = cupy.asarray(self.edge_centers)
                self.sites = cupy.asarray(self.sites)
                self.new_A_induced = cupy.asarray(self.new_A_induced)
                # Mesh.get_quantity_on_site copies these to the device on every call.
                edge_mesh = mesh.edge_mesh
                self._site_vertices = cupy.asarray(
                    np.concatenate([edge_mesh.edges[:, 0], edge_mesh.edges[:, 1]])
                )
                self._site_counts = cupy.bincount(self._site_vertices)
                self._edge_directions = cupy.asarray(edge_mesh.normalized_directions)

        # Running list of the max abs change in |psi|^2 between subsequent solve steps.
        # This list is used to calculate the adaptive time step.
        self.d_psi_sq_vals = []
        self.tentative_dt = options.dt_init
        self.dt_max = options.dt_max if options.adaptive else options.dt_init

        if options.monitor:
            os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    def update_mu_boundary(self, time: float) -> None:
        """Computes the terminal current density for a given time step and
        updates the scalar potential boundary conditions accordingly.

        Args:
            time: The current value of the dimensionless time.
        """
        # Compute the current density for this step
        # and update the current boundary conditions.
        currents = self.current_func(time)
        terminal_current_densities = self.terminal_current_densities
        for terminal in self.terminal_info:
            current_density = (-1 / terminal.length) * sum(
                currents.get(name, 0)
                for name in self.terminal_names
                if name != terminal.name
            )
            # Only update mu_boundary if the terminal current has changed
            if current_density != terminal_current_densities[terminal.name]:
                terminal_current_densities[terminal.name] = current_density
                self.mu_boundary[terminal.boundary_edge_indices] = current_density
                self._mu_boundary_term = None

    def update_applied_vector_potential(self, time: float) -> np.ndarray:
        """Evaluates the time-dependent vector potential.

        Args:
            time: The current value of the dimensionless time.

        Returns:
            The new value of the applied vector potential.
        """
        A_applied = self.applied_vector_potential(
            self.edge_centers[:, 0], self.edge_centers[:, 1], self.z0, t=time
        )
        A_applied = self.A_scale * A_applied[:, :2]
        if self.use_cupy:
            A_applied = cupy.asarray(A_applied)
        return A_applied

    def update_epsilon(self, time: float) -> np.ndarray:
        """Evaluates the time-dependent disorder parameter :math:`\\epsilon`.

        Args:
            time: The current value of the dimensionless time.

        Returns:
            The new value of :math:`\\epsilon`
        """
        if self.vectorized_epsilon:
            epsilon = self.disorder_epsilon(self.sites, t=time)
        else:
            epsilon = np.array(
                [float(self.disorder_epsilon(r, t=time)) for r in self.sites]
            )
        if self.use_cupy:
            epsilon = cupy.asarray(epsilon)
        return epsilon

    @staticmethod
    def solve_for_psi_squared(
        *,
        psi: np.ndarray,
        abs_sq_psi: np.ndarray,
        mu: np.ndarray,
        epsilon: np.ndarray,
        gamma: float,
        u: float,
        dt: float,
        psi_laplacian: sp.spmatrix,
    ) -> Union[Tuple[np.ndarray, np.ndarray], None]:
        """Solves for :math:`\\psi^{n+1}` and :math:`|\\psi^{n+1}|^2` given
        :math:`\\psi^n` and :math:`\\mu^n`.

        Args:
            psi: The current value of the order parameter, :math:`\\psi^n`
            abs_sq_psi: The current value of the superfluid density, :math:`|\\psi^n|^2`
            mu: The current value of the electric potential, :math:`\\mu^n`
            epsilon: The disorder parameter, :math:`\\epsilon`
            gamma: The inelastic scattering parameter, :math:`\\gamma`.
            u: The ratio of relaxation times for the order parameter, :math:`u`
            dt: The time step
            psi_laplacian: The covariant Laplacian for the order parameter

        Returns:
            ``None`` if the calculation failed to converge, otherwise the new order
            parameter :math:`\\psi^{n+1}` and superfluid density :math:`|\\psi^{n+1}|^2`.
        """
        if isinstance(psi, np.ndarray):
            xp = np
        elif cupy is not None and isinstance(psi, cupy.ndarray):
            xp = cupy
        else:
            raise TypeError(
                f"psi must be a numpy or cupy array (got {type(psi).__name__})."
            )
        U = xp.exp(-1j * mu * dt)
        z = U * gamma**2 / 2 * psi
        with np.errstate(all="raise"):
            try:
                w = z * abs_sq_psi + U * (
                    psi
                    + (dt / u)
                    * xp.sqrt(1 + gamma**2 * abs_sq_psi)
                    * ((epsilon - abs_sq_psi) * psi + psi_laplacian @ psi)
                )
                c = w.real * z.real + w.imag * z.imag
                two_c_1 = 2 * c + 1
                w2 = xp.absolute(w) ** 2
                discriminant = two_c_1**2 - 4 * xp.absolute(z) ** 2 * w2
            except Exception:
                logger.warning("Unable to solve for |psi|^2.", exc_info=True)
                return None
        if xp.any(discriminant < 0):
            return None
        new_sq_psi = (2 * w2) / (two_c_1 + xp.sqrt(discriminant))
        psi = w - z * new_sq_psi
        return psi, new_sq_psi

    def adaptive_euler_step(
        self,
        step: int,
        psi: np.ndarray,
        abs_sq_psi: np.ndarray,
        mu: np.ndarray,
        epsilon: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Updates the order parameter and time step in an adaptive Euler step.

        Args:
            step: The solve step index, :math:`n`
            psi: The current value of the order parameter, :math:`\\psi^n`
            abs_sq_psi: The current value of the superfluid density, :math:`|\\psi^n|^2`
            mu: The current value of the electric potential, :math:`\\mu^n`
            epsilon: The disorder parameter :math:`\\epsilon^n`
            dt: The tentative time step, which will be updated

        Returns:
            :math:`\\psi^{n+1}`, :math:`|\\psi^{n+1}|^2`, and :math:`\\Delta t^{n}`.
        """
        options = self.options
        if self.fused:
            return self._fused_euler_step(step, psi, abs_sq_psi, mu, epsilon, dt)
        if self.gpu_fused:
            return self._gpu_fused_euler_step(step, psi, abs_sq_psi, mu, epsilon, dt)
        kwargs = dict(
            psi=psi,
            abs_sq_psi=abs_sq_psi,
            mu=mu,
            epsilon=epsilon,
            gamma=self.gamma,
            u=self.u,
            dt=dt,
            psi_laplacian=self.operators.psi_laplacian,
        )
        result = self.solve_for_psi_squared(**kwargs)
        for retries in itertools.count():
            if result is not None:
                break  # First evaluation of |psi|^2 was successful.
            if not options.adaptive or retries > options.max_solve_retries:
                raise RuntimeError(
                    f"Solver failed to converge in {options.max_solve_retries}"
                    f" retries at step {step} with dt = {dt:.2e}."
                    f" Try using a smaller dt_init."
                )
            kwargs["dt"] = dt = dt * options.adaptive_time_step_multiplier
            result = self.solve_for_psi_squared(**kwargs)
        psi, new_sq_psi = result
        return psi, new_sq_psi, dt

    def _fused_euler_step(
        self,
        step: int,
        psi: np.ndarray,
        abs_sq_psi: np.ndarray,
        mu: np.ndarray,
        epsilon: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """:meth:`adaptive_euler_step` through :func:`kernels.psi_step`."""
        options = self.options
        lap = self.operators.psi_laplacian_csr()
        if epsilon is not self._epsilon_key:
            self._epsilon_key = epsilon
            self._epsilon_sites = np.broadcast_to(
                np.asarray(epsilon, dtype=float), psi.shape
            )
        epsilon = self._epsilon_sites
        new_psi = np.empty_like(psi)
        new_sq = np.empty(psi.shape, dtype=float)
        use_cg = self.implicit and options.implicit_solver == "cg"
        accepted = {}

        def attempt(dt):
            if not self.implicit:
                return kernels.psi_step(
                    psi,
                    abs_sq_psi,
                    mu,
                    epsilon,
                    float(self.gamma),
                    float(self.u),
                    float(dt),
                    lap.indptr,
                    lap.indices,
                    lap.data,
                    new_psi,
                    new_sq,
                    self._d_psi_sq,
                )
            a = dt / self.u
            s = np.sqrt(1 + self.gamma**2 * abs_sq_psi)
            rhs = psi + a * s * (epsilon - abs_sq_psi) * psi
            # Fixed sites are Dirichlet rows in the implicit solve, so hold them at psi.
            rhs[self.fixed_mask] = psi[self.fixed_mask]
            guess = psi
            rtol = float(options.implicit_rtol)
            maxiter = int(options.implicit_maxiter)
            its = -1
            if use_cg:
                if self._implicit_last is not None:
                    # The increment psi_star - psi scales with dt and changes slowly between steps.
                    last_dt, last_incr = self._implicit_last
                    guess = psi + (dt / last_dt) * last_incr
                    guess[self.fixed_mask] = psi[self.fixed_mask]
                psi_star, its, res = kernels.implicit_laplacian_cg(
                    rhs,
                    guess,
                    a,
                    s,
                    self.operators.areas,
                    self.fixed_mask,
                    lap.indptr,
                    lap.indices,
                    lap.data,
                    rtol,
                    maxiter,
                )
                if res > rtol:
                    its = -1
            if its < 0:
                if self._implicit_work is None:
                    self._implicit_work = np.empty(
                        (kernels.IMPLICIT_WORK_ROWS, len(psi)), dtype=np.complex128
                    )
                psi_star = guess.copy()
                its, res = kernels.implicit_laplacian_solve_into(
                    rhs,
                    psi_star,
                    a,
                    s,
                    self.fixed_mask,
                    lap.indptr,
                    lap.indices,
                    lap.data,
                    rtol,
                    maxiter,
                    self._implicit_work,
                )
            self.implicit_iterations = its
            if its < 0 or res > options.implicit_rtol:
                return False
            accepted["step"] = (dt, psi_star)
            return kernels.psi_finish(
                psi,
                abs_sq_psi,
                mu,
                epsilon,
                float(self.gamma),
                float(self.u),
                float(dt),
                psi_star,
                self.fixed_mask,
                lap.indptr,
                lap.indices,
                lap.data,
                new_psi,
                new_sq,
            )

        ok = attempt(dt)
        for retries in itertools.count():
            if ok:
                break
            if not options.adaptive or retries > options.max_solve_retries:
                raise RuntimeError(
                    f"Solver failed to converge in {options.max_solve_retries}"
                    f" retries at step {step} with dt = {dt:.2e}."
                    f" Try using a smaller dt_init."
                )
            dt = dt * options.adaptive_time_step_multiplier
            ok = attempt(dt)
        if use_cg:
            last_dt, psi_star = accepted["step"]
            self._implicit_last = (last_dt, psi_star - psi)
        return new_psi, new_sq, dt

    def _gpu_fused_euler_step(
        self,
        step: int,
        psi: np.ndarray,
        abs_sq_psi: np.ndarray,
        mu: np.ndarray,
        epsilon: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """:meth:`adaptive_euler_step` on the GPU through :func:`cupy_kernels.psi_step`.

        Each attempt reads back one number, the largest change in :math:`|\\psi|^2`, which is infinite when the
        update failed. The unfused path reads back two. This read cannot be deferred, since the
        runner needs ``dt`` on the host every step to advance the time and to decide when to stop.
        """
        options = self.options
        lap = self.operators.psi_laplacian @ psi
        epsilon = cupy.broadcast_to(cupy.asarray(epsilon, dtype=float), psi.shape)
        new_psi = cupy.empty_like(psi)
        new_sq = cupy.empty(psi.shape, dtype=float)
        d_sq = cupy.empty(psi.shape, dtype=float)
        kernel = cupy_kernels.psi_step()

        def attempt(dt):
            kernel(
                psi,
                abs_sq_psi,
                mu,
                epsilon,
                lap,
                float(self.gamma),
                float(self.u),
                float(dt),
                new_psi,
                new_sq,
                d_sq,
            )
            d_max = float(d_sq.max())
            return d_max if math.isfinite(d_max) else None

        d_max = attempt(dt)
        for retries in itertools.count():
            if d_max is not None:
                break
            if not options.adaptive or retries > options.max_solve_retries:
                raise RuntimeError(
                    f"Solver failed to converge in {options.max_solve_retries}"
                    f" retries at step {step} with dt = {dt:.2e}."
                    f" Try using a smaller dt_init."
                )
            dt = dt * options.adaptive_time_step_multiplier
            d_max = attempt(dt)
        self._gpu_d_psi_sq = d_max
        return new_psi, new_sq, dt

    def solve_for_observables(
        self, psi: np.ndarray, dA_dt: Union[float, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solves for the scalar potential :math:`\\mu`, the supercurrent density
        :math:`\\mathbf{J}_s`, and the normal current density :math:`\\mathbf{J}_n`.

        Args:
            psi: The order parameter.
            dA_dt: The time-derivative of the vector potential.

        Returns:
            :math:`\\mu`, :math:`\\mathbf{J}_s`, and :math:`\\mathbf{J}_n`
        """
        use_cupy = self.use_cupy
        options = self.options
        use_cupy_solver = options.sparse_solver in (
            SparseSolver.CUPY,
            SparseSolver.CUDSS,
        )
        operators = self.operators
        # Compute the supercurrent, scalar potential, and normal current
        if self._mu_boundary_term is None:
            self._mu_boundary_term = operators.mu_boundary_laplacian @ self.mu_boundary
        if self.fused:
            return self._fused_observables(psi, dA_dt)
        if self.gpu_fused:
            supercurrent = cupy_kernels.supercurrent()(
                psi, self._gpu_edges0, operators.psi_gradient @ psi
            )
        else:
            supercurrent = operators.get_supercurrent(psi)
        rhs = (operators.divergence @ (supercurrent - dA_dt)) - self._mu_boundary_term
        if use_cupy and not use_cupy_solver:
            rhs = cupy.asnumpy(rhs)
        mu = operators.mu_solve(rhs)
        if use_cupy and not use_cupy_solver:
            mu = cupy.asarray(mu)
        normal_current = -(operators.mu_gradient @ mu) - dA_dt
        return mu, supercurrent, normal_current

    def _fused_observables(
        self, psi: np.ndarray, dA_dt: Union[float, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`solve_for_observables` through the fused numba kernels."""
        operators = self.operators
        if np.ndim(dA_dt) == 0 and dA_dt == 0:
            dA_dt = self._no_dA_dt
        else:
            dA_dt = np.broadcast_to(np.asarray(dA_dt, dtype=float), (self.num_edges,))
            dA_dt = np.ascontiguousarray(dA_dt)
        grad = operators.psi_gradient
        div = operators.divergence
        supercurrent = np.empty(self.num_edges, dtype=float)
        rhs = np.empty(len(psi), dtype=float)
        kernels.supercurrent_and_mu_rhs(
            psi,
            self._edges0,
            grad.indptr,
            grad.indices,
            grad.data,
            div.indptr,
            div.indices,
            div.data,
            dA_dt,
            self._mu_boundary_term,
            supercurrent,
            rhs,
        )
        mu = operators.mu_solve(rhs)
        mu_grad = operators.mu_gradient
        normal_current = np.empty(self.num_edges, dtype=float)
        kernels.normal_current(
            mu,
            mu_grad.indptr,
            mu_grad.indices,
            mu_grad.data,
            dA_dt,
            normal_current,
        )
        return mu, supercurrent, normal_current

    def _current_density_on_sites_gpu(self, current_density):
        """Mesh.get_quantity_on_site with the mesh arrays kept on the device."""
        vertices = self._site_vertices
        flux_x = current_density * self._edge_directions[:, 0]
        flux_y = current_density * self._edge_directions[:, 1]
        x_values = cupy.concatenate([flux_x, flux_x])
        y_values = cupy.concatenate([flux_y, flux_y])
        x_group_values = cupy.bincount(vertices, weights=x_values) / self._site_counts
        y_group_values = cupy.bincount(vertices, weights=y_values) / self._site_counts
        return cupy.array([x_group_values, y_group_values]).T / 2

    def get_induced_vector_potential(
        self,
        current_density: np.ndarray,
        A_induced_vals: List[np.ndarray],
        velocity: List[np.ndarray],
    ) -> Tuple[np.ndarray, float]:
        """Computes a new value of the induced vector potential based on Polyak's method.

        Args:
            current_density: The total current density :math:`\\mathbf{J}_s + \\mathbf{J}_n`
            A_induced_vals: A running list of the induced vector potential for previous
                iterations of Polyak's method.
            velocity: A running list of the "velocities" for previous iterations of
                Polyak's method.

        Returns:
            A new value for the induced vector potential, and the relative error in the
            induced vector potential between this iteration of Polyak's method and the
            previous iteration.
        """
        xp = self.xp
        use_cupy = self.use_cupy
        options = self.options
        mesh = self.device.mesh
        alpha = options.screening_step_size
        beta = options.screening_step_drag
        # Evaluate the induced vector potential.
        if use_cupy:
            J_site = self._current_density_on_sites_gpu(current_density)
        else:
            J_site = mesh.get_quantity_on_site(current_density)
        areas = self.areas
        sites = self.sites
        edge_centers = self.edge_centers
        if self._fft is not None:
            self._fft(J_site, areas, self.new_A_induced)
        elif use_cupy:
            threads_per_block = 512
            num_blocks = math.ceil(self.num_edges / threads_per_block)
            get_A_induced_cupy(
                (num_blocks,),
                (threads_per_block, 2),
                (J_site, areas, sites, edge_centers, self.new_A_induced),
            )
        else:
            get_A_induced_numba(J_site, areas, sites, edge_centers, self.new_A_induced)
        new_A_induced = self.new_A_induced
        # Update induced vector potential using Polyak's method
        A_induced = A_induced_vals[-1]
        dA = new_A_induced - A_induced
        velocity.append((1 - beta) * velocity[-1] + alpha * dA)
        A_induced = A_induced + velocity[-1]
        A_induced_vals.append(A_induced)
        if len(A_induced_vals) > 1:
            numerator = xp.linalg.norm(dA, axis=1)
            denominator = xp.linalg.norm(A_induced, axis=1)
            # Avoid division by zero in the case of zero A_induced
            denominator = xp.maximum(denominator, 1e-20, out=denominator)
            screening_error = float(xp.max(numerator / denominator))
            del velocity[:-2]
            del A_induced_vals[:-2]
        return A_induced, screening_error

    def update(
        self,
        state: Dict[str, numbers.Real],
        running_state: RunningState,
        dt: float,
        *,
        psi: np.ndarray,
        mu: np.ndarray,
        supercurrent: np.ndarray,
        normal_current: np.ndarray,
        induced_vector_potential: np.ndarray,
        applied_vector_potential: Optional[np.ndarray] = None,
        epsilon: Optional[np.ndarray] = None,
    ) -> SolverResult:
        """This method is called at each time step to update the state of the system.

        Args:
            state: The solver state, i.e., the solve step, time, and time step
            running_state: A container for scalar data that is saved at each time step
            dt: The time step for the previous solve step
            psi: The order parameter
            mu: The scalar potential
            supercurrent: The supercurrent density
            normal_current: The normal current density
            induced_vector_potential: The induced vector potential
            applied_vector_potential: The applied vector potential. This will be ``None``
                in the case of a time-independent vector potential.
            epsilon: The disorder parameter ``epsilon``. This will be ``None``
                in the case of a time-independent ``epsilon``.

        Returns:
            A :class:`tdgl.SolverResult` instance for the solve step.
        """
        xp = self.xp
        options = self.options
        operators = self.operators

        step = state["step"]
        time = state["time"]
        A_induced = induced_vector_potential
        prev_A_applied = A_applied = applied_vector_potential

        # Update the scalar potential boundary conditions.
        if not self._mu_boundary_current:
            self.update_mu_boundary(time)
            self._mu_boundary_current = self._constant_currents

        # Update the applied vector potential.
        dA_dt = 0.0
        current_A_applied = self.current_A_applied
        if self.dynamic_vector_potential:
            current_A_applied = self.update_applied_vector_potential(time)
            dA_dt = xp.einsum(
                "ij, ij -> i",
                (current_A_applied - prev_A_applied) / dt,
                self.normalized_directions,
            )
            if not xp.allclose(current_A_applied, self.current_A_applied):
                # Update the link exponents only if the applied vector potential
                # has actually changed.
                operators.set_link_exponents(current_A_applied)
        else:
            assert A_applied is None
            prev_A_applied = A_applied = current_A_applied
        self.current_A_applied = current_A_applied

        # Update the value of epsilon
        if self.dynamic_epsilon:
            self.epsilon = self.update_epsilon(time)

        epsilon = self.epsilon
        if self.fused:
            # Same values as np.absolute(psi) ** 2, without the temporaries.
            if self._old_sq_buffer is None or self._old_sq_buffer.shape != psi.shape:
                self._old_sq_buffer = np.empty(psi.shape, dtype=float)
            old_sq_psi = np.absolute(psi, out=self._old_sq_buffer)
            np.multiply(old_sq_psi, old_sq_psi, out=old_sq_psi)
        else:
            old_sq_psi = xp.absolute(psi) ** 2
        screening_error = np.inf
        A_induced_vals = [A_induced]
        velocity = [0.0]  # Velocity for Polyak's method
        old_psi = psi
        old_mu = mu
        # This loop runs only once if options.include_screening is False
        for screening_iteration in itertools.count():
            if screening_error < options.screening_tolerance:
                break
            if screening_iteration > options.max_iterations_per_step:
                raise RuntimeError(
                    f"Screening calculation failed to converge at step {step} after"
                    f" {options.max_iterations_per_step} iterations. Relative error in"
                    f" induced vector potential: {screening_error:.2e}"
                    f" (tolerance: {options.screening_tolerance:.2e})."
                )

            # Adjust the time step and calculate the new the order parameter
            if screening_iteration == 0:
                # Find a new time step only for the first screening iteration.
                old_dt = self.tentative_dt

            if options.include_screening:
                # Update the link variables in the covariant Laplacian and gradient
                # for psi based on the induced vector potential from the previous iteration.
                operators.set_link_exponents(current_A_applied + A_induced)

            # Update the order parameter using an adaptive time step
            psi, abs_sq_psi, dt = self.adaptive_euler_step(
                step, old_psi, old_sq_psi, old_mu, epsilon, old_dt
            )
            # Update the scalar potential, supercurrent density, and normal current density
            mu, supercurrent, normal_current = self.solve_for_observables(psi, dA_dt)

            if options.include_screening:
                # Evaluate the induced vector potential
                A_induced, screening_error = self.get_induced_vector_potential(
                    supercurrent + normal_current, A_induced_vals, velocity
                )
            else:
                break

        running_state.append("dt", dt)
        if self.probe_points is not None:
            # Update the voltage and phase difference
            running_state.append("mu", mu[self.probe_points])
            running_state.append("theta", xp.angle(psi[self.probe_points]))
        if options.include_screening:
            running_state.append("screening_iterations", screening_iteration)
        if self.implicit:
            running_state.append("implicit_iterations", self.implicit_iterations)

        if options.adaptive:
            # Compute the max abs change in |psi|^2, averaged over the adaptive window,
            # and use it to select a new time step.
            if self.gpu_fused:
                d_psi_sq = self._gpu_d_psi_sq
            elif self.fused and not self.implicit:
                d_psi_sq = float(self._d_psi_sq[0])
            else:
                d_psi_sq = float(xp.absolute(abs_sq_psi - old_sq_psi).max())
            self.d_psi_sq_vals.append(d_psi_sq)
            window = options.adaptive_window
            if step > window:
                new_dt = options.dt_init / max(
                    1e-10, np.mean(self.d_psi_sq_vals[-window:])
                )
                # min/max is np.clip for a scalar, NaN included, without its overhead.
                self.tentative_dt = min(max(0.5 * (new_dt + dt), 0), self.dt_max)

        results = [dt, psi, mu, supercurrent, normal_current, A_induced]
        if self.dynamic_vector_potential:
            results.append(current_A_applied)
        if self.dynamic_epsilon:
            results.append(epsilon)
        return SolverResult(*results)

    def solve(self) -> Optional[Solution]:
        """Runs the solver.

        Returns:
            A :class:`tdgl.Solution` instance. Returns ``None`` if the simulation was
            cancelled during the thermalization stage.
        """
        start_time = datetime.now()
        options = self.options
        options.validate()
        output_file = options.output_file
        seed_solution = self.seed_solution
        num_edges = self.num_edges
        probe_points = self.probe_points

        # Set the initial conditions.
        if self.seed_solution is None:
            parameters = {
                "psi": self.psi_init,
                "mu": self.mu_init,
                "supercurrent": np.zeros(num_edges),
                "normal_current": np.zeros(num_edges),
                "induced_vector_potential": np.zeros((num_edges, 2)),
            }
        else:
            if self.seed_solution.device != self.device:
                raise ValueError(
                    "The seed_solution.device must be equal to the device being simulated."
                )
            seed_data = seed_solution.tdgl_data
            parameters = {
                "psi": seed_data.psi,
                "mu": seed_data.mu,
                "supercurrent": seed_data.supercurrent,
                "normal_current": seed_data.normal_current,
                "induced_vector_potential": seed_data.induced_vector_potential,
            }

        fixed_values = []
        fixed_names = []
        if self.dynamic_vector_potential:
            parameters["applied_vector_potential"] = self.current_A_applied
        else:
            fixed_values.append(self.current_A_applied)
            fixed_names.append("applied_vector_potential")
        if self.dynamic_epsilon:
            parameters["epsilon"] = self.epsilon
        else:
            fixed_values.append(self.epsilon)
            fixed_names.append("epsilon")

        if self.use_cupy:
            # Move arrays to the GPU
            for key, val in parameters.items():
                parameters[key] = cupy.asarray(val)
            fixed_values = tuple(cupy.asarray(val) for val in fixed_values)

        running_names_and_sizes = {"dt": 1}
        if probe_points is not None:
            running_names_and_sizes["mu"] = len(probe_points)
            running_names_and_sizes["theta"] = len(probe_points)
        if options.include_screening:
            running_names_and_sizes["screening_iterations"] = 1
        if self.implicit:
            running_names_and_sizes["implicit_iterations"] = 1

        with DataHandler(output_file=output_file, logger=logger) as data_handler:
            data_handler.save_mesh(self.device.mesh)
            if data_handler.tmp_file is not None:
                self.device.to_hdf5(
                    data_handler.tmp_file.create_group("solution/device")
                )
            logger.info(
                f"Simulation started at {start_time}"
                f" using sparse solver {options.sparse_solver.value!r}"
                f" and backend {('CuPy' if self.use_cupy else 'NumPy')!r}."
            )
            runner = Runner(
                function=self.update,
                options=options,
                data_handler=data_handler,
                monitor=options.monitor,
                monitor_update_interval=options.monitor_update_interval,
                initial_values=list(parameters.values()),
                names=list(parameters),
                fixed_values=tuple(fixed_values),
                fixed_names=tuple(fixed_names),
                running_names_and_sizes=running_names_and_sizes,
                logger=logger,
            )
            data_was_generated = runner.run()
            end_time = datetime.now()
            logger.info(f"Simulation ended at {end_time}")
            logger.info(f"Simulation took {end_time - start_time}")

            # Clear the Parameter caches
            if isinstance(self.applied_vector_potential, Parameter):
                self.applied_vector_potential._clear_cache()
            if isinstance(self.disorder_epsilon, Parameter):
                self.disorder_epsilon._clear_cache()

            solution = None
            if data_was_generated:
                solution = Solution(
                    device=self.device,
                    path=data_handler.output_path,
                    options=options,
                    applied_vector_potential=self.applied_vector_potential,
                    terminal_currents=self.terminal_currents,
                    disorder_epsilon=self.disorder_epsilon,
                    total_seconds=(end_time - start_time).total_seconds(),
                )
                solution.to_hdf5()
            return solution
