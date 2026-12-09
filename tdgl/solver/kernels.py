"""Fused numba kernels for the CPU time step.

Each kernel does in one pass what the NumPy path does with several sparse products and temporaries.
They parallelize over sites or edges with ``numba.prange``, so the thread count is ``NUMBA_NUM_THREADS``.
"""

import math
import platform

import numba
import numpy as np
from numba.extending import intrinsic

# SciPy's compiled CSR matvec contracts ``sum += a * x`` to a fused multiply-add on arm64 (checked on macOS) and
# is expected not to on x86-64, which has no FMA in the wheels' baseline. The real-valued products below follow it.
_FMA = platform.machine().lower() in ("arm64", "aarch64")


@intrinsic
def _fma(typingctx, a, b, c):
    sig = numba.types.float64(
        numba.types.float64, numba.types.float64, numba.types.float64
    )

    def codegen(context, builder, signature, args):
        return builder.fma(*args)

    return sig, codegen


@numba.njit(inline="always")
def _u(i):
    # Unsigned indices skip numba's negative-index wraparound, which slows the CSR gathers.
    return np.uint64(i)


@numba.njit(inline="always")
def _madd(a, b, c):
    if _FMA:
        return _fma(a, b, c)
    return c + a * b


@numba.njit(fastmath=False, parallel=True, cache=True)
def psi_step(
    psi: np.ndarray,
    abs_sq_psi: np.ndarray,
    mu: np.ndarray,
    epsilon: np.ndarray,
    gamma: float,
    u: float,
    dt: float,
    lap_indptr: np.ndarray,
    lap_indices: np.ndarray,
    lap_data: np.ndarray,
    new_psi: np.ndarray,
    new_sq_psi: np.ndarray,
    d_max_out: np.ndarray,
) -> bool:
    """Same update as ``TDGLSolver.solve_for_psi_squared``, with the covariant Laplacian (CSR) fused in.

    Returns False where the NumPy path would return None: a negative discriminant or a non-finite value.
    ``d_max_out[0]`` gets ``max |new_sq_psi - abs_sq_psi|``, the input to the adaptive time step.
    """
    n = psi.shape[0]
    bad = 0
    d_max = 0.0
    nans = 0
    g2h = gamma * gamma / 2
    for i in numba.prange(n):
        lap = 0j
        for k in range(_u(lap_indptr[i]), _u(lap_indptr[i + 1])):
            lap += lap_data[k] * psi[_u(lap_indices[k])]
        p = psi[i]
        s = abs_sq_psi[i]
        # exp(-1j mu dt) without the complex exp: the real part of the exponent is +-0, so this is exact.
        y = (-1j * mu[i] * dt).imag
        U = complex(math.cos(y), math.sin(y))
        z = U * g2h * p
        w = z * s + U * (
            p + (dt / u) * np.sqrt(1 + gamma * gamma * s) * ((epsilon[i] - s) * p + lap)
        )
        c = w.real * z.real + w.imag * z.imag
        two_c_1 = 2 * c + 1
        w2 = w.real * w.real + w.imag * w.imag
        z2 = z.real * z.real + z.imag * z.imag
        disc = two_c_1 * two_c_1 - 4 * z2 * w2
        if not (disc >= 0) or not np.isfinite(w2):
            bad += 1
            continue
        sq = (2 * w2) / (two_c_1 + np.sqrt(disc))
        new_sq_psi[i] = sq
        new_psi[i] = w - z * sq
        d = abs(sq - s)
        if d != d:
            nans += 1
        else:
            d_max = max(d_max, d)
    d_max_out[0] = np.nan if nans else d_max
    return bad == 0


@numba.njit(fastmath=False, parallel=True, cache=True)
def supercurrent(
    psi: np.ndarray,
    edges0: np.ndarray,
    grad_indptr: np.ndarray,
    grad_indices: np.ndarray,
    grad_data: np.ndarray,
    out: np.ndarray,
) -> None:
    """``Im(conj(psi[e0]) * (psi_gradient @ psi))`` on every edge, without temporaries."""
    for e in numba.prange(out.shape[0]):
        g = 0j
        for k in range(grad_indptr[e], grad_indptr[e + 1]):
            g += grad_data[k] * psi[grad_indices[k]]
        q = psi[edges0[e]]
        out[e] = q.real * g.imag - q.imag * g.real


# Work vectors of implicit_laplacian_solve_into
IMPLICIT_WORK_ROWS = 8


@numba.njit(fastmath=False, cache=True)
def implicit_laplacian_solve(
    rhs, x0, a, s, fixed, indptr, indices, data, rtol, maxiter
):
    """Solve ``(I - a S L) x = rhs`` (identity on fixed rows) by Jacobi-preconditioned BiCGSTAB from ``x0``.

    Returns ``(x, iterations, relative residual)``; iterations is -1 on breakdown.
    """
    n = rhs.shape[0]
    x = x0.copy()
    work = np.empty((IMPLICIT_WORK_ROWS, n), dtype=np.complex128)
    its, res = implicit_laplacian_solve_into(
        rhs, x, a, s, fixed, indptr, indices, data, rtol, maxiter, work
    )
    return x, its, res


@numba.njit(fastmath=False, parallel=True, cache=True)
def implicit_laplacian_solve_into(
    rhs, x, a, s, fixed, indptr, indices, data, rtol, maxiter, work
):
    """:func:`implicit_laplacian_solve` in place: ``x`` holds the initial guess and receives the solution.

    ``work`` is a complex array of shape ``(IMPLICIT_WORK_ROWS, n)`` that callers can reuse across solves. The
    vector updates and dot products ride along with the two matrix-vector products of each iteration, so an
    iteration makes five passes over memory. The sums are prange reductions, so the last bits of the result depend on
    the thread count. Under numba's TBB threading layer they also change from run to run, which BiCGSTAB amplifies to
    the level of ``rtol``.

    Returns ``(iterations, relative residual)``; iterations is -1 on breakdown.
    """
    n = rhs.shape[0]
    dinv = work[0]
    r = work[1]  # also holds the intermediate residual s_k = r - alpha v
    r0 = work[2]
    p = work[3]
    v = work[4]
    y = work[5]
    z = work[6]
    t = work[7]
    # Initial residual, Jacobi diagonal, norms and rho = (r0, r), with p = r and y = M^-1 p of the first iteration.
    bn2 = 0.0
    rr = 0.0
    rho_new = 0j
    for i in numba.prange(n):
        xi = x[i]
        d = 1.0 + 0j
        if fixed[i]:
            ax = xi
        else:
            acc = 0j
            for k in range(indptr[i], indptr[i + 1]):
                j = indices[k]
                if j == i:
                    d = 1.0 - a * s[i] * data[k]
                acc += data[k] * x[j]
            ax = xi - a * s[i] * acc
        di = 1.0 / d
        dinv[i] = di
        b = rhs[i]
        ri = b - ax
        r[i] = ri
        r0[i] = ri
        p[i] = ri
        y[i] = di * ri
        bn2 += b.real * b.real + b.imag * b.imag
        rr += ri.real * ri.real + ri.imag * ri.imag
        rho_new += np.conj(ri) * ri
    bnorm = np.sqrt(bn2)
    if bnorm == 0.0:
        bnorm = 1.0
    res = np.sqrt(rr) / bnorm
    if res <= rtol:
        return 0, res
    rho = alpha = omega = 1.0 + 0j
    for it in range(1, maxiter + 1):
        if rho_new == 0:
            return -1, res
        if it > 1:
            beta = (rho_new / rho) * (alpha / omega)
            for i in numba.prange(n):
                pi = r[i] + beta * (p[i] - omega * v[i])
                p[i] = pi
                y[i] = dinv[i] * pi
        rho = rho_new
        # v = A y and (r0, v)
        den = 0j
        for i in numba.prange(n):
            if fixed[i]:
                vi = y[i]
            else:
                acc = 0j
                for k in range(indptr[i], indptr[i + 1]):
                    acc += data[k] * y[indices[k]]
                vi = y[i] - a * s[i] * acc
            v[i] = vi
            den += np.conj(r0[i]) * vi
        if den == 0:
            return -1, res
        alpha = rho / den
        ss = 0.0
        for i in numba.prange(n):
            si = r[i] - alpha * v[i]
            r[i] = si
            z[i] = dinv[i] * si
            ss += si.real * si.real + si.imag * si.imag
        if np.sqrt(ss) / bnorm <= rtol:
            for i in numba.prange(n):
                x[i] += alpha * y[i]
            return it, np.sqrt(ss) / bnorm
        # t = A z, (t, t) and (t, s_k)
        tt = 0j
        ts = 0j
        for i in numba.prange(n):
            if fixed[i]:
                ti = z[i]
            else:
                acc = 0j
                for k in range(indptr[i], indptr[i + 1]):
                    acc += data[k] * z[indices[k]]
                ti = z[i] - a * s[i] * acc
            t[i] = ti
            ct = np.conj(ti)
            tt += ct * ti
            ts += ct * r[i]
        # Jacobi-preconditioned BiCGSTAB: omega from the plain residual norms
        if tt == 0:
            return -1, res
        omega = ts / tt
        rr = 0.0
        rho_new = 0j
        for i in numba.prange(n):
            x[i] += alpha * y[i] + omega * z[i]
            ri = r[i] - omega * t[i]
            r[i] = ri
            rr += ri.real * ri.real + ri.imag * ri.imag
            rho_new += np.conj(r0[i]) * ri
        res = np.sqrt(rr) / bnorm
        if res <= rtol:
            return it, res
    return maxiter, res


@numba.njit(fastmath=False, parallel=True, cache=True)
def implicit_laplacian_cg(
    rhs, x0, a, s, areas, fixed, indptr, indices, data, rtol, maxiter
):
    """Solve the system of :func:`implicit_laplacian_solve` by Jacobi-preconditioned CG.

    With areas ``M``, ``M S^-1 (I - a S L) = M S^-1 - a M L`` is Hermitian, so CG applies in the inner product
    weighted by ``M S^-1``. It needs one matrix-vector product per iteration against two for BiCGSTAB, and with
    ``q = A z + beta q`` in place of ``A p`` an iteration is two passes over memory. The system is positive definite
    only if the Laplacian weights are nonnegative, so a non-positive curvature returns -1 and the caller falls back
    to BiCGSTAB.

    Returns ``(x, iterations, relative residual)``; iterations is -1 on breakdown.
    """
    n = rhs.shape[0]
    x = x0.copy()
    dinv = np.empty(n)
    r = np.empty(n, dtype=np.complex128)
    z = np.empty(n, dtype=np.complex128)
    p = np.empty(n, dtype=np.complex128)
    q = np.empty(n, dtype=np.complex128)
    bn2 = 0.0
    rr = 0.0
    rz = 0.0
    for i in numba.prange(n):
        if fixed[i]:
            # Dirichlet rows: x holds the value, so the residual there is zero and stays zero.
            x[i] = rhs[i]
            dinv[i] = 1.0
            r[i] = 0j
            z[i] = 0j
            b = rhs[i]
            bn2 += b.real * b.real + b.imag * b.imag
            continue
        d = 1.0 + 0j
        acc = 0j
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            if j == i:
                d = 1.0 - a * s[i] * data[k]
            acc += data[k] * x[j]
        di = 1.0 / d.real
        dinv[i] = di
        b = rhs[i]
        ri = b - (x[i] - a * s[i] * acc)
        r[i] = ri
        z[i] = di * ri
        r2 = ri.real * ri.real + ri.imag * ri.imag
        bn2 += b.real * b.real + b.imag * b.imag
        rr += r2
        rz += (areas[i] / s[i]) * di * r2
    bnorm = np.sqrt(bn2)
    if bnorm == 0.0:
        bnorm = 1.0
    res = np.sqrt(rr) / bnorm
    if res <= rtol:
        return x, 0, res
    rz_old = 1.0
    for it in range(1, maxiter + 1):
        if not (rz > 0.0):
            return x, -1, res
        first = it == 1
        beta = 0.0 if first else rz / rz_old
        # p = z + beta p and q = A p = A z + beta q, with (p, q) in the weighted product
        pq = 0.0
        for i in numba.prange(n):
            if fixed[i]:
                p[i] = 0j
                q[i] = 0j
                continue
            acc = 0j
            for k in range(indptr[i], indptr[i + 1]):
                acc += data[k] * z[indices[k]]
            zi = z[i]
            pi = zi
            qi = zi - a * s[i] * acc
            if not first:
                # p and q hold no data yet on the first iteration
                pi += beta * p[i]
                qi += beta * q[i]
            p[i] = pi
            q[i] = qi
            pq += (areas[i] / s[i]) * (pi.real * qi.real + pi.imag * qi.imag)
        if not (pq > 0.0):
            return x, -1, res
        alpha = rz / pq
        rz_old = rz
        rr = 0.0
        rz = 0.0
        for i in numba.prange(n):
            if fixed[i]:
                continue
            x[i] += alpha * p[i]
            ri = r[i] - alpha * q[i]
            r[i] = ri
            di = dinv[i]
            zi = di * ri
            z[i] = zi
            r2 = ri.real * ri.real + ri.imag * ri.imag
            rr += r2
            rz += (areas[i] / s[i]) * di * r2
        res = np.sqrt(rr) / bnorm
        if res <= rtol:
            return x, it, res
    return x, maxiter, res


@numba.njit(fastmath=False, parallel=True, cache=True)
def psi_finish(
    psi,
    abs_sq_psi,
    mu,
    epsilon,
    gamma,
    u,
    dt,
    psi_star,
    fixed,
    lap_indptr,
    lap_indices,
    lap_data,
    new_psi,
    new_sq_psi,
):
    """The |psi|^2 quadratic of ``psi_step`` with ``U psi_star`` in place of ``U [psi + dt/u ...]``.

    ``psi_star`` already holds ``psi + dt/u sqrt(1 + gamma^2 |psi|^2) ((eps - |psi|^2) psi + L psi_star)``. Fixed
    rows keep the explicit update so they match the stock scheme.
    """
    n = psi.shape[0]
    bad = 0
    g2h = gamma * gamma / 2
    for i in numba.prange(n):
        p = psi[i]
        s = abs_sq_psi[i]
        U = np.exp(-1j * mu[i] * dt)
        z = U * g2h * p
        if fixed[i]:
            lap = 0j
            for k in range(lap_indptr[i], lap_indptr[i + 1]):
                lap += lap_data[k] * psi[lap_indices[k]]
            inner = p + (dt / u) * np.sqrt(1 + gamma * gamma * s) * (
                (epsilon[i] - s) * p + lap
            )
        else:
            inner = psi_star[i]
        w = z * s + U * inner
        c = w.real * z.real + w.imag * z.imag
        two_c_1 = 2 * c + 1
        w2 = w.real * w.real + w.imag * w.imag
        z2 = z.real * z.real + z.imag * z.imag
        disc = two_c_1 * two_c_1 - 4 * z2 * w2
        if not (disc >= 0) or not np.isfinite(w2):
            bad += 1
            continue
        sq = (2 * w2) / (two_c_1 + np.sqrt(disc))
        new_sq_psi[i] = sq
        new_psi[i] = w - z * sq
    return bad == 0


@numba.njit(fastmath=False, parallel=True, cache=True)
def supercurrent_and_mu_rhs(
    psi: np.ndarray,
    edges0: np.ndarray,
    grad_indptr: np.ndarray,
    grad_indices: np.ndarray,
    grad_data: np.ndarray,
    div_indptr: np.ndarray,
    div_indices: np.ndarray,
    div_data: np.ndarray,
    dA_dt: np.ndarray,
    boundary_term: np.ndarray,
    supercurrent_out: np.ndarray,
    rhs_out: np.ndarray,
) -> None:
    """:func:`supercurrent`, then the right-hand side of the ``mu`` Poisson equation.

    ``rhs_out = divergence @ (supercurrent - dA_dt) - boundary_term``, summed in the stored CSR order as SciPy
    does. An empty ``dA_dt`` stands for a zero scalar.
    """
    for e in numba.prange(supercurrent_out.shape[0]):
        g = 0j
        for k in range(_u(grad_indptr[e]), _u(grad_indptr[e + 1])):
            g += grad_data[k] * psi[_u(grad_indices[k])]
        q = psi[_u(edges0[e])]
        supercurrent_out[e] = q.real * g.imag - q.imag * g.real
    has_dA = dA_dt.shape[0] > 0
    for i in numba.prange(rhs_out.shape[0]):
        acc = 0.0
        for k in range(_u(div_indptr[i]), _u(div_indptr[i + 1])):
            j = _u(div_indices[k])
            x = supercurrent_out[j]
            if has_dA:
                x = x - dA_dt[j]
            acc = _madd(div_data[k], x, acc)
        rhs_out[i] = acc - boundary_term[i]


@numba.njit(fastmath=False, parallel=True, cache=True)
def normal_current(
    mu: np.ndarray,
    grad_indptr: np.ndarray,
    grad_indices: np.ndarray,
    grad_data: np.ndarray,
    dA_dt: np.ndarray,
    out: np.ndarray,
) -> None:
    """``-(mu_gradient @ mu) - dA_dt`` on every edge; an empty ``dA_dt`` stands for a zero scalar."""
    has_dA = dA_dt.shape[0] > 0
    for e in numba.prange(out.shape[0]):
        acc = 0.0
        for k in range(_u(grad_indptr[e]), _u(grad_indptr[e + 1])):
            acc = _madd(grad_data[k], mu[_u(grad_indices[k])], acc)
        if has_dA:
            out[e] = -acc - dA_dt[e]
        else:
            out[e] = -acc
