"""Fused CuPy element-wise kernels for the GPU time step, the counterparts of :mod:`tdgl.solver.kernels`."""

from typing import Dict

try:
    import cupy  # type: ignore
except ImportError:
    cupy = None

_KERNELS: Dict[str, object] = {}

# Same update and failure test as kernels.psi_step. Instead of a separate |psi|^2 change, it writes
# dsq = |new |psi|^2 - |psi|^2| per site, or inf where the update fails, so one max() gives both the retry
# flag and the adaptive time step input.
_PSI_STEP = """
const double g2h = gamma * gamma / 2;
const complex<double> U = exp(complex<double>(0, -m * dt));
const complex<double> z = U * g2h * p;
const complex<double> w = z * s + U * (p + (dt / u) * sqrt(1 + gamma * gamma * s) * ((e - s) * p + lap));
const double c = w.real() * z.real() + w.imag() * z.imag();
const double two_c_1 = 2 * c + 1;
const double w2 = w.real() * w.real() + w.imag() * w.imag();
const double z2 = z.real() * z.real() + z.imag() * z.imag();
const double disc = two_c_1 * two_c_1 - 4 * z2 * w2;
if (!(disc >= 0) || !isfinite(w2)) {
    new_p = p;
    new_s = s;
    dsq = __longlong_as_double(0x7ff0000000000000LL);
} else {
    const double sq = (2 * w2) / (two_c_1 + sqrt(disc));
    new_s = sq;
    new_p = w - z * sq;
    dsq = fabs(sq - s);
}
"""

_SUPERCURRENT = """
const complex<double> q = psi[e0];
out = q.real() * g.imag() - q.imag() * g.real();
"""


def psi_step():
    """Element-wise psi update: ``(psi, |psi|^2, mu, epsilon, L psi, gamma, u, dt) -> (psi', |psi'|^2, dsq)``."""
    if "psi_step" not in _KERNELS:
        _KERNELS["psi_step"] = cupy.ElementwiseKernel(
            "complex128 p, float64 s, float64 m, float64 e, complex128 lap,"
            " float64 gamma, float64 u, float64 dt",
            "complex128 new_p, float64 new_s, float64 dsq",
            _PSI_STEP,
            "tdgl_psi_step",
        )
    return _KERNELS["psi_step"]


def supercurrent():
    """``Im(conj(psi[e0]) * g)`` per edge, with ``g = psi_gradient @ psi``."""
    if "supercurrent" not in _KERNELS:
        _KERNELS["supercurrent"] = cupy.ElementwiseKernel(
            "raw complex128 psi, int64 e0, complex128 g",
            "float64 out",
            _SUPERCURRENT,
            "tdgl_supercurrent",
        )
    return _KERNELS["supercurrent"]
