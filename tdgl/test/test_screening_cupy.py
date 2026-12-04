import numpy as np
import pytest

from tdgl.solver.screening import get_A_induced_cupy, get_A_induced_numba

try:
    import cupy  # type: ignore
except ImportError:
    cupy = None


@pytest.mark.skipif(cupy is None, reason="CuPy is not installed")
def test_cupy_induced_vector_potential_matches_numba():
    rng = np.random.default_rng(0)
    n_sites, n_edges = 3000, 9000
    sites = rng.uniform(-10, 10, size=(n_sites, 2))
    edge_centers = rng.uniform(-10, 10, size=(n_edges, 2))
    areas = rng.uniform(0.5, 1.5, size=n_sites)
    J_site = rng.normal(size=(n_sites, 2))

    expected = np.empty((n_edges, 2))
    get_A_induced_numba(J_site, areas, sites, edge_centers, expected)

    out = cupy.empty((n_edges, 2))
    threads = (32, 2)
    blocks = ((n_edges + threads[0] - 1) // threads[0], 1)
    get_A_induced_cupy(
        blocks,
        threads,
        (
            cupy.asarray(J_site),
            cupy.asarray(areas),
            cupy.asarray(sites),
            cupy.asarray(edge_centers),
            out,
        ),
    )
    # Some entries nearly cancel, so compare against the scale of the whole array.
    # A float32 accumulator gives about 1e-6 on this measure.
    scale = np.abs(expected).max()
    np.testing.assert_allclose(cupy.asnumpy(out), expected, rtol=0, atol=1e-12 * scale)
