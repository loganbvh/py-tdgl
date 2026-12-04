from collections import defaultdict

import numpy as np
import pytest
import scipy.sparse as sp

import tdgl
from tdgl.finite_volume.mesh import Mesh
from tdgl.finite_volume.util import (
    get_dual_edge_lengths,
    get_edges,
    make_adj_directed_tri_indices,
)
from tdgl.geometry import box, circle


def reference_get_edges(elements):
    edges = np.concatenate([elements[:, e] for e in [(0, 1), (1, 2), (2, 0)]])
    edges = np.sort(edges, axis=1)
    edges, counts = np.unique(edges, return_counts=True, axis=0)
    return edges, counts == 1


def reference_dual_edge_lengths(edge_centers, elements, dual_sites, edges, num_sites):
    adj = make_adj_directed_tri_indices(elements, num_sites)
    edge_to_element = defaultdict(list)
    for i, j, v in zip(*sp.find(adj)):
        edge_to_element[frozenset((i, j))].append(v - 1)
    dual_lengths = np.zeros(len(edge_centers), dtype=float)
    for i, edge in enumerate(edges):
        indices = edge_to_element[frozenset(edge)]
        if len(indices) == 1:
            dual_lengths[i] = np.linalg.norm(dual_sites[indices[0]] - edge_centers[i])
        else:
            dual_lengths[i] = np.linalg.norm(
                dual_sites[indices[0]] - dual_sites[indices[1]]
            )
    return dual_lengths


def reference_smooth(mesh, iterations, create_submesh=True):
    elements = mesh.elements
    edges, _ = reference_get_edges(elements)
    n = len(mesh.sites)
    boundary = mesh.boundary_indices
    for i in range(iterations):
        sites = mesh.sites
        num_neighbors = np.bincount(edges.ravel(), minlength=n)
        new_sites = np.zeros((n, 2))
        vals = sites[edges[:, 1]].T
        new_sites += np.array(
            [np.bincount(edges[:, 0], val, minlength=n) for val in vals]
        ).T
        vals = sites[edges[:, 0]].T
        new_sites += np.array(
            [np.bincount(edges[:, 1], val, minlength=n) for val in vals]
        ).T
        new_sites /= num_neighbors[:, np.newaxis]
        new_sites[boundary] = sites[boundary]
        mesh = Mesh.from_triangulation(
            new_sites,
            elements,
            create_submesh=(create_submesh and (i == (iterations - 1))),
        )
    return mesh


@pytest.fixture(scope="module", params=["ring", "strip"])
def raw_mesh(request):
    layer = tdgl.Layer(coherence_length=0.1, london_lambda=2, thickness=0.1)
    if request.param == "ring":
        film = tdgl.Polygon("film", points=circle(2, points=201))
        holes = [tdgl.Polygon("hole", points=circle(0.8, points=101))]
    else:
        film = tdgl.Polygon("film", points=box(2, 6))
        holes = []
    device = tdgl.Device("d", layer=layer, film=film, holes=holes)
    device.make_mesh(max_edge_length=0.2)
    return Mesh.from_triangulation(
        device.points, device.triangles, create_submesh=False
    )


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_get_edges_matches_unique_rows(raw_mesh, dtype):
    elements = raw_mesh.elements.astype(dtype)
    edges, is_boundary = get_edges(elements)
    ref_edges, ref_boundary = reference_get_edges(elements)
    assert edges.dtype == ref_edges.dtype
    assert np.array_equal(edges, ref_edges)
    assert np.array_equal(is_boundary, ref_boundary)


def test_get_edges_empty():
    edges, is_boundary = get_edges(np.zeros((0, 3), dtype=np.int64))
    assert edges.shape == (0, 2)
    assert is_boundary.shape == (0,)


@pytest.mark.parametrize("iterations", [0, 1, 7])
def test_smooth_matches_reference(raw_mesh, iterations):
    mesh = raw_mesh.smooth(iterations, create_submesh=True)
    ref = reference_smooth(raw_mesh, iterations, create_submesh=True)
    if iterations == 0:
        assert mesh is raw_mesh
        return
    assert np.array_equal(mesh.sites, ref.sites)
    assert np.array_equal(mesh.boundary_indices, ref.boundary_indices)
    assert np.array_equal(mesh.areas, ref.areas)
    for name in ("edges", "edge_lengths", "dual_edge_lengths", "directions"):
        assert np.array_equal(
            getattr(mesh.edge_mesh, name), getattr(ref.edge_mesh, name)
        )


def test_dual_edge_lengths_match_reference(raw_mesh):
    mesh = raw_mesh.smooth(3, create_submesh=True)
    em = mesh.edge_mesh
    args = (em.centers, mesh.elements, mesh.dual_sites, em.edges, len(mesh.sites))
    # The reference takes each norm through BLAS, which can round the last bit
    # differently from the vectorized norm, e.g. with AVX-512 kernels.
    np.testing.assert_allclose(
        get_dual_edge_lengths(*args), reference_dual_edge_lengths(*args), rtol=1e-15
    )
    # The edge order is arbitrary.
    perm = np.random.default_rng(0).permutation(len(em.edges))
    args = (
        em.centers[perm],
        mesh.elements,
        mesh.dual_sites,
        em.edges[perm][:, ::-1],
        len(mesh.sites),
    )
    np.testing.assert_allclose(
        get_dual_edge_lengths(*args), reference_dual_edge_lengths(*args), rtol=1e-15
    )
