import logging
from typing import List, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.spatial import ConvexHull, Delaunay, QhullError
from shapely.geometry import MultiLineString
from shapely.ops import orient, polygonize
from tqdm import tqdm

logger = logging.getLogger("tdgl.finite_volume")


def get_edges(elements: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Finds the edges from a list of triangle indices.

    Args:
        elements: The triangle indices, shape ``(n, 3)``

    Returns:
        A tuple containing an integer array of edges and a boolean array
        indicating whether each edge on in the boundary.
    """
    edges = np.concatenate([elements[:, e] for e in [(0, 1), (1, 2), (2, 0)]])
    edges = np.sort(edges, axis=1)
    if len(edges) == 0:
        return edges, np.zeros(0, dtype=bool)
    # A 1D key sorts in the same order as the rows, and np.unique on it is much
    # faster than np.unique(..., axis=0).
    n = np.int64(edges.max()) + 1
    keys = edges[:, 0].astype(np.int64) * n + edges[:, 1]
    keys, counts = np.unique(keys, return_counts=True)
    edges = np.stack([keys // n, keys % n], axis=1).astype(edges.dtype, copy=False)
    return edges, counts == 1


def get_edge_lengths(points: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Returns the lengths of all edges in a triangulation.

    Args:
        points: Vertex coordinates
        elements: Triangle indices

    Returns:
        An array of edge lengths
    """
    edges, _ = get_edges(elements)
    return np.linalg.norm(np.diff(points[edges], axis=1), axis=2).squeeze()


def get_max_edge_length(points: np.ndarray, elements: np.ndarray) -> float:
    """Returns the maximum edge length in a triangulation.

    Args:
        points: Vertex coordinates
        elements: Triangle indices

    Returns:
        The maximum edge length
    """
    edges = np.concatenate([elements[:, e] for e in [(0, 1), (1, 2), (2, 0)]])
    return np.linalg.norm(np.diff(points[edges], axis=1), axis=2).max()


def get_dual_edge_lengths(
    edge_centers: np.ndarray,
    elements: np.ndarray,
    dual_sites: np.ndarray,
    edges: np.ndarray,
    num_sites: float,
) -> np.ndarray:
    """
    Compute the lengths of the dual edges.

    Args:
        edge_centers: The (x, y) coordinates of the edge centers.
        elements: The triangular elements in the tesselation.
        dual_sites: The (x, y) coordinates for the dual mesh (Voronoi sites).
        edges: The edges connecting the sites.
        num_sites: The number of sites in the mesh.

    Returns:
        An array of dual edge lengths.
    """
    elements = np.asarray(elements)
    edges = np.asarray(edges)
    n = np.int64(num_sites)
    # Match every triangle side to its edge through a 1D key for the
    # unordered vertex pair.
    sides = np.concatenate([elements[:, e] for e in [(0, 1), (1, 2), (2, 0)]])
    side_tri = np.tile(np.arange(len(elements)), 3)
    side_keys = sides.min(axis=1).astype(np.int64) * n + sides.max(axis=1)
    edge_keys = edges.min(axis=1).astype(np.int64) * n + edges.max(axis=1)
    edge_order = np.argsort(edge_keys, kind="stable")
    pos = np.searchsorted(edge_keys[edge_order], side_keys)
    pos = np.minimum(pos, len(edges) - 1)
    if not np.array_equal(edge_keys[edge_order][pos], side_keys):
        raise ValueError("Every triangle side must be one of the given edges.")
    side_edge = edge_order[pos]
    counts = np.bincount(side_edge, minlength=len(edges))
    if np.any(counts == 0):
        raise ValueError("Every edge must belong to at least one triangle.")
    by_edge = side_tri[np.argsort(side_edge, kind="stable")]
    starts = np.cumsum(counts) - counts
    first = dual_sites[by_edge[starts]]
    second = dual_sites[by_edge[np.minimum(starts + 1, len(by_edge) - 1)]]
    boundary = counts == 1
    second[boundary] = np.asarray(edge_centers)[boundary]
    return np.linalg.norm(first - second, axis=1)


def generate_voronoi_vertices(
    sites: np.ndarray, elements: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the vertices of the Voronoi lattice by computing the
    circumcenters of the triangles in the tesselation.

    Args:
        sites: The (x, y) coordinates of the tesselation.
        elements: The triangular elements in the tesselation.

    Returns:
        The x and y coordinates of the Voronoi vertices, as arrays.
    """
    # https://en.wikipedia.org/wiki/Circumscribed_circle#Cartesian_coordinates_2
    # Get the triangle ABC
    # Convert to the coordinate system where A is in the origin
    A = sites[elements[:, 0]]
    B = sites[elements[:, 1]] - A
    C = sites[elements[:, 2]] - A
    # Compute the circumcenter
    D = 2 * B[:, 0] * C[:, 1] - 2 * B[:, 1] * C[:, 0]
    Ux = (C[:, 1] * (B**2).sum(axis=1) - B[:, 1] * (C**2).sum(axis=1)) / D
    Uy = (B[:, 0] * (C**2).sum(axis=1) - C[:, 0] * (B**2).sum(axis=1)) / D
    # Convert back to the initial coordinate system
    return np.array([Ux, Uy]).T + A


def make_adj_directed_tri_indices(elements: np.ndarray, num_sites: int) -> sp.csc_array:
    """Construct the directed adjacency matrix.

    Each element (i, j) represents an edge in the mesh, and the value at (i, j)
    is 1 + the index of a triangle containing that edge.

    Args:
        elements: The triangle indices, shape ``(m, 3)``
        num_sites: The number of sites in the mesh

    Returns:
        A directed adjacency matrix containing triangle indices + 1
    """
    t0 = elements[:, 0]
    t1 = elements[:, 1]
    t2 = elements[:, 2]
    i = np.column_stack([t0, t1, t2]).ravel()
    j = np.column_stack([t1, t2, t0]).ravel()
    # store triangle index + 1 (zero means no edge connecting i and j)
    data = np.repeat(np.arange(1, elements.shape[0] + 1), 3)
    return sp.csc_array((data, (i, j)), shape=(num_sites, num_sites))


def get_voronoi_polygon_indices(
    elements: np.ndarray, num_sites: int
) -> List[np.ndarray]:
    """Find the polygons surrounding each site.

    The indices of the Voronoi vertices surrounding each site are the
    same as the indices of the triangles adjacent to each site.

    Args:
        elements: The triangular elements in the tesselation.
        num_sites: The number of sites

    Returns:
        A list of arrays of Voronoi polygon indices.
    """
    adj = make_adj_directed_tri_indices(elements, num_sites).tolil()
    return [np.array(tri) - 1 for tri in adj.data]


_MALFORMED_CELL = (
    "Malformed Voronoi cell surrounding boundary site {site}."
    " Try changing the number of boundary mesh sites using"
    " Polygon.resample() or Polygon.buffer(eps) where eps"
    " is 0 or a small positive float."
)


def compute_voronoi_polygon_areas(
    sites: np.ndarray,
    dual_sites: np.ndarray,
    boundary: np.ndarray,
    edges: np.ndarray,
    boundary_edge_indices: np.ndarray,
    polygons: List[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Compute the areas of the surrounding polygons.

    Areas of boundary points are handled by adding additional points
    on the boundary to make a convex polygon.

    Args:
        sites: The (x, y) coordinates for the sites.
        dual_sites: The (x, y) coordinates of the dual (Voronoi) sites.
        boundary: An array containing all boundary points.
        edges: The edges of the triangles.
        boundary_edge_indices: The edge indices corresponding to the boundary.
        polygons: The polygons in Voronoi diagram.

    Returns:
        An array of areas for each site in the lattice, and a list of
        counterclockwise-oriented Voronoi polygon vertices.
    """
    num_sites = len(polygons)
    areas = np.zeros(num_sites, dtype=float)
    voronoi_sites = [None] * num_sites
    is_boundary = np.zeros(num_sites, dtype=bool)
    is_boundary[np.asarray(boundary, dtype=np.int64)] = True
    lens = np.array([len(p) for p in polygons], dtype=np.int64)
    fast = ~is_boundary & (lens >= 3)
    if np.any(fast):
        cells = np.flatnonzero(fast)
        cell_lens = lens[cells]
        flat = np.concatenate([polygons[i] for i in cells]).astype(np.int64)
        owner = np.repeat(np.arange(len(cells)), cell_lens)
        verts = dual_sites[flat]
        # Same summation order as ndarray.mean(axis=0) in orient_convex_polygon,
        # so the cells come out in the same vertex order as the per-site path.
        mean = np.stack(
            [
                np.bincount(owner, weights=verts[:, 0], minlength=len(cells)),
                np.bincount(owner, weights=verts[:, 1], minlength=len(cells)),
            ],
            axis=1,
        ) / cell_lens[:, None].astype(float)
        diffs = verts - mean[owner]
        order = np.lexsort((np.arctan2(diffs[:, 1], diffs[:, 0]), owner))
        verts = verts[order]
        diffs = diffs[order]
        starts = np.cumsum(cell_lens) - cell_lens
        pos = np.arange(len(flat)) - starts[owner]
        nxt = np.where(
            pos + 1 == cell_lens[owner], starts[owner], np.arange(len(flat)) + 1
        )
        prv = np.where(
            pos == 0, starts[owner] + cell_lens[owner] - 1, np.arange(len(flat)) - 1
        )
        # Accept a cell only when it is strictly convex by a margin well above
        # Qhull's round-off, which scales with the coordinates. Qhull then keeps
        # every vertex, as the per-site path requires. Other cells take that path.
        scale = max(np.abs(dual_sites).max(), np.abs(sites).max())
        tol = 1e3 * np.finfo(float).eps * scale
        chord = verts[nxt] - verts[prv]
        side = verts - verts[prv]
        turn = chord[:, 0] * side[:, 1] - chord[:, 1] * side[:, 0]
        edge_len = np.hypot(*(verts[nxt] - verts).T)
        ok = (edge_len > tol) & (-turn > tol * np.hypot(chord[:, 0], chord[:, 1]))
        cell_ok = np.bincount(owner, weights=~ok, minlength=len(cells)) == 0
        cross = diffs[:, 0] * diffs[nxt, 1] - diffs[:, 1] * diffs[nxt, 0]
        cell_areas = 0.5 * np.bincount(owner, weights=cross, minlength=len(cells))
        areas[cells[cell_ok]] = cell_areas[cell_ok]
        for i, coords in zip(cells, np.split(verts, starts[1:])):
            voronoi_sites[i] = coords
        fast[cells[~cell_ok]] = False

    boundary_edges = edges[boundary_edge_indices]
    slow = np.flatnonzero(~fast)
    for site in tqdm(slow, desc="Constructing Voronoi polygons"):
        areas[site], voronoi_sites[site] = _voronoi_cell_slow(
            int(site),
            sites,
            dual_sites[polygons[site]],
            is_boundary[site],
            boundary_edges,
        )
    return areas, voronoi_sites


def _voronoi_cell_slow(
    site: int,
    sites: np.ndarray,
    poly: np.ndarray,
    on_boundary: bool,
    boundary_edges: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Area and oriented vertices of one Voronoi cell, using Qhull."""
    # # Polygon vertices may end up very close (e.g. delta = 2e-17) due to floating
    # # point errors, so we need to remove near-duplicate vertices.
    # _, unique = np.unique(poly.round(decimals=13), axis=0, return_index=True)
    # poly = poly[unique]
    if not on_boundary:
        area, is_convex = get_convex_polygon_area(poly)
        if not is_convex:
            # All interior Voronoi cells must be convex.
            raise ValueError(_MALFORMED_CELL.format(site=site))
        return area, orient_convex_polygon(poly)
    # For points on the boundary, add vertices at the mesh site and the midpoints
    # of the two edges adjacent to the mesh site to complete the Voronoi polygon.
    connected_boundary_edges = boundary_edges[(boundary_edges == site).any(axis=1)]
    # The midpoints of the two edges adjacent to the site
    midpoints = sites[connected_boundary_edges].mean(axis=1)
    # Orient the convex hull of the polygon in a counterclockwise fashion
    coords = orient_convex_polygon(np.concatenate([poly, midpoints], axis=0))
    coords = [tuple(xy) for xy in coords]
    # Insert the central mesh site between the two boundary edge midpoints
    # to ensure the correct ordering of coordinates.
    indices = sorted([coords.index(tuple(mid)) for mid in midpoints])
    if indices[1] == indices[0] + 1:
        # The two boundary edge midpoints are adjacent in the list of coordinates,
        # so insert the mesh site between them.
        coords.insert(indices[1], sites[site])
    else:
        # The boundary edge midpoints are the first and last elements in the
        # list of coordinates, so append the central mesh site to the end.
        if indices[0] != 0:
            # TODO: Decide whether this should be an exception.
            logger.warning(_MALFORMED_CELL.format(site=site))
        coords.append(sites[site])
    poly = np.array(coords)
    area, is_convex = get_convex_polygon_area(poly)
    if not is_convex:
        # If the polygon is non-convex we need to subtract the area of the
        # concave part, which is the triangle formed by the mesh site and
        # the two adjacent boundary edge midpoints.
        triangle_area, is_convex = get_convex_polygon_area(
            np.concatenate([midpoints, [sites[site]]], axis=0)
        )
        assert is_convex  # This is just a triangle, so it must be convex.
        area -= triangle_area
    return area, poly


def get_convex_polygon_area(coords: np.ndarray) -> Tuple[float, bool]:
    """Compute the area of a convex polygon or the area of its convex hull.

    Note: The vertices do not need to be stored in any specific order.

    Args:
        coords: The (x, y) coordinates of the vertices.

    Returns:
        The area of the polygon or the convex hull, and a bool indicating
        whether the polygon is convex.
    """
    try:
        hull = ConvexHull(coords)
    except QhullError:
        # Handle error when all points lie on a line
        return 0, True
    else:
        is_convex = len(hull.vertices) == len(coords)
        return hull.volume, is_convex


def triangle_areas(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Calculates the area of each triangle.

    Args:
        points: Shape (n, 2) array of x, y coordinates of vertices
        triangles: Shape (m, 3) array of triangle indices

    Returns:
        Shape (m, ) array of triangle areas
    """
    xy = points[triangles]
    # s1 = xy[:, 2, :] - xy[:, 1, :]
    # s2 = xy[:, 0, :] - xy[:, 2, :]
    # s3 = xy[:, 1, :] - xy[:, 0, :]
    # which can be simplified to
    # s = xy[:, [2, 0, 1]] - xy[:, [1, 2, 0]]  # 3D
    s = xy[:, [2, 0]] - xy[:, [1, 2]]  # 2D
    a = np.linalg.det(s)
    return a * 0.5


def orient_convex_polygon(vertices: np.ndarray) -> np.ndarray:
    """Returns counterclockwise-oriented vertices for a convex polygon.

    Args:
        vertices: The vertex positions (x, y), shape ``(n, 2)``.

    Returns:
        The ``vertices`` sorted counterclockwise.
    """
    # Sort the vertices by the angle between each vertex and some point in the
    # interior of the polygon. Here we use the mean of the vertex positions.
    diffs = vertices - vertices.mean(axis=0)
    return vertices[np.argsort(np.arctan2(diffs[:, 1], diffs[:, 0]))]


def convex_polygon_centroid(points: np.ndarray) -> Tuple[float, float]:
    """Calculates the ``(x, y)`` position of the centroid of a convex polygon.

    Args:
        points: An array of vertex coordinates.

    Returns:
        The ``(x, y)`` position of the centroid of the polygon defined by ``points``.
    """
    # Find a Delaunay triangulation of the polygon
    triangles = Delaunay(points).simplices
    # Find the area and centroid of each triangle
    areas = triangle_areas(points, triangles)
    centroids = points[triangles].mean(axis=1)
    # Return the weighted average of the triangle centroids.
    return np.average(centroids, weights=areas, axis=0)


def get_oriented_boundary(
    points: np.ndarray, boundary_edges: np.ndarray
) -> List[np.ndarray]:
    """Returns arrays of boundary vertex indices, ordered counterclockwise.

    Args:
        points: Shape ``(n, 2)``, float array of vertex coordinates.
        boundary_edges: Shape ``(m, 2)`` integer array of boundary edges.

    Returns:
        A list of arrays of boundary vertex indices (ordered counterclockwise).
        The length of the list will be 1 plus the number of holes in the polygon,
        as each hole has a boundary.
    """
    points_list = [tuple(xy) for xy in points]
    edges = MultiLineString([points[edge, :] for edge in boundary_edges])
    polygons = list(polygonize(edges))
    polygon_indices = []
    for p in polygons:
        polygon = orient(p)
        indices = np.array([points_list.index(xy) for xy in polygon.exterior.coords])
        polygon_indices.append(indices[:-1])
    return polygon_indices
