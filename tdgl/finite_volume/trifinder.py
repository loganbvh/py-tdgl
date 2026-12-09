import numpy as np
from matplotlib.tri import TrapezoidMapTriFinder, Triangulation, TriFinder

# Shewchuk's error bound for the fast 2D orientation test, with slack.
_ORIENT_ERR = 4 * np.finfo(float).eps
# Points closer than this to an edge, relative to the mesh size, go to matplotlib.
_MARGIN = 1e-12
# Query points per block, to bound the memory of the candidate pairs.
_BLOCK = 1 << 16


def get_trifinder(triangulation: Triangulation) -> "GridTriFinder":
    """Returns the cached :class:`GridTriFinder` for a triangulation.

    Args:
        triangulation: A matplotlib triangulation.

    Returns:
        A :class:`GridTriFinder` shared by all users of ``triangulation``.
    """
    # Stored on the triangulation so that both are freed together.
    finder = getattr(triangulation, "_tdgl_trifinder", None)
    if finder is None:
        finder = GridTriFinder(triangulation)
        triangulation._tdgl_trifinder = finder
    return finder


def _orient(ax, ay, bx, by, cx, cy):
    """Orientation of (a, b, c) and whether its sign is exact."""
    left = (ax - cx) * (by - cy)
    right = (ay - cy) * (bx - cx)
    det = left - right
    return det, np.abs(det) > _ORIENT_ERR * (np.abs(left) + np.abs(right))


def _segment_distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = np.clip(t, 0, 1)
    return np.hypot(px - ax - t * dx, py - ay - t * dy)


class GridTriFinder(TriFinder):
    """Finds triangles through a uniform grid of triangle buckets.

    Returns the same triangle indices as matplotlib's
    :class:`matplotlib.tri.TrapezoidMapTriFinder`, but is much cheaper to build.
    A point is answered here only if it lies farther than a round-off margin
    from every edge and all orientation signs that decide it are exact. For such
    a point, every edge test in the trapezoid-map search has the exact sign, so
    matplotlib returns the same triangle, or -1 outside the mesh. All other
    points, such as points on an edge or a vertex, are passed to the
    triangulation's default trifinder, which is built the first time it is
    needed.

    Args:
        triangulation: The matplotlib triangulation.
    """

    def __init__(self, triangulation: Triangulation):
        super().__init__(triangulation)
        x = np.asarray(triangulation.x, dtype=np.float64)
        y = np.asarray(triangulation.y, dtype=np.float64)
        tris = np.asarray(triangulation.triangles, dtype=np.int64)
        self._valid = triangulation.mask is None and len(tris) > 0
        if not self._valid:
            return
        tx, ty = x[tris], y[tris]
        det, exact = _orient(tx[:, 0], ty[:, 0], tx[:, 1], ty[:, 1], tx[:, 2], ty[:, 2])
        if not np.all(exact):
            # Degenerate triangles: leave everything to matplotlib.
            self._valid = False
            return
        self._tx, self._ty = tx, ty
        self._sign = np.sign(det)
        edges = np.hypot(tx - np.roll(tx, 1, axis=1), ty - np.roll(ty, 1, axis=1))
        scale = edges.max() + max(np.abs(x).max(), np.abs(y).max())
        self._margin = margin = _MARGIN * scale
        xmin, xmax = tx.min(axis=1) - margin, tx.max(axis=1) + margin
        ymin, ymax = ty.min(axis=1) - margin, ty.max(axis=1) + margin
        self._x0, self._y0 = xmin.min(), ymin.min()
        self._x1, self._y1 = xmax.max(), ymax.max()
        width, height = self._x1 - self._x0, self._y1 - self._y0
        cell = np.sqrt(2 * width * height / len(tris)) or 1.0
        self._nx = max(int(width / cell), 1)
        self._ny = max(int(height / cell), 1)
        self._sx = self._nx / width if width > 0 else 0.0
        self._sy = self._ny / height if height > 0 else 0.0
        # The cell index is monotone in x and y, so a point inside a triangle's
        # padded bounding box always lands in one of the triangle's cells.
        i0, i1 = self._cell_x(xmin), self._cell_x(xmax)
        j0, j1 = self._cell_y(ymin), self._cell_y(ymax)
        nx_t, ny_t = i1 - i0 + 1, j1 - j0 + 1
        count = nx_t * ny_t
        tri = np.repeat(np.arange(len(tris)), count)
        k = np.arange(len(tri)) - np.repeat(np.cumsum(count) - count, count)
        cells = (np.repeat(j0, count) + k // np.repeat(nx_t, count)) * self._nx + (
            np.repeat(i0, count) + k % np.repeat(nx_t, count)
        )
        order = np.argsort(cells, kind="stable")
        self._bucket_tris = tri[order]
        self._bucket_ptr = np.concatenate(
            [[0], np.cumsum(np.bincount(cells, minlength=self._nx * self._ny))]
        )

    def _cell_x(self, x):
        return np.clip(((x - self._x0) * self._sx).astype(np.int64), 0, self._nx - 1)

    def _cell_y(self, y):
        return np.clip(((y - self._y0) * self._sy).astype(np.int64), 0, self._ny - 1)

    def _fallback(self, x, y):
        finder = self._triangulation.get_trifinder()
        if not isinstance(finder, TrapezoidMapTriFinder):
            finder = TrapezoidMapTriFinder(self._triangulation)
        return finder(x, y)

    def __call__(self, x, y):
        """Returns the index of the triangle containing each point, or -1.

        Args:
            x: The x coordinates of the points, any shape.
            y: The y coordinates of the points, the same shape as ``x``.

        Returns:
            An int32 array of triangle indices with the shape of ``x``.
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.shape != y.shape:
            raise ValueError("x and y must be array-like with the same shape")
        shape = x.shape
        x, y = x.ravel(), y.ravel()
        if not self._valid:
            return self._fallback(x, y).reshape(shape)
        result = np.full(len(x), -1, dtype=np.int32)
        unsure = ~(np.isfinite(x) & np.isfinite(y))
        inside = (
            ~unsure
            & (x >= self._x0)
            & (x <= self._x1)
            & (y >= self._y0)
            & (y <= self._y1)
        )
        points = np.flatnonzero(inside)
        for start in range(0, len(points), _BLOCK):
            block = points[start : start + _BLOCK]
            tri, sure = self._find(x[block], y[block])
            result[block] = tri
            unsure[block] = ~sure
        if np.any(unsure):
            result[unsure] = self._fallback(x[unsure], y[unsure])
        return result.reshape(shape)

    def _find(self, px, py):
        cells = self._cell_y(py) * self._nx + self._cell_x(px)
        lo, hi = self._bucket_ptr[cells], self._bucket_ptr[cells + 1]
        count = hi - lo
        point = np.repeat(np.arange(len(px)), count)
        k = np.arange(len(point)) - np.repeat(np.cumsum(count) - count, count)
        cand = self._bucket_tris[np.repeat(lo, count) + k]
        qx, qy = px[point], py[point]
        tx, ty, sign = self._tx[cand], self._ty[cand], self._sign[cand]
        n_in = np.ones(len(cand), dtype=bool)
        exact = np.ones(len(cand), dtype=bool)
        near = np.zeros(len(cand), dtype=bool)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            det, ok = _orient(tx[:, a], ty[:, a], tx[:, b], ty[:, b], qx, qy)
            n_in &= det * sign > 0
            exact &= ok
            dist = _segment_distance(qx, qy, tx[:, a], ty[:, a], tx[:, b], ty[:, b])
            near |= dist <= self._margin
        bad = np.bincount(point, weights=near | ~exact, minlength=len(px)) > 0
        hits = n_in & exact
        n_hits = np.bincount(point, weights=hits, minlength=len(px))
        tri = np.full(len(px), -1, dtype=np.int32)
        tri[point[hits]] = cand[hits]
        # Two hits means overlapping triangles, which matplotlib does not support.
        sure = ~bad & (n_hits <= 1)
        return tri, sure
