import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, Literal, TypeAlias, cast

import numpy as np
import triangle
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

PointLike: TypeAlias = tuple[float, float] | Sequence[float]


@dataclass(frozen=True, eq=True)
class TriangleOptions:
    planar: bool = False
    """`p` - Triangulates a Planar Straight Line Graph."""
    refine: bool = False
    """`r` - Refines a previously generated mesh."""
    minimum_angle: bool | float = False
    """`q` - Quality mesh generation with no angles smaller than 20 degrees. An alternate minimum angle may be specified after the `q`."""
    maximum_area: bool | float = False
    """`a` - Imposes a maximum triangle area constraint. A fixed area constraint (that applies to every triangle) may be specified after the `a`, or varying areas may be read from the input dictionary."""
    convex_hull: bool = False
    """`c` - Encloses the convex hull with segments."""
    Delaunay: bool = False
    """`D` - Conforming Delaunay: use this switch if you want all triangles in the mesh to be Delaunay, and not just constrained Delaunay; or if you want to ensure that all Voronoi vertices lie within the triangulation."""
    exact_arithmetic: bool = True
    """`X` - Suppresses exact arithmetic."""
    max_Steiner: int | None = None
    """`S` - Specifies the maximum number of added Steiner points."""
    incremental_Delaunay: bool = False
    """`i` - Uses the incremental algorithm for Delaunay triangulation, rather than the divide-and-conquer algorithm."""
    sweepline_Delaunay: bool = False
    """`F` - Uses Steven Fortune's sweepline algorithm for Delaunay triangulation, rather than the divide-and-conquer algorithm."""
    only_vertical: bool = False
    """`l` - Uses only vertical cuts in the divide-and-conquer algorithm. By default, Triangle uses alternating vertical and horizontal cuts, which usually improve the speed except with vertex sets that are small or short and wide. This switch is primarily of theoretical interest."""
    midpoint_splitting: bool = False
    """`s` - Specifies that segments should be forced into the triangulation by recursively splitting them at their midpoints, rather than by generating a constrained Delaunay triangulation. Segment splitting is true to Ruppert's original algorithm, but can create needlessly small triangles. This switch is primarily of theoretical interest."""
    check_consistency: bool = False
    """`C` - Check the consistency of the final mesh. Uses exact arithmetic for checking, even if the -X switch is used. Useful if you suspect Triangle is buggy."""
    neighbors: bool = False
    """`n` - Return neighbor list in dict key `neighbors`"""
    edges: bool = False
    """`e` - Return edge list in dict key `edges`"""
    attributes: bool = False
    """`A` - Assigns a regional attribute to each triangle that identifies what segment-bounded region it belongs to."""

    def __str__(self):
        def tokens():
            if self.planar:
                yield "p"
            if self.refine:
                yield "r"
            if self.minimum_angle:
                yield "q" if self.minimum_angle is True else f"q{self.minimum_angle}"
            if self.maximum_area:
                yield "a" if self.maximum_area is True else f"a{self.maximum_area}"
            if self.convex_hull:
                yield "c"
            if self.incremental_Delaunay:
                yield "D"
                yield "i"
            elif self.sweepline_Delaunay:
                yield "D"
                yield "F"
            elif self.Delaunay:
                yield "D"
            if not self.exact_arithmetic:
                yield "X"
            if self.max_Steiner is not None:
                yield f"S{self.max_Steiner}"
            if self.only_vertical:
                yield "l"
            if self.midpoint_splitting:
                yield "s"
            if self.check_consistency:
                yield "C"
            if self.neighbors:
                yield "n"
            if self.edges:
                yield "e"
            if self.attributes:
                yield "A"

        return "".join(tokens())


class TriangleResult(dict[str, NDArray[Any]]):
    @property
    def vertices(self) -> NDArray[np.float64]:
        return self.get("vertices", np.empty((0, 3), np.float64))

    @property
    def triangles(self) -> NDArray[np.int_]:
        return self.get("triangles", np.empty((0, 3), np.int_))

    @property
    def triangle_attributes(self) -> NDArray[np.float64]:
        return self.get("triangle_attributes", np.empty((0, 1), np.float64))

    @property
    def vertex_markers(self) -> NDArray[np.int_]:
        return self.get("vertex_markers", np.empty((0, 1), np.int_))

    @property
    def segments(self) -> NDArray[np.int_]:
        return self.get("segments", np.empty((0, 2), np.int_))

    @property
    def segments_markers(self) -> NDArray[np.int_]:
        return self.get("segment_markers", np.empty((0, 1), np.int_))

    @property
    def holes(self) -> NDArray[np.float64]:
        return self.get("holes", np.empty((0, 2), np.float64))

    @property
    def regions(self) -> NDArray[np.float64]:
        return self.get("regions", np.empty((0, 4), np.float64))

    def triangles_with_attribute(
        self, predicate: Callable[[float], bool] | bool | float = bool
    ):
        attrs = self.triangle_attributes
        i, _ = np.where(
            np.vectorize(predicate)(attrs)
            if callable(predicate)
            else attrs == predicate
        )
        return self.triangles[i]


class TriangleInput(
    Mapping[
        str,
        list[tuple[float, float]]
        | list[tuple[int, int]]
        | list[tuple[float, float, float, float]],
    ]
):
    def __init__(self):
        self._vertices: dict[tuple[float, float], int] = {}
        self._segments: set[tuple[int, int]] = set()
        self._regions: dict[tuple[float, float], tuple[float, float]] = {}
        self._holes: set[tuple[float, float]] = set()

    def __iter__(self):
        if self._vertices:
            yield "vertices"
        if self._segments:
            yield "segments"
        if self._regions:
            yield "regions"
        if self._holes:
            yield "holes"

    def __getitem__(
        self, key: Literal["vertices", "segments", "regions", "holes"] | str, /
    ):
        if key == "vertices" and self._vertices:
            return list(self._vertices.keys())
        if key == "segments" and self._segments:
            return list(self._segments)
        if key == "regions" and self._regions:
            return [(*xy, *aa) for xy, aa in self._regions.items()]
        if key == "holes" and self._holes:
            return list(self._holes)
        raise KeyError(key)

    def __len__(self):
        return len(list(iter(self)))

    def __bool__(self):
        return any(self)

    def add_point(self, point: PointLike) -> int:
        xy = self.to_point(point)
        try:
            return self._vertices[xy]
        except KeyError:
            index = len(self._vertices)
            self._vertices[xy] = index
            return index

    def add_points(self, points: Iterable[PointLike]) -> list[int]:
        return [self.add_point(point) for point in points]

    def add_segments(
        self, points: Iterable[PointLike], closed: bool = False
    ) -> list[int]:
        indices = self.add_points(points)
        if closed and indices:
            indices.append(indices[0])
        self._segments |= {
            (i, j) if i < j else (j, i) for i, j in pairwise(indices) if i != j
        }
        return indices

    def add_region(self, point: PointLike, attr: float = 0, max_area: float = -1):
        self._regions[self.to_point(point)] = attr, max_area

    def add_regions(
        self, points: Iterable[PointLike], attr: float = 0, max_area: float = -1
    ):
        for point in points:
            self.add_region(point, attr=attr, max_area=max_area)

    def add_hole(self, point: PointLike):
        self._holes.add(self.to_point(point))

    def add_holes(self, points: Iterable[PointLike]):
        for point in points:
            self.add_hole(point)

    def triangulate(self, args: TriangleOptions | str = "") -> TriangleResult:
        args = str(args)

        logger.debug("triangulating %s with args %r …", counts(self), args)

        result = cast(
            dict[str, NDArray[Any]],
            triangle.triangulate(self, str(args or "")),
        )

        logger.debug(
            "triangulating %s with args %r ✔ %s",
            counts(self),
            args,
            counts(result, self),
        )

        return TriangleResult(result)

    @classmethod
    def to_point(cls, point: PointLike) -> tuple[float, float]:
        return point[0], point[1]


@dataclass
class counts:
    data: Mapping[Any, Any]
    prev_data: Mapping[Any, Any] = field(default_factory=dict)

    def __str__(self):
        if not self.data:
            return "nothing"

        def f():
            old_order = {k: i for i, k in enumerate(self.prev_data)}
            for k, v in sorted(
                self.data.items(), key=lambda kv: old_order.get(kv[0], float("+inf"))
            ):
                try:
                    new = len(v)
                    try:
                        old = len(self.prev_data[k])
                        if new != old:
                            yield f"{new} {k} ({new - old:+})"
                    except KeyError:
                        yield f"{new} {k}"
                except TypeError:
                    yield f"? {k}"

        return ", ".join(f())
