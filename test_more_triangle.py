import logging

import numpy as np
from pytest import LogCaptureFixture, mark, raises

import more_triangle
from more_triangle import TriangleInput, TriangleOptions, counts


@mark.parametrize(
    "opts,args",
    [
        (TriangleOptions(), ""),
        (TriangleOptions(maximum_area=True, attributes=True, planar=True), "paA"),
        (TriangleOptions(maximum_area=False), ""),
        (TriangleOptions(maximum_area=1.23, minimum_angle=True), "qa1.23"),
        (TriangleOptions(refine=True, minimum_angle=23.45), "rq23.45"),
        (TriangleOptions(Delaunay=True), "D"),
        (TriangleOptions(incremental_Delaunay=True), "Di"),
        (TriangleOptions(incremental_Delaunay=True, Delaunay=True), "Di"),
        (TriangleOptions(sweepline_Delaunay=True, Delaunay=True), "DF"),
        (TriangleOptions(convex_hull=True, exact_arithmetic=False), "cX"),
        (TriangleOptions(max_Steiner=5, midpoint_splitting=True), "S5s"),
        (TriangleOptions(max_Steiner=0), "S0"),
        (TriangleOptions(neighbors=True, edges=True), "ne"),
        (TriangleOptions(only_vertical=True, check_consistency=True), "lC"),
    ],
)
def test_options_to_args(opts: TriangleOptions, args: str):
    assert str(opts) == args


def test_input_empty():
    tri = TriangleInput()

    assert not tri


def test_input_len():
    tri = TriangleInput()
    tri.add_point((0, 1))
    tri.add_segments([(2, 3), (4, 5)])

    assert len(tri) == 2


def test_input_points():
    tri = TriangleInput()
    tri.add_points([(0, 0), (0, 1), (1, 0), (1, 1)])

    assert dict(tri) == {
        "vertices": [(0, 0), (0, 1), (1, 0), (1, 1)],
    }


def test_input_duplicated_points():
    tri = TriangleInput()
    tri.add_points([(0, 0), (0, 1), (1, 0), (1, 1)])
    tri.add_points([(0, 0), (0, 1), (1, 0), (1, 1)])

    assert dict(tri) == {
        "vertices": [(0, 0), (0, 1), (1, 0), (1, 1)],
    }


def test_input_segments():
    tri = TriangleInput()
    tri.add_segments([(0, 0), (0, 1), (1, 1), (1, 0)])

    assert dict(tri) == {
        "vertices": [(0, 0), (0, 1), (1, 1), (1, 0)],
        "segments": [(0, 1), (1, 2), (2, 3)],
    }


def test_input_closed_segments():
    tri = TriangleInput()
    tri.add_segments([(0, 0), (0, 1), (1, 1), (1, 0)], closed=True)

    assert dict(tri) == {
        "vertices": [(0, 0), (0, 1), (1, 1), (1, 0)],
        "segments": [(0, 1), (1, 2), (2, 3), (0, 3)],
    }


def test_input_empty_segment():
    tri = TriangleInput()
    tri.add_segments([])

    assert not tri


def test_input_degenerate_segments():
    tri = TriangleInput()
    tri.add_segments([(0, 0), (0, 0), (0, 1), (0, 1), (0, 1), (0, 0)], closed=True)
    tri.add_segments([(2, 2), (2, 2)], closed=True)

    assert dict(tri) == {
        "vertices": [(0, 0), (0, 1), (2, 2)],
        "segments": [(0, 1)],
    }


def test_input_regions():
    tri = TriangleInput()
    tri.add_segments([(0, 0), (0, 1), (1, 0)], closed=True)
    tri.add_region((0.1, 0.2), attr=1)
    tri.add_region((0.3, 0.4), max_area=7)
    tri.add_regions([(0.5, 0.6), (0.7, 0.8)], attr=2, max_area=5)

    assert dict(tri) == {
        "vertices": [(0, 0), (0, 1), (1, 0)],
        "segments": [(0, 1), (0, 2), (1, 2)],
        "regions": [
            (0.1, 0.2, 1, -1),
            (0.3, 0.4, 0, 7),
            *((0.5, 0.6, 2, 5), (0.7, 0.8, 2, 5)),
        ],
    }


def test_input_holes():
    tri = TriangleInput()
    tri.add_segments([(0, 0), (0, 3), (3, 3), (3, 0)], closed=True)
    tri.add_segments([(1, 1), (1, 2), (2, 2), (2, 1)], closed=True)
    tri.add_hole((1.25, 1.5))
    tri.add_hole((1.25, 1.5))
    tri.add_hole((1.5, 1.25))

    assert dict(tri) == {
        "vertices": [(0, 0), (0, 3), (3, 3), (3, 0), (1, 1), (1, 2), (2, 2), (2, 1)],
        "segments": [(0, 1), (1, 2), (0, 3), (2, 3), (6, 7), (4, 5), (5, 6), (4, 7)],
        "holes": [(1.5, 1.25), (1.25, 1.5)],
    }


def test_input_getitem():
    tri = TriangleInput()
    tri.add_segments([(0, 0), (1, 0), (0, 1)], closed=True)
    assert tri["vertices"] == [(0, 0), (1, 0), (0, 1)]


def test_input_getitem_error_invalid():
    tri = TriangleInput()
    with raises(KeyError):
        tri["foobar"]


def test_input_getitem_error_missing():
    tri = TriangleInput()
    with raises(KeyError):
        tri["vertices"]


def test_triangulate(caplog: LogCaptureFixture):
    caplog.set_level(logging.DEBUG, logger=more_triangle.__name__)

    tri = TriangleInput()

    rect = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
    tri.add_segments(rect * [7, 6], True)
    tri.add_segments(rect * [3, 4] + [2, 1], True)
    tri.add_segments(rect * [2, 1] + [1, 3], True)
    tri.add_segments(rect * [2, 1] + [4, 2], True)
    tri.add_region((1, 1), attr=2)
    tri.add_region((4, 4), attr=4)
    tri.add_region((2.5, 3.5), attr=3)
    tri.add_holes([(1.5, 3.5), (5.5, 2.5)])

    res = tri.triangulate(
        TriangleOptions(maximum_area=True, attributes=True, planar=True)
    )

    assert (
        "triangulating 16 vertices, 16 segments, 3 regions, 2 holes with args 'paA' …"
        in caplog.text
    )
    assert (
        "triangulating 16 vertices, 16 segments, 3 regions, 2 holes with args 'paA' ✔"
        " 20 vertices (+4), 24 segments (+8), 20 vertex_markers, 30 triangles, 30 triangle_attributes, 24 segment_markers"
        in caplog.text
    )

    assert res.vertices.shape == (20, 2)
    assert res.vertex_markers.shape == (20, 1)
    assert res.triangles.shape == (30, 3)
    assert res.triangle_attributes.shape == (30, 1)
    assert res.segments.shape == (24, 2)
    assert res.segments_markers.shape == (24, 1)
    assert res.holes.shape == (2, 2)
    assert res.regions.shape == (3, 4)

    assert res.triangles_with_attribute().shape == (28, 3)
    assert res.triangles_with_attribute(4).shape == (10, 3)
    assert res.triangles_with_attribute(2).shape == (16, 3)
    assert res.triangles_with_attribute(lambda attr: attr in (4, 2)).shape == (26, 3)


def test_triangulate_empty(caplog: LogCaptureFixture):
    caplog.set_level(logging.DEBUG, logger=more_triangle.__name__)

    with raises(ValueError):
        TriangleInput().triangulate()

    assert "triangulating nothing with args ''" in caplog.text


def test_counts():
    c = counts(
        {"a": ["a"] * 4, "b": ["b"] * 2, "c": ["c"] * 8, "d": 4},
        {"a": ["a"] * 2, "b": ["b"] * 4},
    )
    assert str(c) == "4 a (+2), 2 b (-2), 8 c, ? d"
