from __future__ import annotations

import numpy as np
import pytest
from xarray import DataArray, Dataset

from openlifu.plan.solution_analysis import (
    calc_dist_from_focus,
    find_centroid,
    get_focus_matrix,
    get_gridded_transformed_coords,
    get_mask,
    get_offset_grid,
)


@pytest.fixture()
def example_xarr() -> DataArray:
    rng = np.random.default_rng(147)
    return Dataset(
            {
                'p': DataArray(
                    data=rng.random((3, 2, 3)),
                    dims=["x", "y", "z"],
                    attrs={'units': "Pa"}
                )
            },
            coords={
                'x': DataArray(dims=["x"], data=np.linspace(0, 1, 3), attrs={'units': "mm"}),
                'y': DataArray(dims=["y"], data=np.linspace(0, 1, 2), attrs={'units': "mm"}),
                'z': DataArray(dims=["z"], data=np.linspace(0, 1, 3), attrs={'units': "mm"})
            }
        )

def test_offset_grid(example_xarr: Dataset):
    """Test that the distance grid from the focus point is correct."""
    expected = np.array([
        [[[ 0. ,  0. , -1. ],
         [ 0. ,  0. , -0.5],
         [ 0. ,  0. ,  0. ]],

        [[ 0. ,  1. , -1. ],
         [ 0. ,  1. , -0.5],
         [ 0. ,  1. ,  0. ]]],


       [[[ 0.5,  0. , -1. ],
         [ 0.5,  0. , -0.5],
         [ 0.5,  0. ,  0. ]],

        [[ 0.5,  1. , -1. ],
         [ 0.5,  1. , -0.5],
         [ 0.5,  1. ,  0. ]]],


       [[[ 1. ,  0. , -1. ],
         [ 1. ,  0. , -0.5],
         [ 1. ,  0. ,  0. ]],

        [[ 1. ,  1. , -1. ],
         [ 1. ,  1. , -0.5],
         [ 1. ,  1. ,  0. ]]]])
    offset = get_offset_grid(example_xarr, [0.0, 0.0, 1.0], as_dataset=False)

    np.testing.assert_almost_equal(offset, expected)


def test_oblique_grid_and_distances_match_homogeneous_transform():
    # Enough points to span multiple blocks, including a shorter final block.
    axes = [np.array([5., 2., 1., -1., -4.], dtype=np.float32),
            np.linspace(-4, 3, 80), np.arange(100)]
    field = DataArray(np.zeros((5, 80, 100)), coords=dict(zip(("a", "b", "c"), axes)))
    field.coords["a"].attrs["units"] = "mm"
    focus, origin = [1.25, -0.75, 2.], [-3., 1., -1.]
    matrix = get_focus_matrix(focus, origin)
    homogeneous = np.stack([*np.meshgrid(*axes, indexing="ij"), np.ones(field.shape)], axis=-1)
    expected = (np.linalg.inv(matrix) @ homogeneous.reshape(-1, 4).T).T[:, :3].reshape(*field.shape, 3)
    grid = get_gridded_transformed_coords(field, matrix)
    for i, dim in enumerate(field.dims):
        assert grid[f"d_{dim}"].dims == field.dims
        np.testing.assert_allclose(grid[f"d_{dim}"], expected[..., i], atol=1e-13)
    assert grid.coords["a"].identical(field.coords["a"])

    ratio = (1., 2., 3.)
    expected_dist = np.sqrt(np.sum((expected / ratio)**2, axis=-1))
    dist = calc_dist_from_focus(field, focus, origin, ratio)
    assert dist.dims == field.dims
    assert dist.coords["a"].identical(field.coords["a"])
    np.testing.assert_allclose(dist, expected_dist, atol=1e-13)
    np.testing.assert_array_equal(calc_dist_from_focus(field, focus, origin, ratio, as_dataarray=False), dist)


@pytest.mark.parametrize(("operator", "expected"), [
    ("<", [False, True, False]), ("<=", [True, True, True]),
    (">", [False, False, False]), (">=", [True, False, True]),
])
def test_mask_boundary_on_singleton_axes(operator, expected):
    field = DataArray(np.zeros((3, 1, 1)), coords={"x": [-2., 0., 2.], "y": [0.], "z": [1.]})
    mask = get_mask(field, [0., 0., 1.], 1., aspect_ratio=(2., 1., 1.), operator=operator)
    np.testing.assert_array_equal(mask.to_numpy()[:, 0, 0], expected)


@pytest.mark.parametrize("units", [None, "mm"])
def test_weighted_centroid_on_nonuniform_grid(units):
    field = DataArray(
        np.array([[[np.nan, 2.], [1., 3.], [4., 0.]], [[1., 8.], [0., 2.], [1., 5.]]], dtype=np.float32),
        coords={
            "x": ("x", [0.01, 0.02], {"units": "m"}),
            "y": ("y", [7., 2., -8.], {"units": "mm"}),
            "z": ("z", [-1., 4.], {"units": "cm"}),
        },
    )
    axes = np.meshgrid(*(field.coords[d] for d in field.dims), indexing="ij")
    weights = np.where(field > 2., field, 0.)
    expected = np.array([np.average(axis, weights=weights) for axis in axes])
    if units == "mm":
        expected *= [1000, 1, 10]
    np.testing.assert_allclose(find_centroid(field, 2., units), expected)


def test_centroid_of_line_and_empty_region():
    line = DataArray([1., 2., 3.], coords={"x": [5., 6., 10.]})
    np.testing.assert_allclose(find_centroid(line, 1., None), [8.4])
    assert np.isnan(find_centroid(line, 3., None)).all()
