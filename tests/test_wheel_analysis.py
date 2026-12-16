from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from openlifu import Point, Pulse, Sequence, Solution
from openlifu.plan.solution_analysis import get_beamwidth


def example(n, count):
    return Solution(foci=[Point() for _ in range(n)], pulse=Pulse(duration=0.004),
                    sequence=Sequence(pulse_count=count, pulse_interval=0.01, pulse_train_interval=0.))


def test_disjoint_fields_are_averaged_before_spatial_max():
    sol = example(5, 10)
    data = xr.DataArray(np.eye(5), dims=["x", "focal_point_index"], attrs={"units": "W/cm^2"})
    averaged = sol.get_ita(data)
    assert averaged.dims == ("x",)
    assert averaged.attrs["units"] == "mW/cm^2"
    np.testing.assert_allclose(averaged, 80)
    np.testing.assert_array_equal(data, np.eye(5))
    with pytest.raises(ValueError, match="one field per focus"):
        sol.get_ita(data.isel(focal_point_index=0))


def test_partial_cycle_reordered_labels_and_single_focus():
    data = xr.DataArray([1., 3.], coords={"focal_point_index": [1, 0]}, attrs={"units": "W/cm^2"})
    assert example(2, 3).mean_intensity(data).item() == pytest.approx(7 / 3)
    assert example(1, 1).get_ita(data[1:]).item() == pytest.approx(1200)
    assert example(1, 1).get_ita(data[1]).item() == pytest.approx(1200)
    data[0] = np.nan
    assert np.isnan(example(2, 2).mean_intensity(data).item())


def test_first_interpolated_crossings_and_missing_bounds():
    x = np.arange(-5., 6.)
    field = xr.DataArray(np.broadcast_to((5 - abs(x))[:, None, None], (11, 3, 3)),
                         coords={"x": x, "y": [-1., 0., 1.], "z": [9., 10., 11.]})
    assert get_beamwidth(field, [-1, 0, 10], "x", 4., origin=[-1, 0, 0],
                         min_offset=-4., max_offset=4.) == pytest.approx(2.)
    for window in (4., 17.):
        assert get_beamwidth(field, [0, 0, 10], "x", 2.6, min_offset=-window,
                             max_offset=window) == pytest.approx(4.8)
    assert np.isnan(get_beamwidth(field, [0, 0, 10], "x", 2.6, min_offset=-1., max_offset=4.))
