from __future__ import annotations

import numpy as np
import pytest
import xarray as xa

from openlifu import Point, Protocol, Sequence, SimSetup, Transducer
from openlifu.bf.focal_patterns import Wheel
from openlifu.plan.solution import Solution
from openlifu.sim.kwave_if import _pulse_window, get_kgrid


def grid(**kwargs):
    return get_kgrid(SimSetup().get_coords(), **kwargs)


def test_short_solver_limits_allocated_samples():
    g = grid(dt=1e-7, t_end=5e-6)
    used, timing = _pulse_window(g, 1e6, 1e8, [0, 1e-6], 5e-6, 1e-4, False, None)
    assert used == pytest.approx(4)
    assert timing["source_samples"] == 40
    assert timing["partial_field"] == 1


def test_aggregate_carries_preview_flag(mocker):
    protocol = Protocol()
    mocker.patch.object(protocol, "beamform", return_value=(np.zeros(1), np.ones(1)))
    ds = xa.Dataset({key: ("focal_point_index", [1.]) for key in ("p_min", "p_max", "intensity", "partial_field")})
    mocker.patch.object(Solution, "simulate", return_value=ds)
    mocker.patch.object(Solution, "analyze", return_value=None)
    _, aggregate, _ = protocol.calc_solution(Point(), Transducer(), params=xa.Dataset(), scale=False)
    assert aggregate.attrs["partial_field"] == aggregate.p_min.attrs["partial_field"] == 1


def test_aggregate_copies_only_retained_data(mocker, monkeypatch):
    protocol = Protocol(focal_pattern=Wheel(num_spokes=1), sequence=Sequence(pulse_count=2, pulse_train_interval=0))
    mocker.patch.object(protocol, "beamform", return_value=(np.zeros(1), np.ones(1)))
    ds = xa.Dataset(
        {key: (("focal_point_index", "x"), [[1., 4.], [3., 2.]]) for key in ("p_min", "p_max", "intensity")},
        coords={"x": [0., 1.]},
        attrs={"metadata": {"source": "original"}},
    )
    ds["retained"] = ("x", [5., 6.])
    mocker.patch.object(Solution, "simulate", return_value=ds)
    mocker.patch.object(Solution, "analyze", return_value=None)
    original_deepcopy = xa.Dataset.__deepcopy__

    def check_deepcopy(obj, memo):
        assert obj is not ds, "Aggregation copied the full per-focus dataset"
        return original_deepcopy(obj, memo)

    monkeypatch.setattr(xa.Dataset, "__deepcopy__", check_deepcopy)
    _, aggregate, _ = protocol.calc_solution(Point(), Transducer(), params=xa.Dataset(), scale=False)
    assert "focal_point_index" not in aggregate.dims
    np.testing.assert_array_equal(aggregate.p_min, [3., 4.])
    np.testing.assert_array_equal(aggregate.p_max, [3., 4.])
    np.testing.assert_array_equal(aggregate.intensity, [2., 3.])
    aggregate.retained.data[0] = 0.
    aggregate.attrs["metadata"]["source"] = "modified"
    assert ds.retained.data[0] == 5.
    assert ds.attrs["metadata"]["source"] == "original"


def test_independent_time_controls():
    assert grid(dt=1e-7).dt == pytest.approx(1e-7)
    fixed = grid(t_end=5e-4)
    assert fixed.Nt * fixed.dt == pytest.approx(5e-4, abs=fixed.dt)
    with pytest.raises(ValueError, match="Invalid simulation timing"):
        grid(dt=np.nan)


@pytest.mark.parametrize("preview", [None, 16])
def test_window_includes_delay_and_propagation(preview):
    g = grid(dt=2e-7)
    used, timing = _pulse_window(g, 155000, 372, [0, 1.5e-5], 0, 1e-4, True, preview)
    assert timing["partial_field"] == int(preview is not None)
    assert timing["requested_cycles"] == 372
    assert timing["source_cycles"] == pytest.approx(preview or 372, abs=0.02)
    assert g.Nt * g.dt >= (used / 155000 + 1.5e-5 + 1e-4 - 2*g.dt)
    assert timing["solver_steps"] == g.Nt


@pytest.mark.parametrize("preview", [None, 0, True, 373, 2.5])
def test_no_silent_truncation(preview):
    message = "Simulation window is too short" if preview is None else "preview_cycles must be"
    with pytest.raises(ValueError, match=message):
        _pulse_window(grid(t_end=1e-5), 155000, 372, [0], 1e-5, 1e-4, True, preview)
