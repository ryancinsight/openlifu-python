from __future__ import annotations

import numpy as np
import pytest

from openlifu import Protocol, Transducer
from openlifu.bf.focal_patterns import Wheel
from openlifu.geo import Point
from openlifu.plan.protocol import OnPulseMismatchAction
from openlifu.plan.target_constraints import TargetConstraints


@pytest.mark.parametrize(("units", "scale", "wheel_units", "radius"), [("m", 0.001, "mm", 1), ("mm", 1, "m", 0.001)])
def test_wheel_frame(units, scale, wheel_units, radius):
    point = Point(id="p", name="Aim", position=np.array([3., 4., 40.])*scale, units=units, dims=("L", "P", "S"))
    center, *spokes = Wheel(distance_units=wheel_units, spoke_radius=radius).get_targets(point)
    assert center.id == "p_center"
    assert center.name == "Aim (Center)"
    assert point.id == "p"
    assert point.name == "Aim"
    for spoke in spokes:
        offset = spoke.get_position(units="mm") - point.get_position(units="mm")
        assert spoke.units == units
        assert spoke.dims == point.dims
        assert np.linalg.norm(offset) == pytest.approx(1)
        assert offset @ point.position == pytest.approx(0)


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"num_spokes": True}, "Number of spokes"),
    ({"num_spokes": 16}, "at most 16"),
    ({"spoke_radius": np.nan}, "Spoke radius must be"),
    ({"spoke_radius": True}, "Spoke radius must be"),
    ({"spoke_radius": np.inf}, "Spoke radius must be"),
    ({"target_pressure": np.inf}, "Target pressure must be"),
    ({"distance_units": "s"}, "requires distance units"),
])
def test_invalid_wheel(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Wheel(**kwargs)


def test_wheel_limit_and_mutation():
    wheel = Wheel(center=False, num_spokes=16)
    assert len({p.id for p in wheel.get_targets(Point())}) == 16
    wheel.center = True
    with pytest.raises(ValueError, match="16"):
        wheel.get_targets(Point())


def test_spoke_constraints_before_simulation():
    protocol = Protocol(focal_pattern=Wheel(), target_constraints=[TargetConstraints(dim="x", units="mm", min=-0.5, max=0.5)])
    with pytest.raises(ValueError, match="not within bounds"):
        protocol.calc_solution(Point(position=[0, 0, 40]), Transducer(), simulate=False, scale=False)


@pytest.mark.parametrize("dims", [("L", "P", "S"), ("x", "x", "z")])
def test_incompatible_constraint_axes(dims):
    protocol = Protocol(focal_pattern=Wheel(), target_constraints=[TargetConstraints(dim="x")])
    with pytest.raises(ValueError, match="Cannot apply constraint"):
        protocol.calc_solution(Point(dims=dims), Transducer(), simulate=False, scale=False)


def test_sequence_rounding_is_private_and_atomic():
    protocol = Protocol(focal_pattern=Wheel())
    foci = protocol.focal_pattern.get_targets(Point())
    with pytest.raises(ValueError, match="Pulse count must be positive"):
        protocol.fix_pulse_mismatch(OnPulseMismatchAction.ROUNDDOWN, foci)
    assert protocol.sequence.pulse_count == 1
    with pytest.raises(ValueError, match="train interval"):
        protocol.fix_pulse_mismatch(OnPulseMismatchAction.ROUNDUP, foci)
    assert protocol.sequence.pulse_count == 1
    protocol.sequence.pulse_train_interval = 5
    seq = protocol._sequence_for_foci(OnPulseMismatchAction.ROUNDUP, foci)
    assert seq.pulse_count == 5
    assert protocol.sequence.pulse_count == 1
    with pytest.raises(ValueError, match="no foci"):
        protocol._sequence_for_foci(OnPulseMismatchAction.ROUNDUP, [])
