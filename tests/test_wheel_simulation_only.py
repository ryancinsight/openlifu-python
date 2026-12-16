from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from openlifu.io import LIFUInterface
from openlifu.plan.solution import Solution, has_multiple_foci


@pytest.mark.parametrize("solution", [
    {"foci": [{}, {}]},
    {"delays": [[0., 0.], [0., 0.]]},
    {"apodizations": np.ones((5, 2)), "foci": [{}]},
    Solution(delays=np.zeros((2, 3)), apodizations=np.ones((2, 3))),
])
def test_no_device_calls_or_state_changes(solution):
    # Exercise the production entry point without constructing a device or opening a port.
    interface = Mock(spec=LIFUInterface)
    interface.check_solution = LIFUInterface.check_solution.__get__(interface)
    before = set(vars(interface))
    with pytest.raises(ValueError, match="simulation only"):
        LIFUInterface.set_solution(interface, solution)
    assert set(vars(interface)) == before
    assert interface.mock_calls == []


@pytest.mark.parametrize("rows", [[0., 0.], [[0., 0.]]])
def test_single_focus_layouts(rows):
    assert not has_multiple_foci({"foci": [{}], "delays": rows, "apodizations": rows})
