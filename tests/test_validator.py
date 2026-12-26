from __future__ import annotations

import math
from collections.abc import Callable
from enum import Enum

import numpy as np
import pytest

from parameter_validator import MAX_SEED, ParameterValidator


class Color(Enum):
    RED = "red"


Check = Callable[..., None]


@pytest.mark.parametrize(
    ("check", "valid"),
    [
        (ParameterValidator.require_booleans, [True, False, np.True_]),
        (ParameterValidator.require_integers, [0, -3, np.int64(7), None]),
        (
            ParameterValidator.require_real_numbers,
            [0, 1.5, np.float32(2.0), math.inf, -math.inf],
        ),
        (ParameterValidator.require_finite_numbers, [0, -1.5, np.float64(3.0)]),
        (ParameterValidator.require_open_unit_interval, [0.05, 0.5, np.float64(0.999)]),
        (ParameterValidator.require_seeds, [None, 0, MAX_SEED, np.uint32(5)]),
        (ParameterValidator.require_job_counts, [None, 1, 8, -1, -2]),
    ],
)
def test_valid_values_pass(check: Check, valid: list[object]) -> None:
    for value in valid:
        check(value=value)


@pytest.mark.parametrize(
    ("check", "invalid", "error"),
    [
        (ParameterValidator.require_booleans, [1, 0, "true", None], TypeError),
        (
            ParameterValidator.require_integers,
            [True, np.True_, 2.0, 2.5, "3"],
            TypeError,
        ),
        (ParameterValidator.require_real_numbers, [True, None, "1.0", 1j], TypeError),
        (
            ParameterValidator.require_real_numbers,
            [math.nan, np.float64("nan")],
            ValueError,
        ),
        (ParameterValidator.require_finite_numbers, [False, None], TypeError),
        (
            ParameterValidator.require_finite_numbers,
            [math.nan, math.inf, -math.inf],
            ValueError,
        ),
        (ParameterValidator.require_open_unit_interval, [True, None], TypeError),
        (
            ParameterValidator.require_open_unit_interval,
            [0, 1, 0.0, 1.0, -0.1, math.nan],
            ValueError,
        ),
        (ParameterValidator.require_seeds, [True, 1.0], TypeError),
        (ParameterValidator.require_seeds, [-1, MAX_SEED + 1], ValueError),
        (ParameterValidator.require_job_counts, [True, 1.0], TypeError),
        (ParameterValidator.require_job_counts, [0], ValueError),
    ],
)
def test_invalid_values_are_rejected_with_the_parameter_name(
    check: Check, invalid: list[object], error: type[Exception]
) -> None:
    for value in invalid:
        with pytest.raises(error, match="^n_things "):
            check(n_things=value)


def test_instances() -> None:
    ParameterValidator.require_instances(Color, color=Color.RED)
    with pytest.raises(TypeError, match="color must be a Color"):
        ParameterValidator.require_instances(Color, color="red")


def test_every_value_is_checked() -> None:
    with pytest.raises(TypeError, match="second"):
        ParameterValidator.require_integers(first=1, second=1.5)
