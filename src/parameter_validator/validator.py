"""ParameterValidator, runtime checks of parameter values that annotations and range comparisons do not enforce."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np

MAX_SEED: int = 2**32 - 1
"""Largest seed that NumPy, scikit-learn and the standard library all accept."""


class ParameterValidator:
    """
    Runtime checks of parameter values that annotations and range comparisons do not enforce.

    Python does not enforce annotations, so a settings class built directly in code, from a
    config file or by any other route can receive values of the wrong type. Range
    comparisons do not catch them: booleans and non-integers pass integer ranges, NaN
    compares false to everything, and any value has a truth value. Each check takes
    values by parameter name so that errors name the parameter.
    """

    @staticmethod
    def require_booleans(**values: object) -> None:
        """
        Check that values are booleans.

        Parameters
        ----------
        **values : object
            The values by parameter name.

        Raises
        ------
        TypeError
            If a value is neither a bool nor a NumPy bool.
        """
        for name, value in values.items():
            if not isinstance(value, bool | np.bool_):
                raise TypeError(f"{name} must be a boolean, got {value!r}")

    @staticmethod
    def require_integers(**values: object) -> None:
        """
        Check that values are integers, or None for optional parameters.

        Parameters
        ----------
        **values : object
            The values by parameter name.

        Raises
        ------
        TypeError
            If a value is neither None nor an integer; booleans are rejected.
        """
        for name, value in values.items():
            if value is not None and not ParameterValidator._is_integer(value):
                raise TypeError(f"{name} must be an integer, got {value!r}")

    @staticmethod
    def require_real_numbers(**values: object) -> None:
        """
        Check that values are real numbers other than NaN; infinities pass.

        Parameters
        ----------
        **values : object
            The values by parameter name.

        Raises
        ------
        TypeError
            If a value is not a real number; booleans are rejected.
        ValueError
            If a value is NaN.
        """
        for name, value in values.items():
            if math.isnan(ParameterValidator._real(name, value)):
                raise ValueError(f"{name} must not be NaN")

    @staticmethod
    def require_finite_numbers(**values: object) -> None:
        """
        Check that values are finite real numbers.

        Parameters
        ----------
        **values : object
            The values by parameter name.

        Raises
        ------
        TypeError
            If a value is not a real number; booleans are rejected.
        ValueError
            If a value is NaN or infinite.
        """
        for name, value in values.items():
            if not math.isfinite(ParameterValidator._real(name, value)):
                raise ValueError(f"{name} must be finite, got {value!r}")

    @staticmethod
    def require_open_unit_interval(**values: object) -> None:
        """
        Check that values are real numbers in (0, 1), such as significance levels and proportions.

        Parameters
        ----------
        **values : object
            The values by parameter name.

        Raises
        ------
        TypeError
            If a value is not a real number; booleans are rejected.
        ValueError
            If a value is outside (0, 1).
        """
        for name, value in values.items():
            if not 0 < ParameterValidator._real(name, value) < 1:
                raise ValueError(f"{name} must be in (0, 1), got {value!r}")

    @staticmethod
    def require_instances(expected: type, **values: object) -> None:
        """
        Check that values are instances of a type, such as an Enum.

        Parameters
        ----------
        expected : type
            The required type.
        **values : object
            The values by parameter name.

        Raises
        ------
        TypeError
            If a value is not an instance of the type.
        """
        for name, value in values.items():
            if not isinstance(value, expected):
                raise TypeError(f"{name} must be a {expected.__name__}, got {value!r}")

    @staticmethod
    def require_seeds(**values: object) -> None:
        """
        Check that values are random seeds every common generator accepts, or None for fresh randomness.

        Parameters
        ----------
        **values : object
            The values by parameter name.

        Raises
        ------
        TypeError
            If a value is neither None nor an integer; booleans are rejected.
        ValueError
            If a value is outside [0, 2**32 - 1].
        """
        ParameterValidator.require_integers(**values)
        for name, value in values.items():
            if isinstance(value, Integral) and not 0 <= int(value) <= MAX_SEED:
                raise ValueError(f"{name} must be in [0, {MAX_SEED}], got {value!r}")

    @staticmethod
    def require_job_counts(**values: object) -> None:
        """
        Check that values are numbers of parallel jobs: None for one job, positive counts, or negative counts back from all CPUs.

        Parameters
        ----------
        **values : object
            The values by parameter name.

        Raises
        ------
        TypeError
            If a value is neither None nor an integer; booleans are rejected.
        ValueError
            If a value is 0.
        """
        ParameterValidator.require_integers(**values)
        for name, value in values.items():
            if value == 0:
                raise ValueError(
                    f"{name} must not be 0; use None for one job or -1 for all CPUs"
                )

    @staticmethod
    def _is_integer(value: object) -> bool:
        return not isinstance(value, bool | np.bool_) and isinstance(value, Integral)

    @staticmethod
    def _real(name: str, value: object) -> float:
        if isinstance(value, bool | np.bool_) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number, got {value!r}")
        return float(value)
