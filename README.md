# ParameterValidator

## Overview

ParameterValidator (`parameter_validator`) checks parameter values at runtime. Python does not enforce annotations, so a settings class built directly in code, from a config file or by any other route can receive values of the wrong type, and range comparisons do not catch them: booleans and non-integers pass integer ranges, NaN compares false to everything, and any value has a truth value. Each check takes values by parameter name and raises an error that names the parameter.

| Check | Accepts | Rejects with |
| --- | --- | --- |
| `require_booleans` | `bool`, NumPy bools | `TypeError` |
| `require_integers` | Integers and None; not booleans | `TypeError` |
| `require_real_numbers` | Real numbers, infinities included; not booleans | `TypeError`, `ValueError` for NaN |
| `require_finite_numbers` | Finite real numbers | `TypeError`, `ValueError` for NaN or infinity |
| `require_open_unit_interval` | Real numbers in (0, 1) | `TypeError`, `ValueError` |
| `require_instances` | Instances of a given type, such as an Enum | `TypeError` |
| `require_seeds` | None and integers in [0, `MAX_SEED`] | `TypeError`, `ValueError` |
| `require_job_counts` | None and non-zero integers | `TypeError`, `ValueError` for 0 |

Value ranges that carry meaning, such as `n_splits >= 2`, stay in the settings class that owns them.

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/ParameterValidator.git
```

## Usage

```python
from dataclasses import dataclass

from parameter_validator import ParameterValidator


@dataclass(frozen=True)
class KFoldParameters:
    n_splits: int = 5
    random_state: int | None = 0
    n_jobs: int | None = None

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(n_splits=self.n_splits)
        ParameterValidator.require_seeds(random_state=self.random_state)
        ParameterValidator.require_job_counts(n_jobs=self.n_jobs)
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2")
```

## Components

| Component | Description |
| --- | --- |
| [src/parameter_validator/](src/parameter_validator/README.md) | The package. |
| [tests/](tests/README.md) | Unit tests. |
