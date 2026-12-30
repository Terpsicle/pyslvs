# Pyslvs engine (revived)

[![Test](https://github.com/Terpsicle/pyslvs/actions/workflows/test.yaml/badge.svg)](https://github.com/Terpsicle/pyslvs/actions/workflows/test.yaml)

The solver behind [Pyslvs-UI](https://github.com/Terpsicle/Pyslvs-UI), for planar linkages: positions, motion and synthesis.

> **This is a modified version.** [Yuan Chang (KmolYuan)](https://github.com/KmolYuan/pyslvs) wrote Pyslvs, and last updated it in July 2022.
> This version was modified in December 2026. Please report its problems here, not to the original author.

## What changed

+ It builds with Cython 3 and works with NumPy 2, on Python 3.10 and 3.13.
+ Solver errors were found and fixed by comparing with exact formulas.
+ New: velocity, acceleration and transmission angle from the link equations.

| Check | Before | Now |
|---|---|---|
| Travel limit of a four-bar linkage (iterative solver) | Passed by 0.57° | Exact |
| Difference between the two solvers, all examples¹ | Up to 0.6 mm | Under 10⁻⁷ mm |
| Linkages with two links exactly in line, refused | 578 of 3,000 | 0 of 3,000 |
| Slot position in "Crank lifter" | Up to 33 mm off | Under 10⁻⁷ mm between solvers |

¹ Without "Parallel Linkage", which has two correct shapes after its links line up, and "Slider lifter", which has no crank.

The full list is in the [changelog](changelog.md).

## Install

It is not on PyPI: `pip install pyslvs` gives the original from 2022. You need [Git](https://git-scm.com) and a C++ compiler. On Windows, install "Desktop development with C++" from the [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/).

```bash
git clone --recursive https://github.com/Terpsicle/pyslvs.git
pip install ./pyslvs
```

Only Windows has been tested.

## Example

```python
from pyslvs import example_list, parse_vpoints, t_config, expr_solving

# Get example with name
expr, inputs = example_list("Jansen's linkage (Single)")
# Parse the mechanism expression into a list of joint data
vpoints = parse_vpoints(expr)
# Config joint data and control data for the solver
exprs = t_config(vpoints, inputs)
# Solve the position
result = expr_solving(exprs, vpoints, {pair: 0. for pair in inputs})
# Get the result from joint 7
x, y = result[7]
print(x, y)  # -43.170055 -91.753226
```

The [original documentation](https://pyslvs-ui.readthedocs.io/en/latest/pyslvs-lib/) covers the rest of the library.

## Test

Run this outside of the source folder, so Python uses the installed package:

```bash
mkdir run && cp -r pyslvs/test run/ && cd run
python -m unittest
```

## Credits and license

Original work by Yuan Chang, 2016-2022. This version was made together by Julian Hanks and Claude, an AI coding assistant. Julian set the goals and the design direction, made the decisions and tested the app. Claude wrote the code and the automated tests.

[AGPL-3.0](LICENSE), the same as the original.
