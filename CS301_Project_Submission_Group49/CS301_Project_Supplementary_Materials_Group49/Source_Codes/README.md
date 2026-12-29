# CS301 Project – Minimum Area Polygonization (MAP)

Group members: Safiye Nur Narman, Fethiye Ebrar Güçlü, İdil Sunar

Python 3.10+ with `numpy`, `scipy`, `matplotlib`, `pandas`, `pytest`, `coverage`.

```
pip install numpy scipy matplotlib pandas pytest coverage
```

| File | Content | Report section |
|---|---|---|
| `geometry.py` | exact predicates (orientation, crossing), shoelace area, convex hull, simplicity check, general-position check | – |
| `generator.py` | parametric random instance generator `generate_instance(n, coord_max, seed)` | 4 |
| `brute_force.py` | exact backtracking algorithm `brute_force_map(points)` | 2.1, 3.1 |
| `heuristic.py` | Greedy Max-Triangle Carving (GMTC) `greedy_carving(points)` + repair phase | 2.2, 3.2 |
| `baseline.py` | star-shaped polygonization (comparison baseline only) | 6 |
| `run_performance.py` | running-time experiment (90% CI, b/a < 0.1, log-log fit) | 5 |
| `run_quality.py` | quality experiment (ratio to brute-force optimum, ratio to hull) | 6 |
| `run_mass_validation.py` | mass random validation (2000 instances) | Table 2 |
| `test_heuristic.py` | functional tests (black-box, oracle, metamorphic, white-box) | 7 |
| `plot_examples.py` | example figures | 1.4, 2.2, 8 |

## Reproduce everything

```
python run_performance.py          # ~12 min, writes ../Experiment_Results/performance
python run_quality.py              # ~8 min,  writes ../Experiment_Results/quality
python run_mass_validation.py
python plot_examples.py            # writes ../Experiment_Results/figures
python -m coverage run --branch --include=heuristic.py,geometry.py -m pytest -v test_heuristic.py
python -m coverage report -m
```

Quick use:

```python
from generator import generate_instance
from heuristic import greedy_carving
from brute_force import brute_force_map
from geometry import twice_area

P = generate_instance(10, seed=1)
order = greedy_carving(P)          # vertex order of a simple polygon
opt_order, opt2 = brute_force_map(P)
print(twice_area(P, order) / 2, opt2 / 2)
```

All seeds are fixed, so every number in the report can be reproduced
(running times depend on the machine).
