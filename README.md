# sigmasim

Oracle studies of FCI when feedback loops and selection bias occur together.

FCI is proven sound for cyclic models without selection (Mooij and Claassen, 2020) and for acyclic models with selection (Zhang, 2008). Yao and Mooij (2025) gave the graph theory for the combined case (sigma-MAGs) but no algorithm. This package asks, with exact independence answers, whether FCI's marks stay true when both occur.

## Install

```
pip install -e ".[test]"
pytest
```

To run the notebooks and the figure scripts in `experiments/` as well:

```
pip install -e ".[test,notebooks]"
```

Notebook 04 also needs R with the `pcalg` and `jsonlite` packages.

## Modules

| Module | What it holds |
| --- | --- |
| `graph` | Directed mixed graph with observed, latent and selection nodes; components; ancestors |
| `separation` | sigma-separation, d-separation, acyclification |
| `oracle` | Cached exact oracle over observed nodes, always conditioning on S |
| `generate` | Seeded random cyclic graphs for each design cell |
| `pag` | Partial ancestral graph (pcalg mark codes), JSON and Tetrad text export |
| `fci` | FCI: stable skeleton, Possible-D-SEP, Zhang's rules R0 to R10; takes any test |
| `check` | Mark and adjacency soundness against the generating graph |
| `sigma_mag` | The true sigma-MAG given S (Yao and Mooij, 2025, Definition 5), its m-separation (Definition 6), and validation against Theorem 2 |
| `study` | Grid of supported design cells; resumable runner writing one JSON line per graph |
| `draw` | Graphviz DOT text for generating graphs, PAGs and sigma-MAGs |
| `equivalence` | Brute-force Markov equivalence classes of small sigma-MAGs, with upper and lower bounds, for measuring FCI's completeness |
| `reference` | Exports exact oracle answers for pcalg or Tetrad and compares their output with the package's |
| `scm` | Structural causal models with cycles, sampled at equilibrium (linear, tanh or sine links) |
| `citests` | RCoT, a nonparametric conditional-independence test (Strobl, Zhang and Visweswaran, 2019) |
| `finite` | FCI on simulated data with a statistical test, scored against the graph |
| `loops` | How often a test detects the dependencies that only sigma-separation implies |
| `loop_information` | How strong those dependencies are, their bound from the loop gain, and the power of a test that knows the model (derivation in [`docs/loop_gain_bound.md`](docs/loop_gain_bound.md)) |
| `jci` | Context variables and background marks for Joint Causal Inference (Mooij, Magliacane and Claassen, 2020) |
| `assumptions` | Adds one correct or one wrong background assertion to FCI and scores the effect |

One detail matters for anyone reusing `m_separated`: in a sigma-MAG an arrowhead may point into a node that also has an undirected edge, and a walk through a *-> b -- c (or a -- b <-* c) is blocked. Ordinary MAG m-separation leaves that walk open and gets cyclic graphs wrong.

## Example

```python
import numpy as np
from sigmasim import Oracle, check, fci, random_graph

g = random_graph(np.random.default_rng(1), n_obs=7, cycles="c3", n_latent=1, selection="on_cycle")
oracle = Oracle(g)            # exact sigma-separation, conditioning on S
pag = fci(g.observed, oracle)
print(pag)
print(check(pag, g, oracle).summary())
```

## Dependencies and license

The package needs only Python 3.11+ and NumPy. networkx is used by the tests only. Tetrad and pcalg serve as outside reference checks from notebooks and are never imported by the package. MIT license.
