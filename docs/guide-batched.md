# Many structures in one call

Thousands of single points on small structures are fastest when many of them go through the model in one call.

Every call on a GPU has a fixed cost. With the S model on a B200, one call for a water cell of 96 atoms takes 0.33 ms and one for 1,536 atoms takes 0.49 ms. Independent systems evaluated in one call share that cost. Time for 32 structures in one call, against 32 calls one after the other (S, B200):

| atoms per structure | 96 | 768 | 3072 | 9216 |
|---|---|---|---|---|
| speed-up | 10.9x | 4.5x | 1.7x | 1.2x |

From a few thousand atoms on, one structure already fills the GPU and the gain is small.

```python title="batched.py"
import numpy as np
from ase.build import bulk
from ilmlip.batched import BatchedModel

structures = []
for a in (3.55, 3.60, 3.65):
    atoms = bulk("Cu", a=a, cubic=True).repeat(2)
    atoms.rattle(0.05, seed=0)
    structures.append(atoms)

results = BatchedModel("OAM-S-omat").compute(structures)
for r in results:
    print(r["energy"], r["forces"].shape)
```

`compute` returns one dictionary per structure, with energy, forces and stress. Use it for thousands of single points. `BatchedModel` takes a model name or a checkpoint file; its arguments are in the [reference](reference.html#batchedmodel).
