# Performance

Speeds of ILMlip S in molecular dynamics, an estimate of how long a run takes, and the Matbench Discovery results.

<p class="w-figures">
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/speed-gpu-dark.svg"><img src="assets/speed-gpu-light.svg" alt="MD speed against system size on one NVIDIA B200" width="400"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/speed-cpu-dark.svg"><img src="assets/speed-cpu-light.svg" alt="MD speed against system size on a laptop, 2 cores" width="400"></picture>
</p>

## How we measured

The speed is atom-steps per second: atoms times MD steps, divided by the wall time. Every run is MD of fcc Cu through ASE (NVE) at one system size. The GPU is one NVIDIA B200 (host AMD EPYC 9555), with JAX, the fused kernels and tf32; the lines end where the GPU memory runs out. The CPU is two performance cores of an Intel Core Ultra 5 125U laptop, one thread each, with the C++ engine.

Small systems do not fill the GPU, so its speed rises up to about 100,000 atoms and then stays flat. On the CPU it is flat from about 100 atoms.

## Speed on GPU and CPU

Click a column header to sort. The data is [speed.json](assets/speed.json).

<div data-widget="speed-table"><p>The table needs JavaScript. The data is in <a href="assets/speed.json">speed.json</a>.</p></div>

On the GPU, S runs 152,170 atom-steps per second at 48 atoms, 18,253,147 at 100,000 atoms and 11,965,578 at 10 million. On the laptop it runs 82,175 at 48 atoms and about 91,000 to 93,500 from 500 atoms upward.

## How long can I run?

The slider sets the system size; the plot shows how many MD steps fit into a wall time and how much MD time that is at 1 fs per step.

<div class="estimate"></div>

These are rough estimates, interpolated between a few measured sizes; values above 100,000 atoms on the laptop are extrapolated. The GPU is a B200 180 GB; [MACE-MP-0 small](https://github.com/ACEsuit/mace) ran in float32 and ran out of memory above 50,000 atoms. Other systems, densities, integrators, thermostats, output and the load of the machine change the speed, and speed says nothing about accuracy. Measure your own system before you plan a long run.

## Accuracy

On the full test set of Matbench Discovery, the `-mpa` models reach these F1 scores:

| model | F1 |
|---|---|
| `OAM-S-mpa` | 0.793 |
| `OAM-XL-mpa` | 0.900 |
| `OAM-XXL-mpa` | 0.916 |

Errors per size, dataset and level of theory are in the [paper](https://arxiv.org/abs/2611.33538). To measure the errors of a model on your own data, see `ilmlip.evaluate` in the [reference](reference.html#evaluate).
