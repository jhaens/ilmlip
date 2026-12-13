# Path-integral MD with i-PI

In a path-integral run, each step needs the forces of all beads. Since [i-PI](https://ipi-code.org/) 3.3 it can hand the model all of them in one call (`<batch_size>`), and the ILMlip driver evaluates them together on the GPU. For 32 beads of 64 water molecules, a step takes 4.96 ms instead of 25.4 ms with one call per bead (5.1x; S model, B200).

```sh
pip install "ipi>=3.3"
cd examples/ipi
i-pi pimd.xml          # 64 water molecules, 32 beads, 300 K
```

`examples/ipi/driver.py` is a three-line file that loads `ilmlip.ipi`. Copy it to your own folder, and do not name it `ipi.py`: that would hide i-PI's own package. The model is set in `pimd.xml`:

- `<batch_size>` is the number of beads.
- `pbc="False"` makes i-PI pass unwrapped positions, so the neighbour lists last longer. The model applies the periodic boundaries itself.
- `<parameters>` takes `template` (a structure file with the species and boundary conditions; positions and cell come from i-PI) and `model` (a pretrained name or a `model.pt`). Optional keys are `dtype`, `kernels`, `skin`, `charge`, `spin` and `stress`. Use `stress=False` for NVT with a model that has no stress.

To run the model in a separate process, or on another node, replace the `<ffdirect>` block by a socket forcefield and start the driver on its own:

```sh
i-pi pimd.xml &
i-pi-py_driver -m custom -P driver.py -u -a model -o template=water.xyz,model=OAM-S-omat
```

The socket block is `<ffsocket name="model" mode="unix" pbc="False"> <address> model </address> <batch_size> 32 </batch_size> </ffsocket>`. The beads may then arrive in any order; the driver matches each to the neighbour list it had before.

> **Example** `examples/ipi/` needs a GPU.
