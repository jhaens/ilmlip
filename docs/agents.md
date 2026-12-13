# For agents

A coding agent that writes ILMlip scripts tends to get some facts wrong, because ILMlip differs from the usual habits around interatomic potentials, MD and ASE: model names, charge and spin, which engine runs, the defaults of fine-tuning and training. The block below lists those facts in a form an agent can use.

Paste it into the instructions file of your agent (`CLAUDE.md`, `AGENTS.md` and similar). The agent then works from these facts instead of general knowledge. Everything else is in the [reference](reference.html).

```text
ILMlip: facts that differ from typical MLIP/MD conventions; prefer them.

MODELS
- load_calculator("OAM-S-omat"): pretrained names, case-insensitive;
  python -m ilmlip.pretrained lists them. Do not invent names. Only
  OAM-S-omat is in umlip/ of a clone, the others download on first use
  (offline: python -m ilmlip.pretrained NAME beforehand).
- Sizes XS..XXL, S is a good start. OAM-<size>-omat: inorganic MD.
  OAM-<size>-mpa: Materials Project energies (phase diagrams, Matbench).
  MATPES-{PBE,r2SCAN}-<size>. OMOL-<size> (XS-XL): molecules.
  SOLIDACID-<size> (S-L).
- Same cost, often better (average of ten runs): OAM-L-mpa-WiSE10,
  OAM-L-omat-WiSE10, OAM-XXL-mpa-WiSE10.
- Uncertainty: OAM-L-mpa-committee, OAM-L-omat-committee (5x cost);
  calc.results gets energy_std, forces_std, force_dev (per atom),
  max_force_dev, member_energies; calc.members are the members.
- OMOL-* only: load_calculator("OMOL-S", charge=1, spin=2), fixed for
  the calculator; spin is the MULTIPLICITY 2S+1 (default 1);
  atoms.info["charge"/"spin"] must match or be absent. Other models
  raise ValueError when charge or spin is given at all (also 0, 1).
- No stress: OMOL-*, SOLIDACID-* (get_stress raises, no NPT); a fine-
  tune has stress if its foundation or its data had it.
- Langevin, Bussi, Andersen: pass rng=np.random.default_rng() (ASE's
  legacy generator costs as much per step as the model).

ENGINES
- Default: the first that runs of JAX on a GPU, PyTorch on a GPU, C++
  on the CPU, JAX on the CPU, PyTorch on the CPU. device="cpu": C++,
  else JAX, else PyTorch. JAX needs "ilmlip[cuda12]" for the GPU; PyTorch
  CUDA alone gives the slow torch engine.
- Fallbacks (GPU -> CPU, engine -> next, fused -> xla kernels) warn,
  except the default without a GPU; check calc.engine, .device,
  .kernels. Options the engine lacks are dropped with a warning;
  engine="cpp" with a GPU device raises.
- JAX compiles at the first call and per new padded size: time MD after
  a warm-up. dtype defaults to TF32: finite differences need "float64".
- The C++ engine is compiled at its first use on a machine (minutes;
  needs g++ or CXX); ILMLIP_BUILD sets where, ILMLIP_BUILD_TIMEOUT
  (default 1800 s) how long it may take.
- Tens of atoms: one process per CPU core, device="cpu", threads=1.
  Many small systems on a GPU: ilmlip.lockstep.imap (function at module
  level; not for a few MDs) or ilmlip.batched.BatchedModel(...)
  .compute(atoms_list).

FINE-TUNING AND TRAINING
- python -m ilmlip.finetune --foundation NAME_OR_FILE --train a.xyz
  [--out DIR]. Defaults: --mode naive (lora, multihead, scratch),
  --optimizer adam, --epochs 200, --w-forces 10, 10 % of --train held
  out, --e0s estimated (per-element correction fitted to your energies).
- DIR/model.pt (best epoch, EMA weights) loads in every calculator; DIR
  defaults to <train>_<foundation>_<mode>. No resume: a DIR with
  model.pt is refused, --init continues one. --wise N (naive only)
  averages N members; rerun to finish.
- --mode multihead downloads ~600 MB of MPtrj unless --replay is a local
  path or replay_set.extxyz + drift_test_set.extxyz are in the cwd.
- ilmlip.train reads packed data only: python -m ilmlip.data DIR
  train.xyz --val val.xyz (energy and forces on every frame), then
  python -m ilmlip.train --packed DIR --hparams S --epochs N --out RUN
  (without --epochs: --steps 1000000). The same command RESUMES from
  RUN/checkpoint.pt; a fresh run needs a new --out. Best: RUN/best.pt.

I-PI AND LAMMPS
- i-PI >= 3.3: copy examples/ipi/driver.py (never name it ipi.py),
  pbc="False", <batch_size> = beads; a model without stress needs
  stress=False in the driver parameters.
- LAMMPS: python -m ilmlip.lammps CHECKPOINT.pt model.mliap takes a
  file, not a name (python -m ilmlip.pretrained NAME prints it); charge
  and spin are fixed there (--charge, --spin); several GPUs for one run
  only through LAMMPS.
```
