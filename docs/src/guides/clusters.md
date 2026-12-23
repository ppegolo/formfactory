# Clusters and several GPUs

Use your usual command in a batch script. To share work across GPUs, launch one process per GPU with `torchrun`.

## Running a command in a batch job

Commands return a non-zero status on failure. For example, to submit a single-GPU job with Slurm, run

```console
$ sbatch --gpus=1 --time=02:00:00 --wrap "formfactory-shelxl NAME --rounds 10"
```

## Using several GPUs

:::{admonition} Experimental
`--distributed` is experimental and prints a warning when it is used.
:::

`formfactory fab`, `formfactory-shelxl` and `formfactory tsc` take `--distributed` under `torchrun`,
with one device per process. The processes split the atoms and build the aspherical term or the table
together. The first process writes the correction or table and, with `formfactory-shelxl`, runs SHELXL.

```console
$ torchrun --nproc-per-node 4 -m formfactory fab NAME --distributed
$ torchrun --nproc-per-node 4 --no-python formfactory-shelxl NAME --distributed --rounds 10
$ torchrun --nproc-per-node 4 -m formfactory tsc m.ins m.hkl model.tscb --distributed
```

`formfactory refine kinematical` and `refine dynamical` take it too:

```console
$ torchrun --nproc-per-node 4 -m formfactory refine kinematical m.ins m.hkl runs/ml --distributed
$ torchrun --nproc-per-node 4 -m formfactory refine dynamical m.ins data.cif_pets runs/dyn --ff ml --distributed
```

Rank 0 writes the same output as one process. The two refinement commands split different work:

- `refine kinematical` splits the reflections and, with `--ff ml`, the atoms of the table build;
- `refine dynamical` splits the frames, balanced by the cost of their Bloch matrices. With `--folds`
  it splits the refinements instead: the first process refines against all reflections, and the folds
  go to the processes in turn.

:::{warning}
`refine kinematical` does not support `--exact`, `--unit molecule`, `--free-fraction` or
`--free-file` with `--distributed`. With the RI partition (`--partition ri`, or `partition: ri` in
`NAME.formfactory.yaml` for `fab`, `tsc` and `formfactory-shelxl`), every rank builds the table in
full.
:::

## Several processes on the CPU

On the CPU, one process already uses every core for the density prediction and the Hirshfeld
partition. Under `torchrun`, the processes split the Hirshfeld partition. `torchrun` sets
`OMP_NUM_THREADS=1` per process, so set it yourself to the number of cores divided by the number of
processes. Here, with 12 cores and four processes:

```console
$ OMP_NUM_THREADS=3 torchrun --nproc-per-node 4 -m formfactory tsc m.ins m.hkl model.tscb --device cpu --distributed
```

## Memory for large form-factor tables

With `--ff ml`, the refinement of {doc}`engine` keeps one tabulated form factor per reflection,
symmetry image and atom, at 8 bytes each. For an 11000-atom protein with 400000 reflections, this is
about 75 GB. What does not fit on the GPU goes to host memory, then to a scratch file in the run
directory, so request enough host memory.

## Keeping the compilation cache

On the GPU, the refinement kernels of {doc}`engine` are compiled with `torch.compile`. Where `TMPDIR`
is set per job, as on most clusters, every run recompiles them, which adds 3 to 15 s. To keep the
cache, set `TORCHINDUCTOR_CACHE_DIR` to a persistent directory in the job script:

```console
$ export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor
```
