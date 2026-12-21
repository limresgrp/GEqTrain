# GEqTrain

For the paper's scalar/tensor NMR results, see the
[NMR shielding tutorial](tutorial/nmr/README.md).
It includes portable configurations, checkpoint provenance and single-model or
equal-weight committee evaluation. For the separate generic non-local extension,
see [explicit message passing and equivariant attention](tutorial/message_passing.md).

GEqTrain is a configuration-driven framework for building, training, evaluating,
and deploying E(3)-equivariant graph neural networks with PyTorch and e3nn.

The core design is to keep dataset semantics, geometric features, model stacks,
losses, metrics, normalization, and deployment behavior in configuration files.
This makes it possible to retarget the same equivariant infrastructure across
node-, edge-, and graph-level scientific learning tasks without rewriting model
code.

## Quick Setup

The recommended setup path is the repository script:

```bash
git clone https://github.com/limresgrp/GEqTrain.git
cd GEqTrain
./venv_setup.sh --torch-backend auto
source .venv-geqtrain/bin/activate
```

For a specific Torch backend, pass one of uv's supported backends:

```bash
./venv_setup.sh --torch-backend cu121
./venv_setup.sh --torch-backend cpu
```

Useful setup options:

```bash
./venv_setup.sh --help
./venv_setup.sh --recreate
./venv_setup.sh --python 3.11 --torch-backend cu124
./venv_setup.sh --no-torch
./venv_setup.sh --dev
```

The script creates a local virtual environment, installs PyTorch, installs
GEqTrain in editable mode, and adds runtime/tutorial dependencies. If `uv` is
not installed, the script installs it first.

Manual fallback:

```bash
python -m venv .venv-geqtrain
source .venv-geqtrain/bin/activate
pip install torch
pip install -e .
pip install scipy matplotlib pandas plotly
```

## Basic Usage

New to GEqTrain? Follow the [incremental tutorials](tutorial/README.md): start
with energy/force regression on the bundled xxMD data, add attention, then learn
masked-geometry reconstruction with ordinary heads and losses.

Single-GPU training:

```bash
geqtrain-train config/experiment/nmr.yaml -d cuda:0
```

CPU or explicit device:

```bash
geqtrain-train config/experiment/nmr.yaml -d cpu
```

Distributed training on visible GPUs:

```bash
torchrun --nproc_per_node=2 geqtrain/scripts/train.py \
  config/experiment/nmr.yaml \
  --ddp
```

Other entry points:

```bash
geqtrain-evaluate --help
geqtrain-test-equivariance --help
geqtrain-deploy --help
geqtrain-scaling-test --help
```

## Synthetic Scaling Benchmark

Use `geqtrain-scaling-test` to measure how a model scales with synthetic graph
size on one device. It accepts either a full experiment config or a model-only
config:

```bash
geqtrain-scaling-test config/model/nmr_interaction.yaml \
  -d cuda:0 \
  -o results/scaling/nmr_interaction \
  --start-nodes 256 \
  --max-nodes 32768 \
  --avg-degree 32 \
  --modes both \
  --chunk-batch-max-atoms 1000 2000 \
  --warmup 1 \
  --repeats 3 \
  --stop-on-oom
```

The benchmark writes:

- `scaling_results.csv`: one row per graph size, mode, and chunk size.
- `scaling_report.txt`: GPU, software, model, and OOM summary.
- `scaling_time.png`: wall-time scaling plot.
- `scaling_memory.png`: peak memory scaling plot.

Full mode forwards the entire synthetic graph. Chunked mode prepares chunks on
CPU and moves only one chunk at a time to the benchmark device, so it isolates
the expected memory/time tradeoff: lower peak GPU memory and larger graphs at
the cost of more forward passes.

## Configuration Layout

GEqTrain experiments are composed with Hydra:

```yaml
defaults:
  - /base
  - /data: nmr
  - /model: nmr_interaction
  - /train: nmr
  - _self_
```

The main groups are:

- `config/data`: raw data sources, key mappings, typed fields, normalization, and filtering.
- `config/model`: model stacks and readout heads.
- `config/train`: losses, metrics, optimization, batching, and logging.
- `config/experiment`: complete experiment compositions.

See [ensemble training](docs/ensemble_training.md) for multi-conformer batching,
prediction aggregation, and the structure/atom memory controls.

See [masked geometry reconstruction](docs/masked_geometry.md) for optional
radial/angular feature masking with ordinary readout heads, losses and metrics.

## NMR Tutorial

See [the NMR shielding tutorial](tutorial/nmr/README.md) for dataset preparation,
training, portable configs, and single-model or committee evaluation. Dataset
provenance and licensing are documented there. The audited paper workflow and
its experiment runner are kept separate from the generic Hydra CLI examples.

## HPC Notes

On clusters, the same setup script can be used inside an interactive allocation
or containerized software environment:

```bash
./venv_setup.sh --no-torch
source .venv-geqtrain/bin/activate
```

Use `--no-torch` when the cluster environment already provides a compatible
PyTorch/CUDA stack.

Minimal SLURM launch pattern:

```bash
#!/bin/bash
#SBATCH --job-name=geqtrain
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00

cd /path/to/GEqTrain
source .venv-geqtrain/bin/activate

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500

srun geqtrain-train config/experiment/nmr.yaml \
  --ddp \
  --master-addr "$MASTER_ADDR" \
  --master-port "$MASTER_PORT"
```
