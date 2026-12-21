# NMR Shielding Prediction Tutorial

This is the audited scalar-plus-symmetric-tensor experiment used in the paper. Run commands from the GEqTrain repository
root after installing GEqTrain and its dependencies, including ASE and PyYAML.

## Scope and Data

Use the published ShiftML3 train/validation/test partition: 14146/505/1254
structures. Data provenance and licensing belong to
[ShiftML3](https://github.com/lab-cosmo/shiftml) and its associated data record.
Do not silently substitute CSD-2k/CSD-500, random atom splits, or different DFT
targets. `build_dataset.py` converts the original extended
XYZ splits to `train.npz`, `valid.npz`, `test.npz`; retain `center_atoms_mask`.

All atoms remain context, including elements other than H/C/N/O. Only selected
H/C/N/O centers are supervised. `cs_iso` is scalar and `cs_l2` is the five-component
`1x2e` symmetric-traceless tensor. The reported models do not predict L1.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BASE=tutorial/nmr

python "$BASE/build_dataset.py" \
  --inputs "$BASE/train.xyz" "$BASE/valid.xyz" "$BASE/test.xyz" \
  --outputs "$BASE/train.npz" "$BASE/valid.npz" "$BASE/test.npz" --workers 4

python "$BASE/run.py" prepare \
  --data tutorial/nmr --output "$BASE/cache" \
  --splits train valid test --cutoff 7.5 --workers 4
```

The prepared 7.5-Angstrom graph cache is filtered to each model's actual
5-Angstrom cutoff. Single-thread CPU preprocessing/reduction is intentional;
the original campaign encountered host-specific multithread numerical issues.
Never use center-only chunking for these contextual models.

## Train the Main-Text Single Model

```bash
python "$BASE/run.py" train "$BASE/configs/token_no_warmup.yaml" --device cuda:0
```

`run.py train` consumes the portable experiment settings in `configs/*.yaml`.
These are **not** inputs to `geqtrain-train`. This standalone protocol runner
uses GEqTrain model components and makes train-only scaling, masked per-element
balanced MSE, optimizer/scheduler, checkpoint selection and physical-unit
evaluation explicit. `configs/models/*.yaml` contains the corresponding
resolved model stacks for `model_from_config` and checkpoint loading; they are
not complete generic Trainer configs either.

The reported main-text model was selected at epoch 156 and stopped at epoch
201. Reproduction can have small floating-point differences across devices or
software versions. No pretrained weights are embedded in these YAML files.

## Four-Member Committee

The SI committee contains these full-data experiments:

| Config stem | Best epoch | Difference |
| --- | ---: | --- |
| symmetric_seed42 | 91 | Contextual interactions, no extra token transformer |
| symmetric_seed43 | 159 | Same architecture, different seed |
| token_no_warmup | 156 | Equivariant edge-token transformer before each pooling |
| token_warmup1000 | 118 | Same token model with 1000-update LR warmup |

Train the other configurations with the same command and a different config
stem. Original seed 42 was intentionally stopped after epoch 131; the other
runs used normal early stopping. Each member predicts both sectors for all
four nuclei: these are not element-specific experts or bootstrapped runs.

```bash
python "$BASE/run.py" predict \
  "$BASE/runs/token_no_warmup/best_model.pth" \
  --data "$BASE/cache" --split test --device cuda:0 --output single_test.json

python "$BASE/run.py" predict \
  "$BASE/runs/symmetric_seed42/best_model.pth" \
  "$BASE/runs/symmetric_seed43/best_model.pth" \
  "$BASE/runs/token_no_warmup/best_model.pth" \
  "$BASE/runs/token_warmup1000/best_model.pth" \
  --data "$BASE/cache" --split test --device cuda:0 --output committee_test.json
```

`predict` loads `config.yaml` and `scaling.json` next to each checkpoint, converts
each prediction to ppm, and averages scalar and L2 components with equal weights.
It reports isotropic and component-wise symmetric Cartesian RMSE over all nine
entries. It never averages norms/directions separately and never fits weights
on test. This ensemble logic is a tutorial inference utility, not a new GEqTrain
interaction module or training algorithm.

To evaluate downloaded original paper weights, create one directory per member
with `best_model.pth`, its `configs/models/<stem>.yaml` renamed `config.yaml`, and
the common `configs/scaling.json`. Check checkpoint hashes against
`configs/paper_manifest.json`. The configurations and provenance are provided
here; checkpoint binaries must be distributed separately in a release/archive.
Model configurations use `geqtrain.nn.EquivariantEdgeTransformer` directly.

## Relaxed CHNO Reporting View

```bash
python "$BASE/prepare_relaxed_subset.py" \
  --source tutorial/nmr/test.xyz \
  --graph-cache "$BASE/cache" --output "$BASE/cache_relaxed"
```

Repeat either `predict` command with `--data "$BASE/cache_relaxed"`. The helper
checks for the expected 351 geometry-relaxed CHNO-only crystals and center
counts. This is a subset of CSD-test, not an independent test set or CSD-500.

## Framework Changes and Audit

The final run used framework revision `5d642c4` plus the optional
`InteractionModule.equivariant_hidden_irreps` argument and the exact token
transformer now provided as `geqtrain.nn.EquivariantEdgeTransformer`.
`EquivariantEdgeAttention` and `MessagePassingInteractionModule` are separate
generic extensions from exploratory experiments; **neither substitutes for the
reported backbone**. Do not replace the exact transformer when loading paper
weights simply because another attention implementation has a similar name.

`configs/paper_manifest.json` records checkpoint SHA-256 and selected epochs;
`configs/paper_results.json` records physical-unit evaluation results.
The scalar and L2 train-fitted scales are shared by all four members.
No committee weights depend on the test results. Validation-fitted weights
were explored separately and are not the committee reported in the manuscript.

```bash
python -m pytest tests/nn/test_message_passing.py \
  tests/nn/test_edge_token_transformer.py \
  "$BASE/test_protocol.py" -q
```

The protocol tests cover train-only scaling semantics, Cartesian metric
denominators, contextual receptive fields, exclusion of target inputs, and
edge-token rotation/inversion/permutation behavior with finite gradients.
The exact token module also passes scripted save/reload and empty-edge tests.
Checkpoint binaries still need a separate release/archive upload; configs,
scaling, reference results and checkpoint hashes are versioned in this tutorial.
