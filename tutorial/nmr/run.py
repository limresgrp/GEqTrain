#!/usr/bin/env python3
"""Controlled NMR shielding experiments using GEqTrain modules and direct tensors.

Data preparation, train-only scaling, training, and evaluation are explicit here
so that historical preprocessing and normalization changes cannot affect a run.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml
from ase.neighborlist import primitive_neighbor_list
from e3nn import o3
from e3nn.io import CartesianTensor
from geqtrain.data import AtomicData
from geqtrain.data.AtomicData import register_fields
from geqtrain.data.dataloader import DataLoader
from geqtrain.model import model_from_config
from geqtrain.utils import Config


FIELDS = {"cs_iso": (1, "1x0e"), "cs_l1": (3, "1x1e"), "cs_l2": (5, "1x2e")}
SPECIES = {1: "H", 6: "C", 7: "N", 8: "O"}
register_fields(node_fields=list(FIELDS) + ["center_atoms_mask"])


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def structure_group(name):
    # Distorted and relaxed structures share a CSD identifier. Keep them together.
    return str(name).split("_")[0]


def select_indices(names, count, seed):
    if count is None or count >= len(names):
        return np.arange(len(names)).tolist()
    groups = {}
    for index, name in enumerate(names):
        groups.setdefault(structure_group(name), []).append(index)
    order = np.random.default_rng(seed).permutation(list(groups))
    selected = []
    for group in order:
        selected.extend(groups[group])
        if len(selected) >= count:
            break
    return sorted(selected)


def make_graph(item):
    pos, cell, types, iso, tensor, mask, cutoff = item
    # ASE computes periodic neighbors in double precision. Filter again in the
    # actual float32 geometry used by the network, avoiding cutoff-roundoff bugs.
    first, second, shifts = primitive_neighbor_list(
        "ijS", (True, True, True), cell.astype(np.float64), pos.astype(np.float64),
        cutoff=cutoff, self_interaction=False,
    )
    displacement = pos[second] - pos[first] + shifts @ cell
    keep = np.linalg.norm(displacement, axis=1) < cutoff
    return {
        "pos": pos.astype(np.float32),
        "cell": cell.astype(np.float32),
        "node_types": types.astype(np.int64).reshape(-1, 1),
        "edge_index": np.stack([first[keep], second[keep]]).astype(np.int64),
        "edge_cell_shift": shifts[keep].astype(np.float32),
        "cs_iso": iso.astype(np.float32).reshape(-1, 1),
        "cs_l1": tensor[:, :3].astype(np.float32),
        "cs_l2": tensor[:, 3:].astype(np.float32),
        "center_atoms_mask": mask.astype(bool).reshape(-1, 1),
    }


def prepare(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"cutoff": args.cutoff, "seed": args.seed, "splits": {}}
    groups_by_split = {}
    counts = {"train": args.train_size, "valid": args.valid_size, "test": None}
    for split in args.splits:
        count = counts[split]
        source = args.data / f"{split}.npz"
        with np.load(source, allow_pickle=True) as data:
            names = data["NAME"]
            indices = select_indices(names, count, args.seed + (split == "valid"))
            positions = data["pos"]
            pos_mask = data["pos__mask__"]
            types = data["atom_types"]
            cells = data["Lattice"]
            iso = data["cs_iso"]
            tensor = data["cs_tensor_spherical"]
            center = data["center_atoms_mask"] if "center_atoms_mask" in data else None
            items = []
            for index in indices:
                present = ~np.asarray(pos_mask[index]).reshape(len(positions[index]), -1).any(1)
                z = types[index].reshape(-1)[present]
                if not len(z) or np.any(z <= 0):
                    raise ValueError(f"Invalid padding mask in {split}, frame {index}")
                active = np.isin(z, list(SPECIES))
                if center is not None:
                    active &= center[index].reshape(-1)[present].astype(bool)
                items.append((positions[index][present], cells[index], z,
                              iso[index][present], tensor[index][present], active,
                              args.cutoff))
            print(f"Preparing {split}: {len(items)} structures", flush=True)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                # Return NumPy arrays through worker pipes, avoiding thousands
                # of shared-memory file descriptors for a full training split.
                graphs = []
                for raw in pool.map(make_graph, items, chunksize=8):
                    graphs.append({key: torch.from_numpy(value) for key, value in raw.items()})
                    if len(graphs) % 1000 == 0:
                        print(f"  prepared {len(graphs)} {split} graphs", flush=True)
            torch.save(graphs, output / f"{split}.pth")
            groups_by_split[split] = {structure_group(names[i]) for i in indices}
            manifest["splits"][split] = {
                "source": str(source.resolve()), "source_sha256": sha256(source),
                "indices": indices, "names": [str(names[i]) for i in indices],
                "structures": len(graphs),
                "centers": {str(z): sum(int(((g["node_types"].flatten() == z) &
                    g["center_atoms_mask"].flatten()).sum()) for g in graphs)
                    for z in SPECIES},
            }
    overlap = groups_by_split.get("train", set()) & groups_by_split.get("valid", set())
    if overlap:
        raise ValueError(f"Train/validation CSD group overlap: {sorted(overlap)[:10]}")
    manifest["train_validation_group_overlap"] = 0
    save_json(output / "manifest.json", manifest)


def fit_scaling(graphs):
    result = {}
    for field, (dimension, _) in FIELDS.items():
        means, scales = torch.zeros(21, dimension), torch.ones(21, 1)
        for z in SPECIES:
            chunks = [g[field][(g["node_types"].flatten() == z) &
                                 g["center_atoms_mask"].flatten()] for g in graphs]
            values = torch.cat(chunks).double()
            if len(values) == 0:
                raise ValueError(f"No training targets for {field}, atomic number {z}")
            if not torch.isfinite(values).all():
                raise ValueError(f"Non-finite training targets for {field}, {z}")
            # Non-scalar irreps are scaled by a shared RMS, never centered.
            if field == "cs_iso":
                means[z] = values.mean(0).float()
                values = values - means[z].double()
            scales[z] = values.square().mean().sqrt().clamp_min(1e-6).float()
        result[field] = {"mean": means.tolist(), "scale": scales.tolist()}
    return result


def graph_dataset(graphs, scaling, cutoff, bootstrap_seed=None):
    result = []
    for raw in graphs:
        graph = {k: v.clone() for k, v in raw.items()}
        edge = graph["edge_index"]
        delta = (graph["pos"][edge[1]] - graph["pos"][edge[0]] +
                 graph["edge_cell_shift"] @ graph["cell"])
        keep = delta.norm(dim=-1) < cutoff
        graph["edge_index"] = edge[:, keep]
        graph["edge_cell_shift"] = graph["edge_cell_shift"][keep]
        z = graph["node_types"].flatten()
        for field in FIELDS:
            mean = torch.tensor(scaling[field]["mean"])[z]
            scale = torch.tensor(scaling[field]["scale"])[z]
            graph[field] = (graph[field] - mean) / scale
        graph["pbc"] = torch.ones(3, dtype=torch.bool)
        data = AtomicData(**graph)
        data.ensemble_index = 0
        result.append(data)
    if bootstrap_seed is not None:
        # Resample whole structures, so atoms within a structure stay together.
        indices = np.random.default_rng(bootstrap_seed).integers(0, len(result), len(result))
        result = [result[i] for i in indices]
    return result


def model_config(settings, avg_neighbors):
    width = settings.get("width", 64)
    eq_width = settings.get("eq_width", 8)
    cutoff = settings.get("cutoff", 5.0)
    angular_ls = settings.get("angular_ls", [0, 1, 2])
    parity = settings.get("parity", "o3_full")
    sh = "+".join(f"1x{ell}{'e' if parity == 'so3' or ell % 2 == 0 else 'o'}"
                  for ell in angular_ls)
    fields = settings["fields"]
    output_ls = sorted({0} | {int(FIELDS[f][1][2]) for f in fields})
    layers = [
        {"_target_": "geqtrain.nn.EmbeddingInputAttrs", "name": "input",
         "attributes": {"node_types": {"embedding_mode": "one_hot", "num_types": 21}},
         "out_field": "node_input_attrs"},
        {"_target_": "geqtrain.nn.BasisEdgeRadialAttrs", "name": "radial",
         "basis_kwargs": {"r_max": cutoff, "num_basis": settings.get("radial_basis", 16)},
         "cutoff_kwargs": {"r_max": cutoff}},
        {"_target_": "geqtrain.nn.SphericalHarmonicEdgeAngularAttrs", "name": "angular",
         "irreps_edge_sh": sh},
        {"_target_": "geqtrain.nn.EmbeddingAttrs", "name": "attrs",
         "node_out_irreps": f"{width}x0e",
         "edge_emb_kwargs": {"include_edge_radial": True},
         "edge_eq_emb_kwargs": {"include_edge_spharm": True}},
    ]
    interaction = {
        "_target_": "geqtrain.nn.InteractionModule", "name": "interaction",
        "num_layers": settings.get("layers", 2), "latent_dim": width,
        "eq_latent_multiplicity": eq_width, "output_ls": output_ls,
        "equivariant_hidden_irreps": (
            "1x0e+1x1o+1x1e+1x2e+1x2o" if parity == "o3_full" and 1 in angular_ls
            else "1x0e+1x2e" if 1 not in angular_ls else "1x0e+1x1e+1x2e"
        ),
        "use_attention": settings.get("attention", False),
        "attention_mode": "node_feature_query" if settings.get("attention") else "edge_self",
        "attention_head_dim": 16, "attention_logit_clip": 8.0,
        "node_state_field": "attention_features", "node_state_pooling": "mean",
        "use_mace_product": settings.get("mace", False),
        "product_correlation": settings.get("product_correlation", 2),
        "latent_module_kwargs": {"mlp_latent_dimensions": [2 * width, 2 * width],
                                 "mlp_nonlinearity": "silu"},
    }
    pool = {"_target_": "geqtrain.nn.EdgewiseReduce", "name": "pool",
            "field": "edge_features", "out_field": "node_features",
            "use_attention": False, "avg_num_neighbors": avg_neighbors}
    if settings.get("context"):
        interaction["output_ls"] = [0, 1, 2]
    def add_token_attention(name):
        if settings.get("edge_transformer_layers", 0):
            layers.append({"_target_": "geqtrain.nn.EquivariantEdgeTransformer",
                           "name": name, "field": "edge_features",
                           "num_layers": settings["edge_transformer_layers"],
                           "num_heads": 2, "head_dim": 16})

    layers.append(interaction)
    add_token_attention("local_tokens")
    layers.append(pool)
    if settings.get("context"):
        layers.append({"_target_": "geqtrain.nn.ReadoutModule", "name": "context_scalar",
                       "field": "node_features", "out_field": "context_scalars",
                       "out_irreps": f"{width}x0e", "strict_irreps": False,
                       "readout_latent_kwargs": {"mlp_latent_dimensions": []}})
        context = copy.deepcopy(interaction)
        context.update(name="context", num_layers=settings.get("context_layers", 1), output_ls=output_ls,
                       node_invariant_field="context_scalars",
                       node_equivariant_field="node_features",
                       node_state_field="context_attention_features")
        layers.append(context)
        add_token_attention("context_tokens")
        layers.append({**pool, "name": "context_pool"})
    for field in fields:
        layers.append({"_target_": "geqtrain.nn.ReadoutModule", "name": f"head_{field}",
                       "field": "node_features", "out_field": field,
                       "out_irreps": FIELDS[field][1], "strict_irreps": False,
                       "normalize_equivariant_output": False,
                       "conditioning_fields": (["node_input_attrs"]
                                               if settings.get("species_readout") else []),
                       "readout_latent_kwargs": {"mlp_latent_dimensions": [2 * width],
                                                 "mlp_nonlinearity": "silu"}})
    return {"_hydra_config": True, "num_types": 21, "r_max": cutoff,
            "node_fields": list(FIELDS) + ["center_atoms_mask"],
            "model": {"stack": layers}, "experiment": settings}


def input_dict(batch):
    return {k: v for k, v in batch if k not in FIELDS and torch.is_tensor(v)}


def loss_value(prediction, batch, fields, settings):
    losses = []
    z = batch["node_types"].flatten()
    centers = batch["center_atoms_mask"].flatten().bool()
    for field in fields:
        error = prediction[field] - batch[field]
        if settings.get("loss", "mse") == "huber":
            errors = torch.nn.functional.smooth_l1_loss(
                prediction[field], batch[field], reduction="none", beta=1.0)
        else:
            errors = error.square()
        per_atom = errors.mean(-1)
        per_type = [per_atom[centers & (z == atom_type)].mean()
                    for atom_type in SPECIES if (centers & (z == atom_type)).any()]
        weight = settings.get("field_weights", {}).get(field, 1.0)
        losses.append(weight * torch.stack(per_type).mean())
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate(model, loader, device, scaling, fields):
    model.eval()
    sums = {(z, f): [0.0, 0] for z in SPECIES for f in fields}
    for batch in loader:
        batch = batch.to(device)
        prediction = model(input_dict(batch))
        z = batch["node_types"].flatten()
        centers = batch["center_atoms_mask"].flatten().bool()
        for field in fields:
            difference = (prediction[field] - batch[field]).double()
            for atom_type in SPECIES:
                mask = centers & (z == atom_type)
                if mask.any():
                    entry = sums[atom_type, field]
                    entry[0] += float(difference[mask].square().sum())
                    entry[1] += difference[mask].numel()
    score_terms, metrics = [], {}
    for z, name in SPECIES.items():
        metrics[name] = {}
        for field in fields:
            total, count = sums[z, field]
            if not count:
                continue
            mse = total / count
            score_terms.append(mse)
            scale = float(scaling[field]["scale"][z][0])
            metrics[name][field + "_rmse_ppm"] = math.sqrt(mse) * scale
            metrics[name][field + "_normalized_mse"] = mse
            metrics[name]["centers"] = count // FIELDS[field][0]
        if "cs_iso" in fields and "cs_l2" in fields:
            metrics[name]["symmetric_cartesian_rmse_ppm"] = math.sqrt((
                3 * metrics[name]["cs_iso_rmse_ppm"] ** 2 +
                5 * metrics[name]["cs_l2_rmse_ppm"] ** 2) / 9)
        if "cs_l1" in fields:
            # Report both conventions. The nine-entry metric includes three
            # identically zero diagonal entries in an antisymmetric tensor.
            value = metrics[name]["cs_l1_rmse_ppm"]
            metrics[name]["antisymmetric_9entry_rmse_ppm"] = value / math.sqrt(3)
            metrics[name]["antisymmetric_offdiagonal_rmse_ppm"] = value / math.sqrt(2)
    score = float(np.mean(score_terms))
    if not math.isfinite(score):
        raise FloatingPointError("Evaluation produced a non-finite score")
    return {"balanced_normalized_mse": score, "nuclei": metrics}


def diagnostics(model, batch, fields, device):
    model.eval()
    batch = batch.to(device)
    original = input_dict(batch)
    with torch.no_grad():
        pred = model({k: v.clone() for k, v in original.items()})
        rotation = o3.rand_matrix(device=device)
        result = {}
        for label, matrix in [("rotation", rotation), ("inversion", -torch.eye(3, device=device))]:
            transformed = {k: v.clone() for k, v in original.items()}
            transformed["pos"] = transformed["pos"] @ matrix.T
            transformed["cell"] = transformed["cell"] @ matrix.T
            out = model(transformed)
            result[label] = {}
            for field in fields:
                irreps = o3.Irreps(FIELDS[field][1])
                expected = pred[field] @ irreps.D_from_matrix(matrix.cpu()).to(device).T
                error = (out[field] - expected).abs()
                result[label][field] = {"max_abs": float(error.max()),
                    "relative_rms": float(error.square().mean().sqrt() /
                        expected.square().mean().sqrt().clamp_min(1e-6))}
    model.train()
    model.zero_grad(set_to_none=True)
    pred = model({k: v.clone() for k, v in original.items()})
    loss = loss_value(pred, batch, fields, {})
    loss.backward()
    result["head_gradient_norms"] = {
        field: math.sqrt(sum(float(p.grad.square().sum()) for name, p in model.named_parameters()
            if f"head_{field}." in name and p.grad is not None)) for field in fields}
    model.zero_grad(set_to_none=True)
    return result


def train(args):
    settings = yaml.safe_load(args.config.read_text())
    seed = settings.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if settings.get("cpu_threads", 1) != 1:
        raise ValueError("This campaign requires one CPU thread; see numerical_audit.py")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "best_model.pth").exists() and not args.resume:
        raise FileExistsError(f"Run already has a checkpoint: {output}; use --resume")
    if not args.resume:
        shutil.copy2(__file__, output / "run_script.py")
    data_dir = Path(settings["data"])
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if settings["cutoff"] > manifest["cutoff"]:
        raise ValueError("Requested cutoff exceeds prepared graphs")
    train_graphs = torch.load(data_dir / "train.pth", weights_only=False)
    valid_graphs = torch.load(data_dir / "valid.pth", weights_only=False)
    scaling = fit_scaling(train_graphs)
    save_json(output / "scaling.json", scaling)
    train_ds = graph_dataset(train_graphs, scaling, settings["cutoff"],
                             settings.get("bootstrap_seed"))
    valid_ds = graph_dataset(valid_graphs, scaling, settings["cutoff"])
    del train_graphs, valid_graphs
    avg_neighbors = sum(g["edge_index"].shape[1] for g in train_ds) / sum(
        g["pos"].shape[0] for g in train_ds)
    config = model_config(settings, avg_neighbors)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "experiment.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    source_dir = Path(__import__('geqtrain').__file__).parent
    source_diff = subprocess.check_output(["git", "-C", str(source_dir), "diff"], text=True)
    (output / "geqtrain_source.patch").write_text(source_diff)
    save_json(output / "provenance.json", {
        "data_manifest_sha256": sha256(data_dir / "manifest.json"),
        "script_sha256": sha256(__file__), "torch_version": torch.__version__,
        "geqtrain_git_commit": subprocess.check_output(
            ["git", "-C", str(source_dir), "rev-parse", "HEAD"],
            text=True).strip(), "test_used_for_selection": False,
        "geqtrain_patch_sha256": sha256(output / "geqtrain_source.patch"),
        "framework_module_sha256": {
            name: sha256(source_dir / "nn" / name)
            for name in ["interaction.py", "edge_token_transformer.py"]},
        "cpu_threads": torch.get_num_threads(),
        "train_structures": len(train_ds), "validation_structures": len(valid_ds)})
    model, _ = model_from_config(Config(config), initialize=False)
    model.to(device)
    fields = settings["fields"]
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=settings.get("batch_size", 4),
                              shuffle=True, generator=generator, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=settings.get("batch_size", 4),
                              shuffle=False, num_workers=0)
    class ZeroNormalizedPredictor(torch.nn.Module):
        def forward(self, data):
            return {field: data["pos"].new_zeros((len(data["pos"]), FIELDS[field][0]))
                    for field in fields}

    save_json(output / "baseline_validation.json", evaluate(
        ZeroNormalizedPredictor(), valid_loader, device, scaling, fields))
    diagnostic = diagnostics(model, next(iter(valid_loader)), fields, device)
    save_json(output / "diagnostics.json", diagnostic)
    if any(v <= 0 or not math.isfinite(v) for v in diagnostic["head_gradient_norms"].values()):
        raise RuntimeError(f"Dead output head: {diagnostic}")
    transformations = ("rotation", "inversion") if settings.get("parity") == "o3_full" else ("rotation",)
    for transformation in transformations:
        if any(v["relative_rms"] > 1e-3 for v in diagnostic[transformation].values()):
            raise RuntimeError(f"Equivariance diagnostic failed: {diagnostic}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.get("lr", 3e-4),
                                 weight_decay=settings.get("weight_decay", 1e-5))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=settings.get("lr_patience", 12), min_lr=2e-6)
    best, start_epoch, best_epoch = float("inf"), 1, 0
    global_step = 0
    warmup_steps = settings.get("warmup_steps", 0)
    schedule = settings.get("schedule", "plateau")
    if warmup_steps < 0 or schedule not in ("plateau", "constant"):
        raise ValueError("Use nonnegative warmup_steps and schedule=plateau or constant")
    if args.resume:
        state = torch.load(output / "training_state.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best, start_epoch, best_epoch = state["best"], state["epoch"] + 1, state["best_epoch"]
        global_step = state.get("global_step", (start_epoch - 1) * len(train_loader))
        torch.set_rng_state(state["torch_rng"])
        generator.set_state(state["loader_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    started = time.monotonic()
    print(f"RUN {output.name}: {sum(p.numel() for p in model.parameters())} parameters; "
          f"{len(train_ds)} train, {len(valid_ds)} validation", flush=True)
    for epoch in range(start_epoch, settings.get("epochs", 30) + 1):
        model.train()
        train_loss, batches = 0.0, 0
        clipped_batches, max_gradient_norm = 0, 0.0
        for batch in train_loader:
            if global_step < warmup_steps:
                for group in optimizer.param_groups:
                    group["lr"] = settings.get("lr", 3e-4) * (global_step + 1) / warmup_steps
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(input_dict(batch))
            loss = loss_value(prediction, batch, fields, settings)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10.0, error_if_nonfinite=True))
            clipped_batches += gradient_norm > 10.0
            max_gradient_norm = max(max_gradient_norm, gradient_norm)
            optimizer.step()
            global_step += 1
            train_loss += float(loss.detach())
            batches += 1
            if batches == 1 or batches % 250 == 0:
                print(json.dumps({"epoch": epoch, "batch": batches,
                    "total_batches": len(train_loader), "batch_loss": float(loss.detach()),
                    "wall_seconds": time.monotonic() - started}), flush=True)
        validation = evaluate(model, valid_loader, device, scaling, fields)
        value = validation["balanced_normalized_mse"]
        if value < best:
            best, best_epoch = value, epoch
            save_torch(output / "best_model.pth", model.state_dict())
            save_json(output / "best_validation.json", {"epoch": epoch, **validation})
        if schedule == "plateau" and global_step >= warmup_steps:
            scheduler.step(value)
        record = {"epoch": epoch, "train_loss": train_loss / batches,
                  "global_step": global_step, "gradient_clip_fraction": clipped_batches / batches,
                  "max_gradient_norm": max_gradient_norm,
                  "lr": optimizer.param_groups[0]["lr"], "wall_seconds": time.monotonic() - started,
                  "best_epoch": best_epoch, **validation}
        with open(output / "history.jsonl", "a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps({k: record[k] for k in ["epoch", "train_loss", "balanced_normalized_mse",
                                                "best_epoch", "lr", "wall_seconds"]}), flush=True)
        save_torch(output / "last_model.pth", model.state_dict())
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "epoch": epoch,
                 "global_step": global_step,
                 "best": best, "best_epoch": best_epoch, "torch_rng": torch.get_rng_state(),
                 "loader_rng": generator.get_state(),
                 "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        save_torch(output / "training_state.pth", state)
        if epoch - best_epoch >= settings.get("early_stop", 50):
            break
    save_json(output / "complete.json", {"best_validation": best, "best_epoch": best_epoch,
                                         "last_epoch": epoch})


@torch.no_grad()
def predict(args):
    """Average predictions in physical units; evaluate all nine Cartesian entries."""
    torch.set_num_threads(1)
    device = torch.device(args.device)
    raw = torch.load(args.data / f"{args.split}.pth", weights_only=False)
    accumulations, members = {}, {}
    manifest = json.loads((args.data / "manifest.json").read_text())
    if args.fields_for_model and len(args.fields_for_model) != len(args.models):
        raise ValueError("Provide one --fields-for-model entry for each checkpoint")
    for model_index, checkpoint in enumerate(args.models):
        config = yaml.safe_load((checkpoint.parent / "config.yaml").read_text())
        settings = config["experiment"]
        scaling = json.loads((checkpoint.parent / "scaling.json").read_text())
        if settings["cutoff"] > manifest["cutoff"]:
            raise ValueError("Prepared evaluation cutoff is too short")
        model, _ = model_from_config(Config(config), initialize=False)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.to(device).eval()
        loader = DataLoader(graph_dataset(raw, scaling, settings["cutoff"]),
                            batch_size=args.batch_size, shuffle=False)
        chosen_fields = settings["fields"]
        if args.fields_for_model:
            chosen_fields = args.fields_for_model[model_index].split(",")
            if not set(chosen_fields).issubset(settings["fields"]):
                raise ValueError(f"Requested unavailable fields from {checkpoint}")
        chunks = {field: [] for field in chosen_fields}
        for batch in loader:
            batch = batch.to(device)
            out = model(input_dict(batch))
            z = batch["node_types"].flatten()
            for field in chunks:
                mean = torch.tensor(scaling[field]["mean"], device=device)[z]
                scale = torch.tensor(scaling[field]["scale"], device=device)[z]
                chunks[field].append((out[field] * scale + mean).cpu())
        for field, values in chunks.items():
            prediction = torch.cat(values).double()
            accumulations[field] = accumulations.get(field, 0) + prediction
            members[field] = members.get(field, 0) + 1
        del model, loader
        if device.type == "cuda":
            torch.cuda.empty_cache()
    predictions = {field: value / members[field] for field, value in accumulations.items()}
    reference = {field: torch.cat([g[field] for g in raw]).double() for field in FIELDS}
    z = torch.cat([g["node_types"] for g in raw]).flatten()
    centers = torch.cat([g["center_atoms_mask"] for g in raw]).flatten().bool()
    result = {"split": args.split, "models": [str(p.resolve()) for p in args.models],
              "ensemble_members_per_field": members,
              "data_manifest_sha256": sha256(args.data / "manifest.json"), "nuclei": {}}
    converter = CartesianTensor("ij")
    basis = converter.to_cartesian(torch.eye(9, dtype=torch.float64))
    for atomic_number, name in SPECIES.items():
        mask = centers & (z == atomic_number)
        entry = {"centers": int(mask.sum())}
        if not mask.any():
            continue
        for field, prediction in predictions.items():
            difference = prediction[mask] - reference[field][mask]
            if not torch.isfinite(difference).all():
                raise FloatingPointError(f"Non-finite {field} prediction")
            entry[field + "_rmse_ppm"] = float(difference.square().mean().sqrt())
        if "cs_iso" in predictions and "cs_l2" in predictions:
            pred_irreps = torch.cat([math.sqrt(3) * predictions["cs_iso"][mask],
                predictions.get("cs_l1", torch.zeros_like(reference["cs_l1"]))[mask],
                predictions["cs_l2"][mask]], dim=-1)
            ref_irreps = torch.cat([math.sqrt(3) * reference["cs_iso"][mask],
                reference["cs_l1"][mask], reference["cs_l2"][mask]], dim=-1)
            pred_cart = torch.einsum("ni,ijk->njk", pred_irreps, basis)
            ref_cart = torch.einsum("ni,ijk->njk", ref_irreps, basis)
            difference = pred_cart - ref_cart
            symmetric = 0.5 * (difference + difference.transpose(-1, -2))
            antisymmetric = 0.5 * (difference - difference.transpose(-1, -2))
            entry["symmetric_cartesian_rmse_ppm"] = float(symmetric.square().mean().sqrt())
            if "cs_l1" in predictions:
                entry["antisymmetric_9entry_rmse_ppm"] = float(antisymmetric.square().mean().sqrt())
                offdiag = ~torch.eye(3, dtype=torch.bool)
                entry["antisymmetric_offdiagonal_rmse_ppm"] = float(
                    antisymmetric[:, offdiag].square().mean().sqrt())
            # Independently check the orthonormal-basis metric identities.
            expected = math.sqrt((3 * entry["cs_iso_rmse_ppm"] ** 2 +
                                  5 * entry["cs_l2_rmse_ppm"] ** 2) / 9)
            if not math.isclose(expected, entry["symmetric_cartesian_rmse_ppm"], rel_tol=1e-6):
                raise AssertionError(
                    f"Cartesian metric identity failed for {name}: formula={expected}, "
                    f"Cartesian={entry['symmetric_cartesian_rmse_ppm']}, "
                    f"basis Gram error={float((basis.flatten(1) @ basis.flatten(1).T - torch.eye(9)).abs().max())}"
                )
        result["nuclei"][name] = entry
    save_json(args.output, result)
    print(json.dumps(result, indent=2))


def subset(args):
    manifest = json.loads((args.data / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"cutoff": manifest["cutoff"], "seed": args.seed,
              "parent_manifest_sha256": sha256(args.data / "manifest.json"), "splits": {}}
    for split, count in [("train", args.train_size), ("valid", args.valid_size)]:
        parent = manifest["splits"][split]
        indices = select_indices(parent["names"], count, args.seed + (split == "valid"))
        graphs = torch.load(args.data / f"{split}.pth", weights_only=False)
        torch.save([graphs[i] for i in indices], args.output / f"{split}.pth")
        result["splits"][split] = {
            **{key: value for key, value in parent.items() if key not in ["indices", "names", "centers"]},
            "indices": [parent["indices"][i] for i in indices],
            "names": [parent["names"][i] for i in indices], "structures": len(indices)}
    overlap = {structure_group(n) for n in result["splits"]["train"]["names"]} & {
        structure_group(n) for n in result["splits"]["valid"]["names"]}
    if overlap:
        raise ValueError("Train/validation group overlap")
    result["train_validation_group_overlap"] = 0
    save_json(args.output / "manifest.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--data", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--train-size", type=int)
    prepare_parser.add_argument("--valid-size", type=int)
    prepare_parser.add_argument("--cutoff", type=float, default=7.5)
    prepare_parser.add_argument("--seed", type=int, default=2042)
    prepare_parser.add_argument("--workers", type=int, default=8)
    prepare_parser.add_argument("--splits", nargs="+", choices=["train", "valid", "test"],
                                default=["train", "valid"])
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("config", type=Path)
    train_parser.add_argument("--device", default="cuda:0")
    train_parser.add_argument("--resume", action="store_true")
    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("models", nargs="+", type=Path)
    predict_parser.add_argument("--data", type=Path, required=True)
    predict_parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    predict_parser.add_argument("--device", default="cuda:0")
    predict_parser.add_argument("--batch-size", type=int, default=4)
    predict_parser.add_argument("--output", type=Path, required=True)
    predict_parser.add_argument("--fields-for-model", nargs="+",
        help="Optional comma-separated fields to retain from each checkpoint.")
    subset_parser = subparsers.add_parser("subset")
    subset_parser.add_argument("--data", type=Path, required=True)
    subset_parser.add_argument("--output", type=Path, required=True)
    subset_parser.add_argument("--train-size", type=int, default=512)
    subset_parser.add_argument("--valid-size", type=int, default=128)
    subset_parser.add_argument("--seed", type=int, default=2042)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)
    else:
        subset(args)


if __name__ == "__main__":
    main()
