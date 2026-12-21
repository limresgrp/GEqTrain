#!/usr/bin/env python3
"""Select the published 351-crystal CHNO-relaxed CSD-test reporting subset."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from ase.io import iread, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path,
                        help="Optional full CSD-test cache directory from run.py prepare")
    args = parser.parse_args()
    if (args.output / "manifest.json").exists():
        raise FileExistsError("Refusing to overwrite an existing subset")
    indices, frames, counts = [], [], Counter()
    total = 0
    for index, atoms in enumerate(iread(args.source)):
        total += 1
        if "md" not in atoms.info:
            raise ValueError("Missing md metadata; do not guess from structure names")
        if set(atoms.numbers).issubset({1, 6, 7, 8}) and not bool(atoms.info["md"]):
            indices.append(index)
            frames.append(atoms)
            counts.update(symbol for symbol, selected in
                          zip(atoms.get_chemical_symbols(), atoms.arrays["center_atoms_mask"]) if selected)
    expected = {"H": 7536, "C": 6546, "N": 665, "O": 1311}
    if len(frames) != 351 or counts != Counter(expected):
        raise ValueError(f"Not the published subset: {len(frames)} structures, {dict(counts)}")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"subset": "CSD-test CHNO relaxed reporting view",
                "selection": "all atomic numbers in {1,6,7,8} and md=False",
                "source": str(args.source.resolve()),
                "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                "source_structures": total, "indices": indices, "structures": 351,
                "masked_centers": dict(counts), "evaluation_only": True,
                "names": [a.info["NAME"] for a in frames]}
    write(args.output / "test.xyz", frames)
    if args.graph_cache:
        import torch

        torch.set_num_threads(1)
        parent = json.loads((args.graph_cache / "manifest.json").read_text())
        original_indices = parent["splits"]["test"]["indices"]
        if original_indices != list(range(total)):
            raise ValueError("Graph cache must preserve full CSD-test ordering")
        graphs = torch.load(args.graph_cache / "test.pth", weights_only=False)
        if len(graphs) != total:
            raise ValueError("Graph cache length differs from the XYZ source")
        torch.save([graphs[index] for index in indices], args.output / "test.pth")
        manifest["cutoff"] = parent["cutoff"]
        manifest["parent_manifest_sha256"] = hashlib.sha256(
            (args.graph_cache / "manifest.json").read_bytes()).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"structures": len(frames), "masked_centers": dict(counts),
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
