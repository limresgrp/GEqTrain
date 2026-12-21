#!/usr/bin/env python3
"""Check every prepared tensor against its original Cartesian XYZ label."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
from e3nn.io import CartesianTensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--splits", nargs="+", default=["train", "valid"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    basis = CartesianTensor("ij").from_cartesian(torch.eye(9, dtype=torch.float64).reshape(9, 3, 3)).numpy()
    results = {}
    for split in args.splits:
        stored = np.load(args.data / f"{split}.npz", allow_pickle=True)
        target = stored["cs_tensor_spherical"]
        iso = stored["cs_iso"]
        max_error, max_iso_error, frames, atoms = 0.0, 0.0, 0, 0
        with open(args.data / f"{split}.xyz") as handle:
            while (line := handle.readline()):
                if not line.strip():
                    continue
                count = int(line)
                header = handle.readline()
                properties = re.search(r"Properties=([^ ]+)", header).group(1).split(":")
                offset, tensor_start = 0, None
                for index in range(0, len(properties), 3):
                    if properties[index] == "cs_tensor":
                        tensor_start = offset
                    offset += int(properties[index + 2])
                if tensor_start is None:
                    raise ValueError("Cartesian tensor missing in XYZ")
                cartesian = np.array([
                    [float(value) for value in handle.readline().split()[tensor_start:tensor_start + 9]]
                    for _ in range(count)])
                spherical = cartesian @ basis
                max_error = max(max_error, float(np.max(abs(spherical[:, 1:] - target[frames, :count]))))
                max_iso_error = max(max_iso_error, float(np.max(abs(
                    cartesian[:, [0, 4, 8]].mean(1) - iso[frames, :count, 0]))))
                frames += 1
                atoms += count
        if frames != len(target) or max_error > 0.003:
            raise AssertionError(f"{split}: frames={frames}, tensor label error={max_error}")
        results[split] = {"structures": frames, "atoms": atoms,
                         "max_tensor_component_error_ppm": max_error,
                         "max_rounded_isotropic_trace_difference_ppm": max_iso_error}
        print(split, results[split], flush=True)
    args.output.write_text(json.dumps({"passed": True, "splits": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
