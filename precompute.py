"""
Fingerprint Pre-computation Script

Pre-computes all molecular fingerprints, canonical SMILES index, and
SubstructLibrary for fast searching at scale (tested up to 1M molecules).

Usage:
    uv run python precompute.py --input data/Sample.sdf --cache-dir cache/
    uv run python precompute.py --input data/Sample.smi --cache-dir cache/

Output (in cache/):
    metadata.pkl       – list of {name, smiles, mol_binary, props}
    smiles_index.pkl   – dict: canonical SMILES → [indices]
    substruct_lib.pkl  – RDKit SubstructLibrary (serialized)
    fp_morgan.npz      – (N, 2048) numpy uint8
    fp_rdkit.npz       – (N, 2048) numpy uint8
    fp_maccs.npz       – (N, 167)  numpy uint8
    fp_atompairs.npz   – (N, 2048) numpy uint8
    fp_torsions.npz    – (N, 2048) numpy uint8
"""

import argparse
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors, rdSubstructLibrary


# ── Fingerprint Generators (instantiate once) ────────────────────────────────

FP_GENERATORS = {
    "morgan": rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048),
    "rdkit": rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048),
    "atompairs": rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048),
    "torsions": rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048),
}

FP_SIZES = {
    "morgan": 2048,
    "rdkit": 2048,
    "maccs": 167,
    "atompairs": 2048,
    "torsions": 2048,
}


def fp_to_numpy(fp, size: int) -> np.ndarray:
    """Convert an RDKit fingerprint to a numpy uint8 array."""
    arr = np.zeros(size, dtype=np.uint8)
    for bit in fp.GetOnBits():
        arr[bit] = 1
    return arr


# ── Molecule Loading ─────────────────────────────────────────────────────────


def load_molecules(input_path: str) -> list[dict]:
    """Load molecules from SDF or SMI file."""
    ext = Path(input_path).suffix.lower()
    mols = []

    if ext in (".sdf", ".sd"):
        supplier = Chem.SDMolSupplier(input_path, removeHs=True, sanitize=True)
        for idx, mol in enumerate(tqdm(supplier, desc="Reading SDF")):
            if mol is None:
                continue
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else f"Mol_{idx + 1}"
            smiles = Chem.MolToSmiles(mol)
            props = {}
            for pname in mol.GetPropsAsDict():
                if pname != "_Name":
                    props[pname] = mol.GetPropsAsDict()[pname]
            mols.append({
                "name": name,
                "smiles": smiles,
                "mol": mol,
                "props": props,
            })

    elif ext in (".smi", ".csv", ".tsv", ".txt"):
        with open(input_path, "r") as f:
            lines = f.readlines()
        for idx, line in enumerate(tqdm(lines, desc="Reading SMILES")):
            parts = line.strip().split()
            if not parts:
                continue
            # Skip header
            if idx == 0 and ("SMILES" in line.upper() or "NAME" in line.upper()):
                continue
            smiles_str = parts[0]
            name = parts[1] if len(parts) > 1 else f"Mol_{idx + 1}"
            mol = Chem.MolFromSmiles(smiles_str)
            if mol is None:
                continue
            mols.append({
                "name": name,
                "smiles": smiles_str,
                "mol": mol,
                "props": {},
            })
    else:
        print(f"ERROR: Unsupported file format: {ext}")
        sys.exit(1)

    print(f"  Loaded {len(mols)} valid molecules")
    return mols


# ── Pre-computation ──────────────────────────────────────────────────────────


def precompute_fingerprints(mols: list[dict], cache_dir: str):
    """Compute all fingerprint types and save as numpy arrays."""
    n = len(mols)

    for fp_name, fp_size in FP_SIZES.items():
        print(f"\n  Computing {fp_name} fingerprints ({fp_size}-bit)...")
        fp_matrix = np.zeros((n, fp_size), dtype=np.uint8)

        for i, entry in enumerate(tqdm(mols, desc=f"  {fp_name}")):
            mol = entry["mol"]
            if fp_name == "maccs":
                fp = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
            else:
                fp = FP_GENERATORS[fp_name].GetFingerprint(mol)
            fp_matrix[i] = fp_to_numpy(fp, fp_size)

        out_path = os.path.join(cache_dir, f"fp_{fp_name}.npz")
        np.savez_compressed(out_path, fingerprints=fp_matrix)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"  Saved {out_path} ({size_mb:.1f} MB)")


def build_smiles_index(mols: list[dict], cache_dir: str):
    """Build canonical SMILES → indices mapping for O(1) exact match."""
    print("\n  Building canonical SMILES index...")
    index = defaultdict(list)
    for i, entry in enumerate(mols):
        canonical = Chem.MolToSmiles(entry["mol"])
        index[canonical].append(i)

    out_path = os.path.join(cache_dir, "smiles_index.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(dict(index), f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved {out_path} ({len(index)} unique SMILES)")


def build_substruct_library(mols: list[dict], cache_dir: str):
    """Build RDKit SubstructLibrary for fast substructure search."""
    print("\n  Building SubstructLibrary...")
    mol_holder = rdSubstructLibrary.CachedTrustedSmilesMolHolder()
    fp_holder = rdSubstructLibrary.PatternHolder()

    for entry in tqdm(mols, desc="  SubstructLib"):
        mol = entry["mol"]
        mol_holder.AddSmiles(Chem.MolToSmiles(mol))
        fp_holder.AddFingerprint(fp_holder.MakeFingerprint(mol))

    lib = rdSubstructLibrary.SubstructLibrary(mol_holder, fp_holder)

    out_path = os.path.join(cache_dir, "substruct_lib.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(lib, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  Saved {out_path} ({size_mb:.1f} MB, {len(mols)} molecules)")


def save_metadata(mols: list[dict], cache_dir: str):
    """Save molecule metadata (without mol objects, to save space)."""
    print("\n  Saving metadata...")
    metadata = []
    for entry in mols:
        metadata.append({
            "name": entry["name"],
            "smiles": entry["smiles"],
            "mol_binary": entry["mol"].ToBinary(),
            "props": entry["props"],
        })

    out_path = os.path.join(cache_dir, "metadata.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(metadata, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  Saved {out_path} ({size_mb:.1f} MB)")


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Pre-compute molecular fingerprints and search indices."
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input SDF or SMILES file path",
    )
    parser.add_argument(
        "--cache-dir", "-c",
        default="cache",
        help="Output cache directory (default: cache/)",
    )
    args = parser.parse_args()

    input_path = args.input
    cache_dir = args.cache_dir

    if not os.path.exists(input_path):
        print(f"ERROR: Input file not found: {input_path}")
        sys.exit(1)

    os.makedirs(cache_dir, exist_ok=True)
    print(f"{'=' * 60}")
    print(f"  Fingerprint Pre-computation")
    print(f"  Input:  {input_path}")
    print(f"  Cache:  {cache_dir}/")
    print(f"{'=' * 60}")

    t0 = time.time()

    # 1. Load molecules
    mols = load_molecules(input_path)
    if not mols:
        print("ERROR: No valid molecules found.")
        sys.exit(1)

    # 2. Save metadata
    save_metadata(mols, cache_dir)

    # 3. Build SMILES index
    build_smiles_index(mols, cache_dir)

    # 4. Build SubstructLibrary
    build_substruct_library(mols, cache_dir)

    # 5. Pre-compute fingerprints
    precompute_fingerprints(mols, cache_dir)

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Done! Total time: {elapsed:.1f}s")
    print(f"  Cache directory: {cache_dir}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
