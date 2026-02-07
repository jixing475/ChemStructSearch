"""Test that cached search results match on-the-fly results."""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit import DataStructs

# Import from app
from app import (
    MoleculeDatabase,
    search_exact,
    search_substructure,
    search_similarity,
    get_query_fingerprint_numpy,
    bulk_tanimoto_numpy,
    FP_SIZES,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")


def test_cache_loading():
    """Test that cache loads correctly."""
    db = MoleculeDatabase.load_from_cache(CACHE_DIR)
    assert db.cached, "Database should be marked as cached"
    assert db.size == 100, f"Expected 100 molecules, got {db.size}"
    assert len(db.fp_cache) == 5, f"Expected 5 fingerprint types, got {len(db.fp_cache)}"
    assert "morgan" in db.fp_cache
    assert db.fp_cache["morgan"].shape == (100, 2048)
    assert db.substruct_lib is not None
    assert len(db.smiles_index) > 0
    print("✅ Cache loading: PASSED")
    return db


def test_exact_search_cached(db):
    """Test exact search with cache."""
    # Use a known SMILES from the dataset
    known_smiles = db.get_smiles(0)
    query_mol = Chem.MolFromSmiles(known_smiles)
    results = search_exact(query_mol, db)
    assert len(results) >= 1, "Should find at least 1 exact match"
    assert results[0]["smiles"] == known_smiles or Chem.MolToSmiles(Chem.MolFromSmiles(results[0]["smiles"])) == Chem.MolToSmiles(query_mol)
    print(f"✅ Exact search (cached): PASSED ({len(results)} match(es) for {db.get_name(0)})")


def test_substructure_cached(db):
    """Test substructure search with cache."""
    query = Chem.MolFromSmarts("c1ccccc1")  # benzene
    results = search_substructure(query, db)
    assert len(results) > 0, "Benzene should match many molecules"
    print(f"✅ Substructure search (cached): PASSED ({len(results)} matches for benzene)")
    return len(results)


def test_substructure_vs_linear():
    """Compare SubstructLibrary results with linear scan."""
    db_cached = MoleculeDatabase.load_from_cache(CACHE_DIR)
    db_linear = MoleculeDatabase.load_sdf(os.path.join(DATA_DIR, "Sample.sdf"))

    query = Chem.MolFromSmarts("c1ccccc1")

    results_cached = search_substructure(query, db_cached)
    results_linear = search_substructure(query, db_linear)

    cached_names = sorted([r["name"] for r in results_cached])
    linear_names = sorted([r["name"] for r in results_linear])

    assert cached_names == linear_names, (
        f"Mismatch!\n  Cached: {cached_names}\n  Linear: {linear_names}"
    )
    print(f"✅ Substructure cached vs linear: IDENTICAL ({len(results_cached)} matches)")


def test_similarity_cached(db):
    """Test similarity search with cache."""
    query = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
    results = search_similarity(query, db, "morgan", "tanimoto", 0.2)
    assert len(results) > 0, "Should find similar molecules to aspirin"
    # Check scores are sorted descending
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True), "Results should be sorted by score descending"
    print(f"✅ Similarity search (cached): PASSED ({len(results)} matches, top score={scores[0]:.4f})")


def test_similarity_vs_linear():
    """Compare cached similarity results with linear scan."""
    db_cached = MoleculeDatabase.load_from_cache(CACHE_DIR)
    db_linear = MoleculeDatabase.load_sdf(os.path.join(DATA_DIR, "Sample.sdf"))

    query = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")

    results_cached = search_similarity(query, db_cached, "morgan", "tanimoto", 0.1)
    results_linear = search_similarity(query, db_linear, "morgan", "tanimoto", 0.1)

    cached_scores = {r["name"]: r["score"] for r in results_cached}
    linear_scores = {r["name"]: r["score"] for r in results_linear}

    assert set(cached_scores.keys()) == set(linear_scores.keys()), (
        f"Different molecules returned!\n"
        f"  Only in cached: {set(cached_scores.keys()) - set(linear_scores.keys())}\n"
        f"  Only in linear: {set(linear_scores.keys()) - set(cached_scores.keys())}"
    )

    for name in cached_scores:
        diff = abs(cached_scores[name] - linear_scores[name])
        assert diff < 0.01, f"Score mismatch for {name}: cached={cached_scores[name]}, linear={linear_scores[name]}"

    print(f"✅ Similarity cached vs linear: IDENTICAL ({len(results_cached)} matches)")


def test_performance(db):
    """Benchmark cached similarity search."""
    query = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    
    # Warm up
    search_similarity(query, db, "morgan", "tanimoto", 0.1)

    # Time it
    t0 = time.time()
    for _ in range(100):
        search_similarity(query, db, "morgan", "tanimoto", 0.1)
    t_cached = (time.time() - t0) / 100

    db_linear = MoleculeDatabase.load_sdf(os.path.join(DATA_DIR, "Sample.sdf"))
    t0 = time.time()
    for _ in range(100):
        search_similarity(query, db_linear, "morgan", "tanimoto", 0.1)
    t_linear = (time.time() - t0) / 100

    speedup = t_linear / t_cached if t_cached > 0 else float('inf')
    print(f"✅ Performance: cached={t_cached*1000:.2f}ms, linear={t_linear*1000:.2f}ms, speedup={speedup:.1f}x")


if __name__ == "__main__":
    db = test_cache_loading()
    test_exact_search_cached(db)
    test_substructure_cached(db)
    test_substructure_vs_linear()
    test_similarity_cached(db)
    test_similarity_vs_linear()
    test_performance(db)
    print("\n🎉 All cache tests passed!")
