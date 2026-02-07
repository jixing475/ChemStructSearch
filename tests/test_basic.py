"""Basic tests for the Chemical Structure Search app."""

from rdkit import Chem
from rdkit.Chem import AllChem, Draw, rdMolDescriptors
from rdkit import DataStructs
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

def test_substructure_search():
    """Test substructure search logic."""
    query = Chem.MolFromSmarts("c1ccccc1")  # benzene ring
    target1 = Chem.MolFromSmiles("c1ccc(CC)cc1")  # ethylbenzene
    target2 = Chem.MolFromSmiles("CCCCCC")  # hexane (no ring)

    assert target1.HasSubstructMatch(query), "Benzene should match ethylbenzene"
    assert not target2.HasSubstructMatch(query), "Hexane should not match benzene"
    print("✅ Substructure search: PASSED")


def test_exact_search():
    """Test exact match via canonical SMILES."""
    mol1 = Chem.MolFromSmiles("c1ccccc1CC")
    mol2 = Chem.MolFromSmiles("CCc1ccccc1")
    mol3 = Chem.MolFromSmiles("c1ccccc1")

    smiles1 = Chem.MolToSmiles(mol1)
    smiles2 = Chem.MolToSmiles(mol2)
    smiles3 = Chem.MolToSmiles(mol3)

    assert smiles1 == smiles2, "Canonical SMILES should match for equivalent molecules"
    assert smiles1 != smiles3, "Different molecules should have different canonical SMILES"
    print("✅ Exact search: PASSED")


def test_similarity_search():
    """Test similarity calculation."""
    mol1 = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
    mol2 = Chem.MolFromSmiles("CC(=O)Oc1ccccc1")  # phenyl acetate
    mol3 = Chem.MolFromSmiles("CCCCCCCCCCCC")  # dodecane

    fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2, nBits=2048)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2, nBits=2048)
    fp3 = AllChem.GetMorganFingerprintAsBitVect(mol3, 2, nBits=2048)

    sim_12 = DataStructs.TanimotoSimilarity(fp1, fp2)
    sim_13 = DataStructs.TanimotoSimilarity(fp1, fp3)

    assert sim_12 > sim_13, f"Aspirin-phenylacetate ({sim_12:.3f}) should be more similar than aspirin-dodecane ({sim_13:.3f})"
    assert 0 < sim_12 <= 1, "Similarity should be between 0 and 1"
    print(f"✅ Similarity search: PASSED (aspirin~phenylacetate={sim_12:.3f}, aspirin~dodecane={sim_13:.3f})")


def test_fingerprint_types():
    """Test all fingerprint types."""
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")

    fp_morgan = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    fp_rdkit = Chem.RDKFingerprint(mol, fpSize=2048)
    fp_maccs = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
    fp_atompairs = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=2048)
    fp_torsions = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol, nBits=2048)

    assert fp_morgan is not None
    assert fp_rdkit is not None
    assert fp_maccs is not None
    assert fp_atompairs is not None
    assert fp_torsions is not None
    print("✅ All fingerprint types: PASSED")


def test_sdf_loading():
    """Test SDF file loading."""
    sdf_path = os.path.join(DATA_DIR, "Sample.sdf")
    supplier = Chem.SDMolSupplier(sdf_path, removeHs=True, sanitize=True)
    mols = [m for m in supplier if m is not None]
    assert len(mols) > 50, f"Expected 50+ molecules, got {len(mols)}"
    print(f"✅ SDF loading: PASSED ({len(mols)} molecules loaded)")


def test_molecule_rendering():
    """Test molecule image generation."""
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    img = Draw.MolToImage(mol, size=(250, 200))
    assert img is not None
    assert img.size == (250, 200)
    print("✅ Molecule rendering: PASSED")


def test_substructure_highlighting():
    """Test substructure highlighting."""
    query = Chem.MolFromSmarts("c1ccccc1")
    target = Chem.MolFromSmiles("c1ccc(CC)cc1")
    match = target.GetSubstructMatch(query)
    assert len(match) == 6, "Should match 6 atoms of benzene ring"
    print("✅ Substructure highlighting: PASSED")


if __name__ == "__main__":
    test_substructure_search()
    test_exact_search()
    test_similarity_search()
    test_fingerprint_types()
    test_sdf_loading()
    test_molecule_rendering()
    test_substructure_highlighting()
    print("\n🎉 All tests passed!")
