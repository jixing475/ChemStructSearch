"""
Chemical Structure Search — Streamlit App

A self-contained chemical structure search tool that supports:
  • Exact match (canonical SMILES comparison)
  • Substructure search (SMARTS / SMILES pattern matching)
  • Similarity search (fingerprint-based with configurable metrics)

Supports pre-computed fingerprint cache for scaling to 1M+ molecules.
Run `python precompute.py --input <file> --cache-dir cache/` to build cache.

Built on RDKit.
"""

import io
import os
import base64
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st
import pandas as pd
from PIL import Image

from rdkit import Chem
from rdkit.Chem import AllChem, Draw, Descriptors, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem import rdSubstructLibrary
from rdkit import DataStructs

# ── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Chemical Structure Search",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ────────────────────────────────────────────────────────────────────

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
CACHE_DIR = APP_DIR / "cache"

# ── Constants ────────────────────────────────────────────────────────────────

FINGERPRINT_TYPES = {
    "Morgan (ECFP4)": "morgan",
    "RDKit Fingerprint": "rdkit",
    "MACCS Keys": "maccs",
    "Atom Pairs": "atompairs",
    "Topological Torsions": "torsions",
}

FP_SIZES = {
    "morgan": 2048,
    "rdkit": 2048,
    "maccs": 167,
    "atompairs": 2048,
    "torsions": 2048,
}

FP_GENERATORS = {
    "morgan": rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048),
    "rdkit": rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048),
    "atompairs": rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048),
    "torsions": rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048),
}

SIMILARITY_METRICS = {
    "Tanimoto": "tanimoto",
    "Dice": "dice",
    "Cosine": "cosine",
}

DEMO_QUERIES = {
    "— Select a demo —": "",
    "Benzene ring (substructure)": "c1ccccc1",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "Phenol": "Oc1ccccc1",
    "Sulfonamide (substructure)": "[#7]S(=O)(=O)",
    "Carboxylic acid (substructure)": "C(=O)[OH]",
}


# ── MoleculeDatabase (cache-aware) ──────────────────────────────────────────


class MoleculeDatabase:
    """Molecule database that uses pre-computed cache if available."""

    def __init__(self):
        self.metadata = []           # list of {name, smiles, mol_binary, props}
        self.mols = []               # list of RDKit Mol objects (lazy)
        self.smiles_index = {}       # canonical SMILES -> [indices]
        self.substruct_lib = None    # RDKit SubstructLibrary
        self.fp_cache = {}           # fp_type -> numpy (N, bits) uint8
        self.cached = False
        self.size = 0

    @staticmethod
    @st.cache_resource
    def load_from_cache(cache_dir: str) -> "MoleculeDatabase":
        """Load pre-computed cache from disk."""
        db = MoleculeDatabase()
        cache_path = Path(cache_dir)

        # Load metadata
        with open(cache_path / "metadata.pkl", "rb") as f:
            db.metadata = pickle.load(f)
        db.size = len(db.metadata)

        # Reconstruct mol objects from binary
        db.mols = []
        for entry in db.metadata:
            mol = Chem.Mol(entry["mol_binary"])
            db.mols.append(mol)

        # Load SMILES index
        with open(cache_path / "smiles_index.pkl", "rb") as f:
            db.smiles_index = pickle.load(f)

        # Load SubstructLibrary
        with open(cache_path / "substruct_lib.pkl", "rb") as f:
            db.substruct_lib = pickle.load(f)

        # Load fingerprints
        for fp_name in FP_SIZES.keys():
            fp_file = cache_path / f"fp_{fp_name}.npz"
            if fp_file.exists():
                data = np.load(str(fp_file))
                db.fp_cache[fp_name] = data["fingerprints"]

        db.cached = True
        return db

    @staticmethod
    def load_sdf(file_path: str) -> "MoleculeDatabase":
        """Load molecules from SDF file (no cache, on-the-fly)."""
        db = MoleculeDatabase()
        supplier = Chem.SDMolSupplier(file_path, removeHs=True, sanitize=True)
        for idx, mol in enumerate(supplier):
            if mol is None:
                continue
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else f"Mol_{idx + 1}"
            smiles = Chem.MolToSmiles(mol)
            props = {}
            for pname in mol.GetPropsAsDict():
                if pname != "_Name":
                    props[pname] = mol.GetPropsAsDict()[pname]
            db.metadata.append({
                "name": name,
                "smiles": smiles,
                "mol_binary": mol.ToBinary(),
                "props": props,
            })
            db.mols.append(mol)
        db.size = len(db.mols)
        return db

    @staticmethod
    def load_smi(file_path: str) -> "MoleculeDatabase":
        """Load molecules from SMILES file (no cache, on-the-fly)."""
        db = MoleculeDatabase()
        with open(file_path, "r") as f:
            lines = f.readlines()
        for idx, line in enumerate(lines):
            parts = line.strip().split()
            if not parts:
                continue
            if idx == 0 and ("SMILES" in line.upper() or "NAME" in line.upper()):
                continue
            smiles = parts[0]
            name = parts[1] if len(parts) > 1 else f"Mol_{idx + 1}"
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            db.metadata.append({
                "name": name,
                "smiles": smiles,
                "mol_binary": mol.ToBinary(),
                "props": {},
            })
            db.mols.append(mol)
        db.size = len(db.mols)
        return db

    @staticmethod
    def load_upload(uploaded_file) -> "MoleculeDatabase":
        """Load molecules from an uploaded file."""
        suffix = uploaded_file.name.split(".")[-1].lower()
        with tempfile.NamedTemporaryFile(suffix=f".{suffix}", delete=False) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        try:
            if suffix in ("sdf", "sd"):
                return MoleculeDatabase.load_sdf(tmp_path)
            elif suffix in ("smi", "csv", "tsv", "txt"):
                return MoleculeDatabase.load_smi(tmp_path)
            else:
                return MoleculeDatabase()
        finally:
            os.unlink(tmp_path)

    def get_mol(self, idx: int) -> Chem.Mol:
        """Get mol object by index."""
        return self.mols[idx]

    def get_name(self, idx: int) -> str:
        return self.metadata[idx]["name"]

    def get_smiles(self, idx: int) -> str:
        return self.metadata[idx]["smiles"]


# ── Fingerprint & Similarity Helpers ─────────────────────────────────────────


def fp_to_numpy(fp, size: int) -> np.ndarray:
    """Convert an RDKit fingerprint to a numpy uint8 array."""
    arr = np.zeros(size, dtype=np.uint8)
    for bit in fp.GetOnBits():
        arr[bit] = 1
    return arr


def get_query_fingerprint_numpy(mol, fp_type: str) -> np.ndarray:
    """Compute fingerprint for a query molecule, return as numpy array."""
    size = FP_SIZES[fp_type]
    if fp_type == "maccs":
        fp = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
    else:
        fp = FP_GENERATORS[fp_type].GetFingerprint(mol)
    return fp_to_numpy(fp, size)


def bulk_tanimoto_numpy(query_fp: np.ndarray, db_fps: np.ndarray) -> np.ndarray:
    """Vectorized Tanimoto similarity: query (1D) vs db matrix (2D)."""
    # query_fp: (bits,), db_fps: (N, bits), both uint8 {0,1}
    q = query_fp.astype(np.float32)
    d = db_fps.astype(np.float32)
    intersection = d @ q                    # (N,)
    count_q = q.sum()                       # scalar
    count_d = d.sum(axis=1)                 # (N,)
    union = count_q + count_d - intersection
    # Avoid division by zero
    sim = np.where(union > 0, intersection / union, 0.0)
    return sim


def bulk_dice_numpy(query_fp: np.ndarray, db_fps: np.ndarray) -> np.ndarray:
    """Vectorized Dice similarity."""
    q = query_fp.astype(np.float32)
    d = db_fps.astype(np.float32)
    intersection = d @ q
    count_q = q.sum()
    count_d = d.sum(axis=1)
    denom = count_q + count_d
    sim = np.where(denom > 0, 2.0 * intersection / denom, 0.0)
    return sim


def bulk_cosine_numpy(query_fp: np.ndarray, db_fps: np.ndarray) -> np.ndarray:
    """Vectorized Cosine similarity."""
    q = query_fp.astype(np.float32)
    d = db_fps.astype(np.float32)
    dot = d @ q
    norm_q = np.sqrt(q.sum())
    norm_d = np.sqrt(d.sum(axis=1))
    denom = norm_q * norm_d
    sim = np.where(denom > 0, dot / denom, 0.0)
    return sim


BULK_SIMILARITY_FN = {
    "tanimoto": bulk_tanimoto_numpy,
    "dice": bulk_dice_numpy,
    "cosine": bulk_cosine_numpy,
}


# ── Search Functions ─────────────────────────────────────────────────────────


def search_exact(query_mol, db: MoleculeDatabase) -> list[dict]:
    """Exact match using canonical SMILES (O(1) with cache, O(N) without)."""
    query_smiles = Chem.MolToSmiles(query_mol)
    results = []

    if db.cached and db.smiles_index:
        # O(1) lookup
        indices = db.smiles_index.get(query_smiles, [])
        for idx in indices:
            results.append({
                "idx": idx,
                "name": db.get_name(idx),
                "smiles": db.get_smiles(idx),
                "mol": db.get_mol(idx),
                "score": 1.0,
                "highlight_atoms": [],
                "highlight_bonds": [],
            })
    else:
        # Fallback: linear scan
        for idx in range(db.size):
            if Chem.MolToSmiles(db.get_mol(idx)) == query_smiles:
                results.append({
                    "idx": idx,
                    "name": db.get_name(idx),
                    "smiles": db.get_smiles(idx),
                    "mol": db.get_mol(idx),
                    "score": 1.0,
                    "highlight_atoms": [],
                    "highlight_bonds": [],
                })
    return results


def search_substructure(query_mol, db: MoleculeDatabase) -> list[dict]:
    """Substructure search using SubstructLibrary (fast) or linear scan."""
    results = []

    if db.cached and db.substruct_lib is not None:
        # Fast C++ path via SubstructLibrary for screening
        lib = db.substruct_lib
        try:
            matching_indices = lib.GetMatches(query_mol)
        except Exception:
            matching_indices = []
    else:
        # Linear scan
        matching_indices = []
        for idx in range(db.size):
            mol = db.get_mol(idx)
            if mol and mol.HasSubstructMatch(query_mol):
                matching_indices.append(idx)

    # For each match, get highlight info
    for idx in matching_indices:
        mol = db.get_mol(idx)
        if mol is None:
            continue
        match = mol.GetSubstructMatch(query_mol)
        highlight_bonds = []
        if match:
            for bond in query_mol.GetBonds():
                begin = match[bond.GetBeginAtomIdx()]
                end = match[bond.GetEndAtomIdx()]
                bond_obj = mol.GetBondBetweenAtoms(begin, end)
                if bond_obj:
                    highlight_bonds.append(bond_obj.GetIdx())
        results.append({
            "idx": idx,
            "name": db.get_name(idx),
            "smiles": db.get_smiles(idx),
            "mol": mol,
            "score": None,
            "highlight_atoms": list(match) if match else [],
            "highlight_bonds": highlight_bonds,
        })
    return results


def search_similarity(
    query_mol, db: MoleculeDatabase, fp_type: str, metric: str, cutoff: float
) -> list[dict]:
    """Similarity search — vectorized numpy if cached, else per-molecule."""
    query_fp_np = get_query_fingerprint_numpy(query_mol, fp_type)

    if db.cached and fp_type in db.fp_cache:
        # Vectorized bulk similarity
        db_fps = db.fp_cache[fp_type]
        sim_fn = BULK_SIMILARITY_FN[metric]
        scores = sim_fn(query_fp_np, db_fps)

        # Filter by cutoff
        mask = scores >= cutoff
        indices = np.where(mask)[0]
        scored = [(int(idx), float(scores[idx])) for idx in indices]
        scored.sort(key=lambda x: x[1], reverse=True)
    else:
        # Fallback: per-molecule
        scored = []
        for idx in range(db.size):
            mol = db.get_mol(idx)
            if mol is None:
                continue
            db_fp_np = get_query_fingerprint_numpy(mol, fp_type)
            sim_fn = BULK_SIMILARITY_FN[metric]
            sim = float(sim_fn(query_fp_np, db_fp_np.reshape(1, -1))[0])
            if sim >= cutoff:
                scored.append((idx, sim))
        scored.sort(key=lambda x: x[1], reverse=True)

    results = []
    for idx, score in scored:
        results.append({
            "idx": idx,
            "name": db.get_name(idx),
            "smiles": db.get_smiles(idx),
            "mol": db.get_mol(idx),
            "score": round(score, 4),
            "highlight_atoms": [],
            "highlight_bonds": [],
        })
    return results


# ── Display Helpers ──────────────────────────────────────────────────────────


def mol_to_img_base64(mol, size=(250, 200), highlight_atoms=None, highlight_bonds=None):
    """Convert an RDKit mol to a base64-encoded PNG for display."""
    if mol is None:
        return ""
    try:
        drawer = Draw.MolDraw2DCairo(size[0], size[1])
        opts = drawer.drawOptions()
        opts.clearBackground = True
        if highlight_atoms:
            drawer.DrawMolecule(
                mol,
                highlightAtoms=highlight_atoms,
                highlightBonds=highlight_bonds or [],
            )
        else:
            drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        png_data = drawer.GetDrawingText()
        return base64.b64encode(png_data).decode("utf-8")
    except Exception:
        img = Draw.MolToImage(mol, size=size)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def results_to_sdf(results: list[dict]) -> str:
    """Convert search results to an SDF string for download."""
    writer = Chem.SDWriter(sdf_buffer := io.StringIO())
    for entry in results:
        mol = entry["mol"]
        if mol is None:
            continue
        mol.SetProp("_Name", entry["name"])
        if entry.get("score") is not None:
            mol.SetProp("SimilarityScore", str(entry["score"]))
        writer.write(mol)
    writer.close()
    return sdf_buffer.getvalue()


# ── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Header */
.main-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0d9488 100%);
    padding: 1.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 4px 24px rgba(15, 23, 42, 0.3);
}
.main-header h1 {
    color: #ffffff;
    font-size: 1.8rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.02em;
}
.main-header p {
    color: #94a3b8;
    font-size: 0.9rem;
    margin: 0.3rem 0 0 0;
}

/* Query molecule card */
.query-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    margin-bottom: 1rem;
}
.query-card img {
    border-radius: 8px;
}

/* Result card */
.result-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 0.75rem;
    transition: box-shadow 0.2s, transform 0.1s;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.result-card:hover {
    box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    transform: translateY(-1px);
}
.result-card img {
    border-radius: 8px;
    margin-bottom: 0.5rem;
}
.mol-name {
    font-weight: 600;
    font-size: 0.95rem;
    color: #1e293b;
    margin-bottom: 0.25rem;
}
.mol-smiles {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #64748b;
    word-break: break-all;
    line-height: 1.4;
}
.sim-badge {
    display: inline-block;
    background: linear-gradient(135deg, #10b981, #059669);
    color: white;
    font-weight: 600;
    font-size: 0.8rem;
    padding: 0.15rem 0.6rem;
    border-radius: 20px;
    margin-top: 0.3rem;
}

/* Stats bar */
.stats-bar {
    background: linear-gradient(135deg, #f0fdf4, #ecfdf5);
    border: 1px solid #bbf7d0;
    border-radius: 10px;
    padding: 0.75rem 1.25rem;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.stats-bar .number {
    font-weight: 700;
    font-size: 1.3rem;
    color: #059669;
}
.stats-bar .label {
    color: #4b5563;
    font-size: 0.9rem;
}

/* Cache indicator */
.cache-badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
}
.cache-on {
    background: #dcfce7;
    color: #166534;
}
.cache-off {
    background: #fef3c7;
    color: #92400e;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: #f8fafc;
}
section[data-testid="stSidebar"] .stRadio > label {
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🧪 Chemical Structure Search</h1>
    <p>Exact Match · Substructure · Similarity — powered by RDKit</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🔍 Search Type")
    search_type = st.radio(
        "Select search type",
        ["Exact", "Substructure", "Similarity"],
        index=1,
        label_visibility="collapsed",
    )

    # Similarity parameters
    if search_type == "Similarity":
        st.markdown("---")
        st.markdown("### 📊 Similarity Criteria")

        fp_type_label = st.selectbox(
            "Fingerprint Type",
            list(FINGERPRINT_TYPES.keys()),
            index=0,
        )
        fp_type = FINGERPRINT_TYPES[fp_type_label]

        metric_label = st.selectbox(
            "Similarity Metric",
            list(SIMILARITY_METRICS.keys()),
            index=0,
        )
        metric = SIMILARITY_METRICS[metric_label]

        similarity_cutoff = st.slider(
            "Similarity Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.4,
            step=0.05,
            format="%.2f",
        )

    st.markdown("---")
    st.markdown("### 📂 Search Dataset")

    dataset_option = st.selectbox(
        "Select dataset",
        [
            "Sample.sdf (Investigational Drugs)",
            "Sample.smi (SMILES format)",
            "Upload your own file",
        ],
        index=0,
        label_visibility="collapsed",
    )

    uploaded_file = None
    if dataset_option == "Upload your own file":
        uploaded_file = st.file_uploader(
            "Upload SDF or SMILES file",
            type=["sdf", "sd", "smi", "csv", "tsv", "txt"],
        )

    # Cache status
    cache_exists = CACHE_DIR.exists() and (CACHE_DIR / "metadata.pkl").exists()
    if cache_exists and "sdf" in dataset_option.lower():
        st.markdown(
            '<span class="cache-badge cache-on">⚡ Cache Active</span>',
            unsafe_allow_html=True,
        )
    elif dataset_option != "Upload your own file":
        st.markdown(
            '<span class="cache-badge cache-off">💡 No Cache (run precompute.py)</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 💡 Demo Queries")
    demo_choice = st.selectbox(
        "Quick demo molecules",
        list(DEMO_QUERIES.keys()),
        index=0,
        label_visibility="collapsed",
    )

# ── Main Area ────────────────────────────────────────────────────────────────

# Query input
col_input, col_preview = st.columns([2, 1])

with col_input:
    st.markdown("#### Enter Query Molecule")

    default_smiles = DEMO_QUERIES.get(demo_choice, "")
    query_input = st.text_input(
        "SMILES or SMARTS pattern",
        value=default_smiles,
        placeholder="e.g. c1ccccc1  or  CC(=O)Oc1ccccc1C(=O)O",
        help="Enter a SMILES string for Exact/Similarity search, or a SMARTS/SMILES pattern for Substructure search.",
    )

with col_preview:
    st.markdown("#### Query Preview")
    if query_input.strip():
        if search_type == "Substructure":
            query_mol = Chem.MolFromSmarts(query_input.strip())
            if query_mol is None:
                query_mol = Chem.MolFromSmiles(query_input.strip())
        else:
            query_mol = Chem.MolFromSmiles(query_input.strip())
            if query_mol is None:
                query_mol = Chem.MolFromSmarts(query_input.strip())

        if query_mol is not None:
            img_b64 = mol_to_img_base64(query_mol, size=(280, 200))
            st.markdown(
                f'<div class="query-card"><img src="data:image/png;base64,{img_b64}" /></div>',
                unsafe_allow_html=True,
            )
        else:
            st.error("❌ Invalid SMILES/SMARTS. Please check your input.")
            query_mol = None
    else:
        query_mol = None
        st.info("Enter a SMILES/SMARTS string to preview the molecule.")

# Search button
search_clicked = st.button("🔎 Search", type="primary", use_container_width=True)

# ── Perform Search ───────────────────────────────────────────────────────────

if search_clicked and query_mol is not None:
    # Load database
    with st.spinner("Loading molecule database..."):
        if dataset_option == "Upload your own file":
            if uploaded_file is not None:
                db = MoleculeDatabase.load_upload(uploaded_file)
            else:
                st.warning("Please upload a file first.")
                st.stop()
        elif "sdf" in dataset_option.lower():
            if cache_exists:
                db = MoleculeDatabase.load_from_cache(str(CACHE_DIR))
            else:
                db = MoleculeDatabase.load_sdf(str(DATA_DIR / "Sample.sdf"))
        else:
            db = MoleculeDatabase.load_smi(str(DATA_DIR / "Sample.smi"))

    if db.size == 0:
        st.error("No valid molecules found in the dataset.")
        st.stop()

    # Perform search
    t_start = time.time()
    with st.spinner(f"Performing {search_type.lower()} search..."):
        if search_type == "Exact":
            results = search_exact(query_mol, db)
        elif search_type == "Substructure":
            results = search_substructure(query_mol, db)
        elif search_type == "Similarity":
            results = search_similarity(
                query_mol, db, fp_type, metric, similarity_cutoff
            )
        else:
            results = []
    t_elapsed = time.time() - t_start

    # ── Display Results ──────────────────────────────────────────────────

    st.markdown("---")

    cache_label = " ⚡ cached" if db.cached else ""
    st.markdown(
        f"""<div class="stats-bar">
            <span class="number">{len(results)}</span>
            <span class="label">molecule{'s' if len(results) != 1 else ''} found
            (searched {db.size} molecules{cache_label}, {search_type} mode, {t_elapsed:.3f}s)</span>
        </div>""",
        unsafe_allow_html=True,
    )

    if not results:
        st.info("No molecules matched your search criteria. Try adjusting your query or lowering the similarity threshold.")
    else:
        # Download button
        sdf_data = results_to_sdf(results)
        st.download_button(
            label="⬇️ Download Results (SDF)",
            data=sdf_data,
            file_name="search_results.sdf",
            mime="chemical/x-mdl-sdfile",
        )

        # Display results in a grid
        cols_per_row = 4
        for row_start in range(0, len(results), cols_per_row):
            cols = st.columns(cols_per_row)
            for col_idx, result_idx in enumerate(
                range(row_start, min(row_start + cols_per_row, len(results)))
            ):
                entry = results[result_idx]
                with cols[col_idx]:
                    img_b64 = mol_to_img_base64(
                        entry["mol"],
                        size=(280, 200),
                        highlight_atoms=entry.get("highlight_atoms", None) or None,
                        highlight_bonds=entry.get("highlight_bonds", None) or None,
                    )
                    score_html = ""
                    if entry.get("score") is not None:
                        score = entry["score"]
                        score_html = f'<span class="sim-badge">Similarity: {score:.4f}</span>'

                    smiles_display = entry["smiles"]
                    if len(smiles_display) > 60:
                        smiles_display = smiles_display[:57] + "..."

                    st.markdown(
                        f"""<div class="result-card">
                            <img src="data:image/png;base64,{img_b64}" width="100%" />
                            <div class="mol-name">{entry['name']}</div>
                            <div class="mol-smiles">{smiles_display}</div>
                            {score_html}
                        </div>""",
                        unsafe_allow_html=True,
                    )

elif search_clicked and query_mol is None:
    st.error("Please enter a valid SMILES/SMARTS pattern before searching.")

# ── Footer ───────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#94a3b8; font-size:0.8rem;'>"
    "Chemical Structure Search · Built with RDKit & Streamlit · "
    "Powered by <a href='https://www.rdkit.org/' style='color:#64748b;'>RDKit</a>"
    "</div>",
    unsafe_allow_html=True,
)
