from pathlib import Path

import scanpy as sc
import pandas as pd


# ==================================================
# 1. Define file paths
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "data/raw/Integrated_.h5ad"

PROCESSED_DIR = ROOT / "data/processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Load original dataset
# ==================================================

print("Loading original dataset...")

adata = sc.read_h5ad(RAW_PATH, backed="r")

print("Original dataset:", adata.shape)


# ==================================================
# 3. Extract H3D2 sample
# ==================================================

print("\nExtracting H3D2 sample...")

mask = adata.obs["batch"] == "H3D2"

adata_h3d2 = adata[mask, :].to_memory()

adata.file.close()

print("H3D2 dataset:", adata_h3d2.shape)


# ==================================================
# 4. Create unique cell IDs
# ==================================================

adata_h3d2.obs["original_barcode"] = (
    adata_h3d2.obs_names.astype(str)
)

adata_h3d2.obs_names_make_unique()

print(
    "Unique cell IDs:",
    adata_h3d2.obs_names.is_unique
)


# ==================================================
# 5. Save H3D2 dataset
# ==================================================

output_path = PROCESSED_DIR / "Integrated_subset.h5ad"

adata_h3d2.write_h5ad(output_path)

print("Saved:", output_path)


# ==================================================
# 6. Extract IFNb and untreated cells
# ==================================================

conditions = [
    "IFNb",
    "No stimulation"
]

adata_pair = adata_h3d2[
    adata_h3d2.obs["perturbation"].isin(conditions)
].copy()

print("\nSelected dataset:", adata_pair.shape)

print("\nPerturbation distribution:")

print(
    adata_pair.obs["perturbation"].value_counts()
)


# ==================================================
# 7. Inspect cell type distribution
# ==================================================

print("\nCell type distribution:")

print(
    pd.crosstab(
        adata_pair.obs["cell_type0528"],
        adata_pair.obs["perturbation"]
    )
)


# ==================================================
# 8. Save shared experimental dataset
# ==================================================

output_path = (
    PROCESSED_DIR / "H3D2_IFNb_control.h5ad"
)

adata_pair.write_h5ad(output_path)

print("\nSaved:", output_path)

print("\nData preparation completed!")