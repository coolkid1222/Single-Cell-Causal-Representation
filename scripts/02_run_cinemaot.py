from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import scanpy as sc
import cinemaot as co


# ==================================================
# 1. Define paths
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data/processed/H3D2_IFNb_control.h5ad"
)

RESULTS = ROOT / "results"

for folder in [
    "representation",
    "matching",
    "treatment_effect",
    "metadata"
]:
    (RESULTS / folder).mkdir(
        parents=True,
        exist_ok=True
    )


# ==================================================
# 2. Define CINEMA-OT parameters
# ==================================================

PARAMS = {
    "obs_label": "perturbation",
    "ref_label": "IFNb",
    "expr_label": "No stimulation",
    "dim": 20,
    "thres": 0.5,
    "smoothness": 1e-5,
    "eps": 1e-3,
    "mode": "parametric",
    "preweight_label": "cell_type0528"
}


# ==================================================
# 3. Load data
# ==================================================

print("Loading dataset...")

adata = sc.read_h5ad(DATA_PATH)

print(adata)

print(
    adata.obs["perturbation"].value_counts()
)


# ==================================================
# 4. Recalculate PCA
# ==================================================

print("\nRunning PCA...")

sc.pp.pca(
    adata,
    random_state=0
)

print(
    "PCA shape:",
    adata.obsm["X_pca"].shape
)

np.save(
    RESULTS / "representation/pca.npy",
    adata.obsm["X_pca"]
)


# ==================================================
# 5. Run CINEMA-OT
# ==================================================

print("\nRunning CINEMA-OT...")

start_time = time.perf_counter()

cf, ot, te = co.cinemaot.cinemaot_unweighted(
    adata,
    **PARAMS
)

runtime = time.perf_counter() - start_time

print("\nCINEMA-OT completed!")

print("Runtime:", runtime, "seconds")


# ==================================================
# 6. Inspect results
# ==================================================

print("\nConfounder representation:", cf.shape)

print("OT matrix:", ot.shape)

print("Treatment effect:", te.shape)

print(
    "OT matrix memory (MB):",
    ot.nbytes / 1024**2
)

print(
    "Non-finite OT values:",
    np.sum(~np.isfinite(ot))
)

# Validate model outputs

assert cf.shape[0] == adata.n_obs

assert ot.shape == (
    (adata.obs["perturbation"] == "IFNb").sum(),
    (adata.obs["perturbation"] == "No stimulation").sum()
)

assert te.shape == (
    ot.shape[0],
    adata.n_vars
)

assert np.isfinite(cf).all(), "Invalid confounder values"

assert np.isfinite(ot).all(), "Invalid OT values"

assert np.isfinite(te.X).all(), "Invalid TE values"

assert (ot >= 0).all(), "Negative transport weights"

assert (ot.sum(axis=1) > 0).all(), "Zero OT row sums"

print("All output validation checks passed!")

# ==================================================
# 7. Save representation
# ==================================================

np.save(
    RESULTS / "representation/confounder.npy",
    cf
)


# ==================================================
# 8. Save OT matrix
# ==================================================

np.save(
    RESULTS / "matching/ot_matrix.npy",
    ot
)


# ==================================================
# 9. Save treatment effect
# ==================================================

te.write_h5ad(
    RESULTS / "treatment_effect/TE.h5ad"
)


# ==================================================
# 10. Save cell metadata
# ==================================================

adata.obs.to_csv(
    RESULTS / "metadata/cell_metadata.csv"
)

row_cells = adata.obs_names[
    adata.obs["perturbation"] == "IFNb"
]

column_cells = adata.obs_names[
    adata.obs["perturbation"] == "No stimulation"
]

pd.Series(
    row_cells,
    name="cell_id"
).to_csv(
    RESULTS / "matching/ot_row_cells.csv",
    index=False
)

pd.Series(
    column_cells,
    name="cell_id"
).to_csv(
    RESULTS / "matching/ot_column_cells.csv",
    index=False
)


# ==================================================
# 11. Save experimental parameters
# ==================================================

with open(
    RESULTS / "metadata/parameters.json",
    "w"
) as f:

    json.dump(
        PARAMS,
        f,
        indent=4
    )


# ==================================================
# 12. Save runtime information
# ==================================================

summary = {
    "model": "CINEMA-OT",
    "n_cells": adata.n_obs,
    "n_genes": adata.n_vars,
    "n_confounder_components": cf.shape[1],
    "n_treated_cells": len(row_cells),
    "n_control_cells": len(column_cells),
    "runtime_seconds": runtime,
    "ot_shape": list(ot.shape),
    "te_shape": list(te.shape)
}

with open(
    RESULTS / "metadata/run_summary.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )

print("\nAll baseline outputs saved!")