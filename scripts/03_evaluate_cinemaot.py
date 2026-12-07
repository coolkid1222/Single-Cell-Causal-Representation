from pathlib import Path
import json

import numpy as np
import pandas as pd
import scanpy as sc

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


# ==================================================
# 1. Define paths
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

EVALUATION = RESULTS / "evaluation"

EVALUATION.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Load baseline results
# ==================================================

print("Loading baseline results...")

cf = np.load(
    RESULTS / "representation/confounder.npy"
)

pca = np.load(
    RESULTS / "representation/pca.npy"
)

ot = np.load(
    RESULTS / "matching/ot_matrix.npy"
)

te = sc.read_h5ad(
    RESULTS / "treatment_effect/TE.h5ad"
)

metadata = pd.read_csv(
    RESULTS / "metadata/cell_metadata.csv",
    index_col=0
)

row_cells = pd.read_csv(
    RESULTS / "matching/ot_row_cells.csv"
)["cell_id"]

column_cells = pd.read_csv(
    RESULTS / "matching/ot_column_cells.csv"
)["cell_id"]

assert metadata.index.is_unique

assert cf.shape[0] == len(metadata)

assert pca.shape[0] == len(metadata)

assert ot.shape == (
    len(row_cells),
    len(column_cells)
)

assert list(te.obs_names) == list(row_cells)

assert np.isfinite(ot).all()

assert (ot >= 0).all()

assert (ot.sum(axis=1) > 0).all()

assert np.isfinite(cf).all()

assert np.isfinite(te.X).all()


# ==================================================
# 3. Numerical validation
# ==================================================

print("\n===== Numerical validation =====")

row_sums = ot.sum(axis=1)

column_sums = ot.sum(axis=0)

total_mass = ot.sum()

print("Total transport mass:", total_mass)

print("Minimum OT weight:", ot.min())

print("Maximum OT weight:", ot.max())

print("Minimum row sum:", row_sums.min())

print("Maximum row sum:", row_sums.max())

print("Finite TE embedding:",
      np.isfinite(te.obsm["X_embedding"]).all())


# Expected row marginal:
# IFNb cells have equal weights.

expected_rows = np.full(
    ot.shape[0],
    1 / ot.shape[0]
)


# Expected column marginal:
# Unstimulated cells are reweighted by cell type.

row_metadata = metadata.loc[row_cells]

column_metadata = metadata.loc[column_cells]

row_type_counts = (
    row_metadata["cell_type0528"].value_counts()
)

column_type_counts = (
    column_metadata["cell_type0528"].value_counts()
)

expected_columns = (
    column_metadata["cell_type0528"]
    .map(row_type_counts)
    .fillna(0)
    .to_numpy(dtype=float)
    /
    column_metadata["cell_type0528"]
    .map(column_type_counts)
    .to_numpy(dtype=float)
)

expected_columns /= expected_columns.sum()

row_marginal_error = np.abs(
    row_sums - expected_rows
).sum()

column_marginal_error = np.abs(
    column_sums - expected_columns
).sum()

print("Row marginal L1 error:",
      row_marginal_error)

print("Column marginal L1 error:",
      column_marginal_error)


# ==================================================
# 4. Normalize OT matrix
# ==================================================

# Each row now represents a probability
# distribution over counterfactual cells.

weights = ot / row_sums[:, None]


# ==================================================
# 5. Treatment prediction
# ==================================================

print("\n===== Treatment information =====")

treatment = (
    metadata["perturbation"] == "IFNb"
).astype(int).to_numpy()

classifier = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=2000,
        random_state=0
    )
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=0
)

pca_auc = cross_val_score(
    classifier,
    pca[:, :20],
    treatment,
    cv=cv,
    scoring="roc_auc"
)

cf_auc = cross_val_score(
    classifier,
    cf,
    treatment,
    cv=cv,
    scoring="roc_auc"
)

print("PCA treatment AUC:",
      pca_auc.mean())

print("Confounder treatment AUC:",
      cf_auc.mean())


# ==================================================
# 6. Cell type preservation
# ==================================================

print("\n===== Cell type preservation =====")

cell_types = metadata[
    "cell_type0528"
].to_numpy()

# Exclude cell types with fewer than five cells
# from five-fold classification.

type_counts = metadata[
    "cell_type0528"
].value_counts()

valid_types = type_counts[
    type_counts >= 5
].index

valid_mask = metadata[
    "cell_type0528"
].isin(valid_types).to_numpy()

pca_type_accuracy = cross_val_score(
    classifier,
    pca[valid_mask, :20],
    cell_types[valid_mask],
    cv=cv,
    scoring="balanced_accuracy"
)

cf_type_accuracy = cross_val_score(
    classifier,
    cf[valid_mask],
    cell_types[valid_mask],
    cv=cv,
    scoring="balanced_accuracy"
)

print("PCA cell type balanced accuracy:",
      pca_type_accuracy.mean())

print("Confounder cell type balanced accuracy:",
      cf_type_accuracy.mean())


# ==================================================
# 7. Cell type matching agreement
# ==================================================

print("\n===== Matching agreement =====")

row_types = row_metadata[
    "cell_type0528"
].to_numpy()

column_types = column_metadata[
    "cell_type0528"
].to_numpy()

same_type = (
    row_types[:, None]
    ==
    column_types[None, :]
)

agreement_per_cell = (
    weights * same_type
).sum(axis=1)

mean_agreement = agreement_per_cell.mean()

print("OT-weighted cell type agreement:",
      mean_agreement)

# Agreement expected from independent matching
# with the same target cell type proportions.

random_agreement = np.sum(
    same_type * expected_columns[None, :],
    axis=1
).mean()

print("Independent matching agreement:",
      random_agreement)


# ==================================================
# 8. Matching uncertainty
# ==================================================

print("\n===== Matching uncertainty =====")

max_weight = weights.max(axis=1)

safe_weights = np.clip(
    weights,
    1e-300,
    None
)

entropy = -np.sum(
    weights * np.log(safe_weights),
    axis=1
)

normalized_entropy = (
    entropy / np.log(weights.shape[1])
)

effective_matches = np.exp(entropy)

print("Mean maximum weight:",
      max_weight.mean())

print("Mean normalized entropy:",
      normalized_entropy.mean())

print("Mean effective matches:",
      effective_matches.mean())


# ==================================================
# 9. Confounder balance
# ==================================================

print("\n===== Confounder balance =====")

cf_dataframe = pd.DataFrame(
    cf,
    index=metadata.index
)

cf_treated = cf_dataframe.loc[
    row_cells
].to_numpy()

cf_control = cf_dataframe.loc[
    column_cells
].to_numpy()

cf_matched_control = weights @ cf_control

treated_mean = cf_treated.mean(axis=0)

control_mean = cf_control.mean(axis=0)

matched_mean = cf_matched_control.mean(axis=0)

pooled_sd = np.sqrt(
    (
        cf_treated.var(axis=0, ddof=1)
        +
        cf_control.var(axis=0, ddof=1)
    ) / 2
)

smd_before = np.abs(
    treated_mean - control_mean
) / np.maximum(pooled_sd, 1e-12)

smd_after = np.abs(
    treated_mean - matched_mean
) / np.maximum(pooled_sd, 1e-12)

print("Mean absolute SMD before OT:",
      smd_before.mean())

print("Mean absolute SMD after OT:",
      smd_after.mean())


# ==================================================
# 10. Treatment effect analysis
# ==================================================

print("\n===== Treatment effect =====")

te_matrix = np.asarray(te.X)

print("Mean treatment effect:",
      te_matrix.mean())

print("Treatment effect SD:",
      te_matrix.std())

gene_effects = pd.DataFrame({
    "gene": te.var_names,
    "mean_effect": te_matrix.mean(axis=0),
    "std_effect": te_matrix.std(axis=0),
    "mean_absolute_effect": np.abs(
        te_matrix
    ).mean(axis=0)
})

gene_effects = gene_effects.sort_values(
    "mean_absolute_effect",
    ascending=False
)

print("\nTop 10 genes by mean absolute effect:")

print(gene_effects.head(10))


# ==================================================
# 11. Save detailed results
# ==================================================

gene_effects.to_csv(
    EVALUATION / "gene_treatment_effects.csv",
    index=False
)

pd.DataFrame({
    "cell_id": row_cells,
    "cell_type": row_types,
    "matching_agreement": agreement_per_cell,
    "maximum_weight": max_weight,
    "normalized_entropy": normalized_entropy,
    "effective_matches": effective_matches
}).to_csv(
    EVALUATION / "cell_matching_metrics.csv",
    index=False
)

pd.DataFrame({
    "component": np.arange(cf.shape[1]) + 1,
    "smd_before": smd_before,
    "smd_after": smd_after
}).to_csv(
    EVALUATION / "confounder_balance.csv",
    index=False
)


# ==================================================
# 12. Save summary metrics
# ==================================================

summary = {
    "model": "CINEMA-OT",

    "total_transport_mass": float(total_mass),

    "row_marginal_l1_error":
        float(row_marginal_error),

    "column_marginal_l1_error":
        float(column_marginal_error),

    "pca_treatment_auc":
        float(pca_auc.mean()),

    "confounder_treatment_auc":
        float(cf_auc.mean()),

    "pca_cell_type_balanced_accuracy":
        float(pca_type_accuracy.mean()),

    "confounder_cell_type_balanced_accuracy":
        float(cf_type_accuracy.mean()),

    "cell_type_agreement":
        float(mean_agreement),

    "independent_matching_agreement":
        float(random_agreement),

    "mean_maximum_weight":
        float(max_weight.mean()),

    "mean_normalized_entropy":
        float(normalized_entropy.mean()),

    "mean_effective_matches":
        float(effective_matches.mean()),

    "mean_smd_before":
        float(smd_before.mean()),

    "mean_smd_after":
        float(smd_after.mean()),

    "treatment_effect_mean":
        float(te_matrix.mean()),

    "treatment_effect_std":
        float(te_matrix.std())
}

with open(
    EVALUATION / "evaluation_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)

print("\nEvaluation completed!")
print("Results saved to:", EVALUATION)