# Representation Learning for Single-Cell Causal Inference

**Author:** Dongdong Chen  
**Project:** PhD Interview Task — Single-Cell Perturbation Responses

## Research question

What makes a learned representation suitable for causal inference? Specifically, how does the choice of cellular representation affect optimal transport (OT) matching and the estimation of single-cell perturbation effects?

Single-cell RNA sequencing is destructive, so the same cell cannot be measured under both control and treatment conditions. CINEMA-OT addresses this problem by matching cells in an inferred confounder space. However, an embedding may distort distances between cells, affecting counterfactual matching and treatment-effect estimation.

## Methods

| Model | Approach | Motivation |
|---|---|---|
| 1 | CINEMA-OT (ICA + OT) | Establish a reference using the original method, which separates putative confounding and treatment-associated components. |
| 2 | Autoencoder + OT | Investigate whether nonlinear representation learning provides a useful alternative to ICA, and how it affects the geometry used for matching. |
| 3 | Causal representation learning + OT | Explore a representation that is more explicitly aligned with causal matching, rather than relying on reconstruction alone. |

The evaluation framework considers confounder balance, counterfactual accuracy, individual treatment effects (ITE), response heterogeneity and robustness. Counterfactual accuracy can be evaluated directly only where ground truth is available, such as in simulated data.

## Repository structure

```text
.
├── Model_1_CINEMA_OT/               # Original method and baseline analysis
├── Model_2_Autoencoder_OT/          # Nonlinear representation and OT matching
├── Model_3_Causal_Representation/   # Causal representation and OT experiments
├── requirements.txt                 # Python 3.11 environment (Models 2–3)
├── requirements-cinema-ot.txt        # Python 3.9 environment (Model 1)
└── README.md
```

## Data

The starting dataset is the single-cell perturbation dataset associated with the CINEMA-OT study (`Integrated_.h5ad`; 103,518 cells and 773 features). Download the data from [Dryad](https://doi.org/10.5061/dryad.4xgxd25g1) and set the input path in the relevant scripts or notebooks. Simulated data are used to investigate causal estimation under controlled conditions where ground truth is available.

## Environment and usage

The models use separate Python environments to avoid dependency conflicts. From the repository root:

```bash
# Model 1: CINEMA-OT
conda create -n cinema_ot python=3.9 -y
conda activate cinema_ot
python -m pip install -r requirements-cinema-ot.txt

# Models 2 and 3: representation learning
conda create -n causal_repr python=3.11 -y
conda activate causal_repr
python -m pip install -r requirements.txt
```

Run the scripts or notebooks in the corresponding model directory, using the appropriate environment and local data paths. The dependency files describe the intended environments; installation and execution on a clean machine have not been independently verified.

## Scope and limitations

This is an exploratory methodological study, not a fully validated causal inference framework. Reconstruction quality, treatment-group balance and matching quality do not independently establish causal validity. Unobserved confounding and the absence of true single-cell counterfactuals in experimental data remain important limitations. The accompanying report discusses the preliminary findings and their interpretation.

## References and acknowledgements

- Dong et al. (2023). *Causal identification of single-cell experimental perturbation effects with CINEMA-OT*. Nature Methods. [Paper](https://doi.org/10.1038/s41592-023-02040-5)
- Original CINEMA-OT implementation: [vandijklab/CINEMA-OT](https://github.com/vandijklab/CINEMA-OT).
- Original study data: [Dryad dataset](https://doi.org/10.5061/dryad.4xgxd25g1).

The CINEMA-OT baseline builds on the original authors' implementation. The representation-learning experiments explore alternative approaches within the OT matching framework.
