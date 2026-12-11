# LR–LR–XGBoost dropout prediction: IJASEIT revision

Reproducibility materials for **Evaluating an LR–LR–XGBoost Hybrid for Enrollment-Stage Student Dropout Prediction**, by Ang Zhen Loong and Tee Connie.

## Main finding and scope

The matched-threshold historical holdout comparison does not establish that the three-branch hybrid improves on simpler LR or XGBoost baselines. Financial-variable timing is unverified; the financial-exclusion and three-class analyses quantify limitations. This is retrospective research, not a validated student-risk service.

## Files and quick verification

- `Stable_LR_LR_XGBoost_Hybrid_Model_IJASEIT_Revised.ipynb`: executed notebook with saved analysis outputs. Default mode displays the completed run.
- `revision_experiments.py`: implementation used by the notebook.
- `results/run_20261210T144620_345697Z/`: predictions, splits, selections, metrics, uncertainty, diagnostics, feature timing and full estimator settings.
- `verify_results.py`: portable standard-library check of all 72 binary result rows, split consistency, saved configurations, output structure, data hash and repository manifest.
- `MANIFEST_SHA256.json`: hashes of the distributed files, excluding itself.

From the extracted repository folder, run `python verify_results.py`. This check requires only Python's standard library and does not retrain models or change saved results.

## Re-running the experiments

The recorded experiment used Python 3.14.2. Create an isolated environment and install the exact versions from `results/run_20261210T144620_345697Z/requirements-lock.txt`. Then run `python -u revision_experiments.py`. Every run creates a new timestamped results directory. Full retraining is computationally more expensive than verification.

For the notebook, install Jupyter/nbformat separately if needed, select the environment's kernel, open the notebook from this directory, and set `RUN_FULL_EXPERIMENTS = True` to retrain. Otherwise it displays saved results. Set `IJASEIT_PROJECT` to the repository folder if the notebook working directory differs; set `IJASEIT_DATA` only when using another dataset location. That dataset must have the same content hash to reproduce the supplied run.

`IJASEIT_ORIGINAL_NOTEBOOK` is an optional local provenance input. The author's original notebook is not needed for the revised experiments or portable verification. The historical original-notebook SHA256 and completed legacy-comparison records are retained. Author-specific absolute paths were redacted for distribution; no numerical results were changed. The author-local exact-original-code audit helper is not included because it depended on a separate original notebook.

## Data and attribution

The bundled `data.csv` contains the public UCI **Predict Students' Dropout and Academic Success** dataset: 4,424 records, 36 features and a target. Source: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success . Dataset record: https://doi.org/10.5281/zenodo.5777339 . Descriptor: V. Realinho et al., Data 7(11), 146 (2022), doi: 10.3390/data7110146. The dataset is distributed under CC BY 4.0; attribution and that license apply to the data. The authors have not selected a separate license for their research code.

## Protocol and interpretation

The primary binary split is stratified 60/20/20: 2,178 fit, 726 validation and 726 historical holdout records (seed 42). All learned transformations and ADASYN are fitted on the fit subset. Weights and thresholds are selected using validation data; models remain frozen. The historical holdout was already examined in the earlier study and is not a new external validation set.

All baselines use the same 181-threshold grid and shortfall-distance objective. Primary hybrid weights are 0.60/0.20/0.20 with threshold 0.455. The legacy configuration uses 0.40/0.20/0.40, threshold 0.425 and an 80% refit; it is reported separately and is not a matched comparator. The 0.80 operating targets are heuristic, not estimated institutional costs.

Average precision is used for PR-AUC; probabilities are uncalibrated. Bootstrap intervals are conditional on the fitted models. Exact McNemar tests compare classification errors with Holm adjustment across five baselines within each scenario. Repeated nested-validation folds are correlated; their standard deviations do not establish operational stability. No full cross-scenario or cross-metric multiplicity correction is claimed. Permutation importance is predictive, not causal. Financial and annual macroeconomic timestamps remain uncertain.

## AI-assisted preparation

OpenAI Codex assisted with code revision, experiment execution and checking, documentation, manuscript revision and bibliography work. The authors remain responsible for interpreting and reviewing the materials.
