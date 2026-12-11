from pathlib import Path
import nbformat as nbf

root=Path(__file__).resolve().parent
source=(root/'revision_experiments.py').read_text(encoding='utf8').split("if __name__=='__main__':")[0]
completed=sorted((root/'results').glob('*/completed.json'))
latest=completed[-1].parent.name if completed else None
nb=nbf.v4.new_notebook()
nb.metadata={'kernelspec':{'display_name':'Python 3 (ipykernel)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.14.2'}}
cells=[]
def md(s):cells.append(nbf.v4.new_markdown_cell(s))
def code(s):cells.append(nbf.v4.new_code_cell(s))
md('''# IJASEIT revision — LR–LR–XGBoost experiments

This is a separate revision of the original notebook. The original is unchanged.
The results below come from actual executions, not values copied from the manuscript.

## Protocol and interpretation

- **Primary comparison:** stratified 60% training / 20% validation / 20% historical test, seed 42. The same rows and selection rule apply to all binary models and feature scenarios. Fit on training data, select thresholds and blend weights on validation data, then freeze both the fitted models and selection. **No train + validation refit in the primary experiment.** This deliberately differs from the old manuscript and avoids transferring a threshold to newly refitted probabilities.
- Each model selects its own threshold from 0.05 to 0.95 in steps of 0.005. The objective minimizes Euclidean shortfall from Macro F1 = 0.80 and dropout recall = 0.80; tie-breaks favor Macro F1, recall, and proximity to 0.5. The 0.80 target is an analyst-defined research heuristic, not an empirically established institutional cost function. It must be described as such in the paper.
- The dual blend searches nine weights. The three-branch blend searches 36 strictly positive simplex weights, step 0.1. Base learner hyperparameters are fixed and fully logged; no test-driven hyperparameter search is performed.
- **Repeated nested evaluation:** 5 outer folds × 3 repeats on the 80% development data. Inside every outer training fold, a separate stratified 75%/25% fit/selection split selects weights and thresholds. That outer evaluation fold never enters its own fitting or selection. Models are frozen after inner selection. These scores assess the selection procedure at smaller training sample sizes; correlated folds are not treated as 15 independent experiments for significance testing.
- Report default 0.5 and validation-selected operating points; runtime counts branch fitting/prediction work (not all search overhead). RF uses 320 trees; XGBoost uses 320 trees; numerical worker limit = 4.
- **Historical holdout limitation:** the old manuscript already examined this test split. These are controlled revision experiments, **not a newly untouched external validation**. A single run does not erase historical test exposure.
- Financial-feature timing remains uncertain. `original21` is the historical feature set, not a certification of strict S0 availability. `no_financial18` removes Debtor, Tuition fees up to date, Scholarship holder and their dependent information. Two additional scenarios add the three macroeconomic variables. Annual macro values' publication vintages are unverified, so those scenarios are exploratory.
- PR-AUC is operationalized as **average precision**, not trapezoidal PR integration. Dropout is label 0; every binary probability metric explicitly uses `y == 0` and column 0. Brier scores and reliability plots evaluate **uncalibrated** model probabilities; no claim of post-hoc calibration is made.
- Test confidence intervals use 2,000 paired, class-stratified bootstrap resamples. Difference intervals are nominal 95% intervals. Exact McNemar tests concern paired classification errors, not F1 or AUC; Holm adjustment covers five baseline comparisons **within each scenario**. Neither test nor interval accounts for model-training uncertainty or all cross-scenario multiplicity.
- Group results are exploratory, include denominators and Wilson intervals, and mark small denominators. They do not establish causal fairness or deployment readiness.
- Auxiliary three-class prediction evaluates Dropout / Enrolled / Graduate with its own stratified split and validation-selected blend weights. It does not resolve the eventual outcomes of the Enrolled group or provide prospective validation.

### Evidence and remaining author work

Dataset: [UCI record](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), [descriptor, Table 1 and Appendix A](https://doi.org/10.3390/data7110146).
The descriptor separates background, socioeconomic, macroeconomic and enrollment data but does not supply per-record timestamps for the disputed financial fields. `feature_timing_audit.csv` explicitly records uncertainty for all 21 original variables and the three macro variables; it does not invent timestamps.
[Scikit-learn threshold guidance](https://scikit-learn.org/stable/modules/classification_threshold.html) explains separating fitting and threshold selection data.

The paper still needs editorial revisions, Mendeley/IEEE references, confirmed Scopus coverage, corrected formulas and cross-references, and a real public/archive code link. This local notebook has not been uploaded to a public repository.
''')
md('''## How to use

Use the Python/package versions in the results' `requirements-lock.txt`. Place `data.csv` next to this notebook or set `IJASEIT_DATA` to an explicit path. Run from this project directory, or set `IJASEIT_PROJECT` to it. No recursive file search or dependency installation is performed silently.

`RUN_FULL_EXPERIMENTS=False` displays the completed, supplied run. Change it to `True` to rerun all experiments; each run creates a new directory. A full run includes repeated nested CV, 2,000 bootstraps per feature scenario, sampler comparisons, three-class analysis and legacy reproduction. It can take several minutes or longer.
''')
code("from pathlib import Path\nimport os, json\nPROJECT = Path(os.environ.get('IJASEIT_PROJECT', Path.cwd())).resolve()\nDATA_PATH = Path(os.environ.get('IJASEIT_DATA', PROJECT / 'data.csv')).resolve()\nRUN_FULL_EXPERIMENTS = False\nSAVED_RUN = "+repr(latest)+"\nprint('Project:', PROJECT)\nprint('Dataset:', DATA_PATH)")
md('## Experiment implementation\nAll model definitions and analysis functions are embedded below; no import from the original notebook is required.')
# Split at complete top-level definitions to keep readable notebook sections.
markers=['def fit_bank','def bootstrap_and_tests','def sensitivity_scenario','def feature_audit']
parts=[];remaining=source
for marker in markers:
 before,after=remaining.split(marker,1);parts.append(before);remaining=marker+after
parts.append(remaining)
for part in parts:code(part)
md('## Execute or load the recorded run')
code('''if RUN_FULL_EXPERIMENTS:
    RESULT = run_all(DATA_PATH, PROJECT / 'results')
else:
    if SAVED_RUN is None:
        raise RuntimeError('No completed run is bundled. Set RUN_FULL_EXPERIMENTS=True.')
    RESULT = PROJECT / 'results' / SAVED_RUN
    assert (RESULT / 'completed.json').is_file(), 'Selected run is incomplete.'
    saved_protocol = json.loads((RESULT / 'protocol_before_run.json').read_text(encoding='utf8'))
    assert sha(DATA_PATH) == saved_protocol['data_sha256'], 'Dataset differs from recorded run.'
print('Results:', RESULT)
display(pd.read_csv(RESULT / 'all_binary_results.csv').query("mode == 'validation_tuned'")[['scenario','model','threshold','macro_f1','dropout_recall','roc_auc','pr_auc_ap','brier','fit_seconds']].round(4))''')
md('## Fair default-versus-tuned comparison and nested-CV stability')
code('''for scenario in SCENARIOS:
    print(scenario)
    table = pd.read_csv(RESULT / scenario / 'test_metrics.csv')
    display(table[table.model.isin(['LR','LR_balanced','RF','XGBoost','Dual_tuned','Hybrid_tuned'])][['model','mode','threshold','macro_f1','dropout_recall','fpr','fit_seconds','branches']].round(4))
    display(pd.read_csv(RESULT / scenario / 'nested_cv_summary.csv', header=[0,1], index_col=0).round(4))''')
md('## Statistical uncertainty and paired comparisons\nPositive differences favor the hybrid for F1/recall/AUC/AP; negative Brier differences favor the hybrid. An interval including zero does not establish superiority.')
code('''for scenario in SCENARIOS:
    print(scenario)
    display(pd.read_csv(RESULT / scenario / 'paired_tests.csv').round(5))
    display(pd.read_csv(RESULT / scenario / 'holdout_bootstrap_ci.csv').round(4))''')
md('## Financial-feature timing and macroeconomic sensitivity')
code('''display(pd.read_csv(RESULT / 'feature_timing_audit.csv'))
table = pd.read_csv(RESULT / 'all_binary_results.csv')
display(table.query("mode == 'validation_tuned' and model in ['LR_balanced','RF','XGBoost','Hybrid_tuned']")[['scenario','model','macro_f1','dropout_recall','fpr','roc_auc','brier']].round(4))''')
md('## Group outcomes and probability reliability\nThe sensitive-group columns remain available for auditing even when excluded from the prediction feature set. Their values are never reintroduced into the no-financial model.')
code('''from IPython.display import display, Image
for scenario in ['original21','no_financial18']:
    print(scenario)
    display(pd.read_csv(RESULT / scenario / 'group_metrics.csv').query("model == 'Hybrid_tuned'").round(4))
    display(Image(filename=str(RESULT / scenario / 'calibration.png')))
    display(Image(filename=str(RESULT / scenario / 'test_threshold_tradeoff_descriptive.png')))
    print('Test threshold curves are descriptive only; no selection used these curves.')''')
md('## Sampler comparison and three-class auxiliary task\nThe sampler experiment uses the same training/validation/test rows, with validation-selected blend weights and threshold for each sampler. ADASYN and SMOTEENN operate after one-hot encoding and can create fractional indicator values; this limitation is not removed by the pipeline.')
code("display(pd.read_csv(RESULT / 'sampler_ablation' / 'sampler_comparison.csv').round(4))\ndisplay(pd.read_csv(RESULT / 'multiclass' / 'multiclass_metrics.csv').round(4))")
md('## Descriptive raw-feature permutation importance\nThe frozen selected hybrid is reconstructed and checked against saved probabilities before this diagnostic. Permuting raw columns also recomputes dependent engineered features. These heldout importance scores are descriptive, not causal and not used for feature selection. Correlated features and unrealistic permuted combinations limit interpretation. This replaces incomparable mixtures of LR coefficient magnitudes and XGBoost impurity scores.')
code("for scenario in ['original21','no_financial18']:\n    print(scenario)\n    display(pd.read_csv(RESULT / scenario / 'permutation_importance.csv').round(4))\n    display(Image(filename=str(RESULT / scenario / 'permutation_importance.png')))")
md('## Old fixed configuration reproduction\nSeparate secondary experiment: fit 80% development data with the historical fixed weights 0.40/0.20/0.40 and threshold 0.425. This preserves the original XGBoost `n_jobs=-1`; main fair comparisons consistently use 4 workers. Worker count changed histogram-fit predictions in diagnostic checks. The supplied legacy reproduction was additionally verified against the original notebook definition cells. This is not a selected competitor in the primary frozen-60% analysis.')
code("display(pd.read_csv(RESULT / 'legacy_reproduction' / 'legacy_fixed_config_metrics.csv').round(6))\nprint(json.loads((RESULT / 'completed.json').read_text()))")
md('''## Revision checklist

- Use the actual observed results, even if a simpler model wins; do not retain a claim of hybrid superiority without evidence.
- Replace old result tables consistently: the main frozen-fit protocol differs from the old 80%-refit protocol.
- Report confusion counts from `test_metrics.csv` (`tp_dropout`, `fn_dropout`, `fp_dropout`, `tn_dropout`) and class sample counts.
- Use nested-CV variability to describe stability, not as a guarantee of superiority.
- Document the lack of financial timestamps; remove or qualify “strict enrollment-stage” claims as needed.
- State the selection heuristic and its unvalidated utility target. New institutional costs or targets require a new development-stage study, not optimization against these test outputs.
- Do not label average precision as trapezoidal PR-AUC, or model probability assessment as post-hoc calibration.
- Cite the dataset and publish an approved code release before claiming public code availability.
- LightGBM/CatBoost are optional reviewer suggestions and are not implemented here. Balanced LR provides a simple class-weighted baseline, not a custom institution-specific cost model.
''')
nb.cells=cells
nbf.validate(nb)
nbf.write(nb,root/'Stable_LR_LR_XGBoost_Hybrid_Model_IJASEIT_Revised.ipynb')
print('Notebook created; saved run:',latest)
