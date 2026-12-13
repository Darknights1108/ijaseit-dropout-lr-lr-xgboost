"""Build and execute the extended notebook in a clean kernel from the archived core notebook."""
import nbformat as nb,os,re
from nbclient import NotebookClient
from pathlib import Path
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parent
book=nb.read(root/'Stable_LR_LR_XGBoost_Hybrid_Model_IJASEIT_Revised.ipynb',as_version=4)
book.cells=book.cells[:25]
def md(s):book.cells.append(nb.v4.new_markdown_cell(s))
def code(s):book.cells.append(nb.v4.new_code_cell(s))
book.cells[0].source=book.cells[0].source.split('The paper still needs')[0].replace('IJASEIT revision —','IJASEIT extended revision —').replace('Evidence and remaining author work','Data sources').replace('every binary probability metric','each original binary probability metric').replace('five baseline comparisons','five original baseline comparisons')
book.cells[1].source="""## Reproduction
Extract the complete archive before opening this notebook. Use the environment in the core requirements lock and run from the extracted directory. By default the notebook loads the completed core study and extension, verifies the new saved scores and displays the results. The last sections cover the 12 added comparisons.

Set RUN_FULL_EXPERIMENTS to True for a fresh fit of both studies, or set only RUN_EXTENSION to True to retrain the added comparisons and their matched controls. Reruns write to new folders. The archived code, original splits and data must remain in the project folder. The extension checks that the original nine models reproduce the historical control scores."""
book.cells[2].source="""from pathlib import Path
import os,sys,json
PROJECT=Path(os.environ.get('IJASEIT_PROJECT',Path.cwd())).resolve()
sys.path.insert(0,str(PROJECT))
DATA_PATH=PROJECT/'data.csv'
RUN_FULL_EXPERIMENTS=False
RUN_EXTENSION=RUN_FULL_EXPERIMENTS
SAVED_RUN='run_20261210T144620_345697Z'"""
book.cells[10].source=book.cells[10].source.replace("print('Results:', RESULT)","print('Core run', RESULT.name)")
md("""## Additional matched comparisons
The study adds an unrestricted balanced decision tree, a balanced RBF SVM with five-fold sigmoid calibration, hard voting by RF and XGBoost, equal and optimized soft voting, RF–XGBoost stacking, a raw LR–XGBoost blend and H1–H5. In each fit subset the stack learns from five-fold out-of-fold dropout scores. The meta-learner is an unweighted logistic regression. No selection or evaluation record enters that fit. Hard votes use a cutoff of 0.5 per classifier. The two-vote share gives only three scores, so the 181 cutoffs offer just two rules for disagreements.

H1 uses frequency LR and frequency XGBoost with ADASYN. Its LR share is selected from 0.35, 0.45 and 0.55. H2 and H5 combine basic LR and frequency XGBoost with LR shares 0.50 and 0.30. H3 and H4 use the original three branches in that order (basic LR, frequency LR, frequency XGBoost) at 0.30/0.20/0.50 and 0.40/0.20/0.40. Every threshold is selected anew. The main three-branch model still searches the original 36 positive triples. The extension retains the selection objective and disjoint holdout. Its findings are exploratory.""")
code("""import extended_experiments as extension
from verify_extension import verify
from inspect import getsource
print(getsource(extension.new_models),getsource(extension.stack_fit),getsource(extension.predict),getsource(extension.select))
for k,(names,weights) in extension.FAMILIES.items():
    print(k,names,len(weights),'weight settings')""")
code("""if RUN_EXTENSION:
    EXT=PROJECT/'reruns'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    extension.run(EXT, workers=1)
else:
    EXT=PROJECT/'results'/'extension_20261213'
print(verify(EXT))
def selected(s):
    return pd.read_csv(EXT/s/'test.csv').query("mode=='selected'").set_index('model')
order=['LR','LR_balanced','RF','XGBoost','LR_basic','LR_freq_ADASYN','XGB_freq_ADASYN',*extension.EXTRA,'Dual_tuned','Hybrid_tuned']
for scenario in SCENARIOS:
    print(scenario)
    display(selected(scenario).loc[order,['threshold','weights','accuracy','macro_f1','dropout_recall','dropout_f1','fpr','tp_dropout','fp_dropout','roc_auc','pr_auc_ap','brier']].round(4))""")
md("""## Repeated validation and paired comparisons
The 15 outer evaluations overlap across repeats. Standard deviations describe split variation. Within each feature set the exploratory family includes 12 exact McNemar tests with Holm correction. The estimates below use the main hybrid minus each added comparator. The paired Macro F1 intervals are unadjusted and conditional on the fitted models.""")
code("""for scenario in SCENARIOS:
    print(scenario)
    cv=pd.read_csv(EXT/scenario/'folds.csv')
    display(cv.groupby('model')[['macro_f1','dropout_recall','roc_auc','pr_auc_ap','brier']].agg(['mean','std']).loc[order].round(4))
    display(pd.read_csv(EXT/scenario/'paired.csv').round(5))""")
md("""## Referrals and interpretation
For the primary 21 fields, the raw LR–XGBoost blend has the largest observed holdout Macro F1. The order differs in repeated validation. The hard vote trades lower recall for fewer false positives. Stacking detects more dropouts than the main hybrid but flags more graduates. The historical test set has already been examined. These comparisons cannot validate a new deployment policy.""")
code("""p=pd.read_csv(EXT/'original21'/'fold_00'/'evaluation.csv')
z=selected('original21')
for n in ['LR','XGBoost','Hard','Stack','RawBlend','Hybrid_tuned']:
    detected=p[n]>=z.loc[n,'threshold']
    print(n,'identified',sum(detected & (p.y==0)),'false positives',sum(detected & (p.y==1)),'total alerts',sum(detected))
print('Records in each class by paired LR and hybrid decisions')
display(pd.crosstab(p.y,[p.LR>=z.loc['LR','threshold'],p.Hybrid_tuned>=z.loc['Hybrid_tuned','threshold']]))""")
for c in book.cells:
 if c.cell_type=='code':
  c.outputs=[];c.execution_count=None
  c.metadata.pop('execution',None)
with TemporaryDirectory() as tmp:
 for env in ['JUPYTER_RUNTIME_DIR','IPYTHONDIR','MPLCONFIGDIR']:os.environ[env]=tmp
 NotebookClient(book,timeout=3600,kernel_name='python3',resources={'metadata':{'path':str(root)}}).execute()
for c in book.cells:
 if c.cell_type=='code':
  assert c.execution_count and not any(o.output_type=='error' for o in c.outputs)
  c.metadata.pop('execution',None)
nb.validate(book)
nb.write(book,root/'IJASEIT_Extended.ipynb')
print('Notebook executed',len(book.cells),'cells')

