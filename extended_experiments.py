"""Additional matched binary comparisons for the IJASEIT revision."""
from pathlib import Path
from datetime import datetime, timezone
import json, time, sys, os
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from scipy.stats import binomtest
import revision_experiments as core

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'results/run_20261210T144620_345697Z'
SEED = core.SEED
W = core.DUAL_WEIGHTS
V1 = [(a, 1-a) for a in (.35, .45, .55)]
B, F, X = 'LR_basic','LR_freq_ADASYN','XGB_freq_ADASYN'
FAMILIES = {
    'Soft': (['RF','XGBoost'], [(.5,.5)]),
    'Weighted': (['RF','XGBoost'], W),
    'RawBlend': (['LR','XGBoost'], W),
    'H1': ([F,X],V1),
    'H2': ([B,X],[(.5,.5)]),
    'H3': ([B,F,X],[(.3,.2,.5)]),
    'H4': ([B,F,X],[(.4,.2,.4)]),
    'H5': ([B,X],[(.3,.7)]),
    'Dual_tuned': ([B,X], W),
    'Hybrid_tuned': ([B,F,X],core.TRI_WEIGHTS)}
EXTRA = ['DT','SVM','Hard','Soft','Weighted','Stack','RawBlend','H1','H2','H3','H4','H5']
def new_models(features):
    bank=core.builders(features)
    bank['DT']=core.pipeline(features)
    bank['DT'].set_params(model=DecisionTreeClassifier(class_weight='balanced', random_state=SEED))
    svm=core.pipeline(features)
    svm.set_params(model=SVC(kernel='rbf',C=1.,gamma='scale',class_weight='balanced',random_state=SEED))
    bank['SVM']=CalibratedClassifierCV(svm,method='sigmoid',cv=folds(),ensemble=False,n_jobs=1)
    return bank

def folds():
    return StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)

def stack_fit(features,x,y):
    oof=np.full((len(y),2),np.nan)
    for fit,out in folds().split(x,y):
        assert not np.intersect1d(fit,out).size
        base=core.builders(features)
        for j,key in enumerate(['RF','XGBoost']):
            model=base[key].fit(x.iloc[fit],y[fit])
            oof[out,j]=model.predict_proba(x.iloc[out])[:,0]
    assert np.isfinite(oof).all()
    return LogisticRegression(C=1,max_iter=5000,random_state=SEED).fit(oof,y),oof

def predict(models,meta,x):
    bank={k:v.predict_proba(x) for k,v in models.items()}
    p=np.column_stack([bank[k][:,0] for k in ['RF','XGBoost']])
    vote=(p>=.5).mean(axis=1)
    bank['Hard']=np.column_stack([vote,1-vote])
    bank['Stack']=meta.predict_proba(p)
    return bank

def select(y,bank):
    configs={k:dict(core.choose(y,v[:,0]),components=[k],weights=[1.]) for k,v in bank.items()}
    grid={}
    for name,(cols,weights) in FAMILIES.items():
        configs[name],grid[name]=core.tune_family(y,bank,cols,weights)
    return configs,grid

def evaluate(x,y,features,fit,val,test,out,fold):
    path=out/f'fold_{fold:02d}'
    path.mkdir()
    assert len(set(np.concatenate((fit,val,test))))==len(x)
    models=new_models(features)
    for model in models.values():
        model.fit(x.iloc[fit],y[fit])
        assert list(model.classes_)==[0,1]
    meta,oof=stack_fit(features,x.iloc[fit],y[fit])
    v=predict(models,meta,x.iloc[val])
    configs,grid=select(y[val],v)
    core.dump(path/'locked.json',dict(configs=configs,search=grid,stack_coef=meta.coef_.tolist(),
              stack_intercept=meta.intercept_.tolist(),fit_ids=x.index[fit].tolist(),val_ids=x.index[val].tolist()))
    if not fold:
        core.dump(path/'parameters.json',{n:m.get_params(deep=True) for n,m in models.items()})
        pd.DataFrame(dict(row_id=x.index[fit],y=y[fit],RF=oof[:,0],XGBoost=oof[:,1])).to_csv(path/'stack_oof.csv',index=False)
    def frame(bank,idx):
        data={'row_id':x.index[idx],'y':y[idx]}
        for k,c in configs.items():
            data[k]=core.fuse(bank,c)[:,0].astype(float)
        return pd.DataFrame(data)
    frame(v,val).to_csv(path/'validation.csv',index=False)
    predictions=frame(predict(models,meta,x.iloc[test]),test)
    predictions.to_csv(path/'evaluation.csv',index=False)
    rows=[]
    for n,c in configs.items():
        for t,mode in [(c['threshold'],'selected')]+([] if fold else [(.5,'default')]):
            rows.append(dict(fold=fold,model=n,mode=mode,threshold=t,weights=str(c['weights']),
                        **core.metrics(y[test],predictions[n].values,t)))
    return rows,configs,predictions

def paired(configs,preds,out):
    y=preds.y.values
    rng=np.random.default_rng(SEED)
    ii=[np.flatnonzero(y==v) for v in [0,1]]
    ix=np.array([np.concatenate([rng.choice(a,len(a),replace=True) for a in ii]) for _ in range(2000)])
    def score(name):
        a=preds[name].values>=configs[name]['threshold']
        tp=((y==0)&a)[ix].sum(1)
        fp=((y==1)&a)[ix].sum(1)
        fn=len(ii[0])-tp
        tn=len(ii[1])-fp
        return (a==(y==0)),tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)
    ac,af=score('Hybrid_tuned')
    comparisons=[]
    for n in EXTRA:
        bc,bf=score(n)
        wins=int((ac&~bc).sum()); losses=int((bc&~ac).sum())
        lo,hi=np.quantile(af-bf,[.025,.975])
        comparisons.append(dict(model=n,wins=wins,losses=losses,lower=lo,upper=hi,
                    p=binomtest(wins,wins+losses,p=.5).pvalue if wins+losses else 1.))
    tab=pd.DataFrame(comparisons).sort_values('p')
    tab['holm_p']=(tab.p*np.arange(len(tab),0,-1)).cummax().clip(upper=1)
    tab.sort_index().to_csv(out/'paired.csv',index=False)

def scenario(args):
    name,root=args
    out=root/name
    out.mkdir()
    features=core.SCENARIOS[name]
    df=pd.read_csv(ROOT/'data.csv',sep=';')
    df.columns=df.columns.str.strip()
    assert df.shape==(4424,37) and not df.isna().any().any()
    df=df[df.Target!='Enrolled']
    y=(df.Target=='Graduate').to_numpy(dtype=int)
    x=df[features]
    dev,te=core.train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=SEED)
    tr,va=core.train_test_split(dev,test_size=.25,stratify=y[dev],random_state=SEED)
    part=pd.read_csv(BASE/'binary_split_indices.csv')
    for label,idx in [('train',tr),('validation',va),('test',te)]:
        assert set(x.index[idx])==set(part[part.split==label].row_id)
    with threadpool_limits(limits=4):
        rows,c,preds=evaluate(x,y,features,tr,va,te,out,0)
        pd.DataFrame(rows).to_csv(out/'test.csv',index=False)
        paired(c,preds,out)
        ref=pd.read_csv(BASE/name/'test_predictions.csv')
        assert np.array_equal(ref.row_id,preds.row_id)
        for n in core.MAIN_MODELS:
            assert np.allclose(preds[n],ref[n+'_prob_dropout'],atol=1e-7,rtol=0),n
        print(name,'matched holdout, original probabilities replicated',flush=True)
        idx=np.concatenate([tr,va])
        rows=[]
        cv=core.RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=SEED)
        for fold,(d,e) in enumerate(cv.split(x.iloc[idx],y[idx]),1):
            a,b=core.train_test_split(d,test_size=.25,stratify=y[idx][d],random_state=SEED+fold)
            r,_,_=evaluate(x.iloc[idx],y[idx],features,a,b,e,out,fold)
            rows.extend(r)
            pd.DataFrame(rows).to_csv(out/'folds.csv',index=False)
            print(name,fold,'/ 15',flush=True)
        stats=pd.DataFrame(rows).groupby('model')[['macro_f1','dropout_recall','roc_auc','pr_auc_ap','brier']].agg(['mean','std'])
        stats.to_csv(out/'summary.csv')

def run(dest,workers=1):
    from concurrent.futures import ProcessPoolExecutor
    dest=Path(dest).resolve()
    dest.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((BASE/'protocol_before_run.json').read_text())
    assert core.sha(ROOT/'data.csv')==protocol['data_sha256']
    core.dump(dest/'design.json',dict(started=datetime.now(timezone.utc).isoformat(),scenarios=core.SCENARIOS,
        families=FAMILIES,extensions=EXTRA,seed=SEED,thresholds=core.THRESHOLDS.tolist(),
        score='Dropout (class 0); two hard votes cast at >=0.5, share >= threshold. Default ties flag Dropout.',
        stacking='5-fold stratified shuffled RF/XGB dropout OOF probabilities -> unweighted logistic regression',
        calibration='5-fold OOF sigmoid SVC; ensemble=False',cv='5 x 3 with inner 75/25, same development order as core',
        inference='Exploratory: 12 new comparisons per scenario, exact McNemar with Holm; nominal paired MF1 intervals',
        dataset=protocol['data_sha256'],versions={n:core.importlib.metadata.version(n) for n in protocol['versions']}))
    args=[(s,dest) for s in core.SCENARIOS]
    if workers==1:
        for a in args: scenario(a)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:list(pool.map(scenario,args))
    core.dump(dest/'completed.json',dict(finished=datetime.now(timezone.utc).isoformat(),complete=True))

if __name__=='__main__':
    run(sys.argv[1] if len(sys.argv)>1 else ROOT/'reruns'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f'),int(sys.argv[2]) if len(sys.argv)>2 else 1)

