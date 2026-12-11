"""IJASEIT revision experiments. See notebook for protocol and limitations."""
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, time, hashlib, platform, warnings, importlib.metadata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, average_precision_score,
                             brier_score_loss, confusion_matrix, classification_report)
from sklearn.calibration import calibration_curve
from scipy.stats import binomtest
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import ADASYN, RandomOverSampler
from imblearn.combine import SMOTEENN
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits

SEED = 42
FOLDS, REPEATS = 5, 3
BOOTSTRAPS = 2000
TREES = 320
N_JOBS = 4
THRESHOLDS = np.round(np.arange(.05, .951, .005), 3)
ORIGINAL_SOURCE = Path(os.environ.get('IJASEIT_ORIGINAL_NOTEBOOK', 'optional_original_notebook.ipynb'))
S0 = ['Marital status','Application mode','Application order','Course','Daytime/evening attendance',
      'Previous qualification','Previous qualification (grade)','Nacionality',"Mother's qualification",
      "Father's qualification","Mother's occupation","Father's occupation",'Admission grade','Displaced',
      'Educational special needs','Debtor','Tuition fees up to date','Gender','Scholarship holder',
      'Age at enrollment','International']
FINANCIAL = ['Debtor','Tuition fees up to date','Scholarship holder']
MACRO = ['Unemployment rate','Inflation rate','GDP']
FREQ = ['Course','Application mode','Previous qualification','Nacionality',"Mother's qualification",
        "Father's qualification","Mother's occupation","Father's occupation"]
NUMERIC = ['Previous qualification (grade)','Admission grade','Age at enrollment','grade_gap',*MACRO]
SCENARIOS = {'original21':S0, 'no_financial18':[c for c in S0 if c not in FINANCIAL],
             'with_macro24':S0+MACRO, 'no_financial_with_macro21':[c for c in S0 if c not in FINANCIAL]+MACRO}
DUAL_WEIGHTS = [(v/10, 1-v/10) for v in range(1,10)]
TRI_WEIGHTS = [(a/10,b/10,(10-a-b)/10) for a in range(1,9) for b in range(1,10-a)]
MAIN_MODELS = ['LR','LR_balanced','RF','XGBoost','LR_basic','LR_freq_ADASYN','XGB_freq_ADASYN',
               'Dual_tuned','Hybrid_tuned']

def dump(path, data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class FeatureEngineer(TransformerMixin, BaseEstimator):
    def __init__(self, features, variant='raw'):
        self.features=features; self.variant=variant
    def fit(self,X,y=None):
        self.maps_={c:X[c].astype(str).value_counts(normalize=True).to_dict() for c in FREQ if c in self.features} if self.variant=='freq' else {}
        self.feature_names_in_=np.array(self.features,dtype=object)
        return self
    def transform(self,X):
        out=X.loc[:,self.features].copy()
        if self.variant=='basic':
            out['grade_gap']=out['Admission grade']-out['Previous qualification (grade)']
            out['age_bin']=pd.cut(out['Age at enrollment'],[-np.inf,20,24,29,39,np.inf],labels=['<=20','21-24','25-29','30-39','40+']).astype(str)
            if all(c in self.features for c in FINANCIAL[:2]):
                debtor=out['Debtor'].astype(int);unpaid=out['Tuition fees up to date'].astype(int)==0
                out['financial_risk']=np.select([(debtor==1)&unpaid,(debtor==1)&~unpaid,(debtor==0)&unpaid],['debtor_unpaid','debtor_paid','nodebt_unpaid'],default='nodebt_paid')
            support=[c for c in ['Scholarship holder','Displaced','Educational special needs'] if c in self.features]
            out['support_signal']=('scholarship_'+out['Scholarship holder'].astype(str)+'_' if 'Scholarship holder' in self.features else '')+'displaced_'+out['Displaced'].astype(str)+'_special_'+out['Educational special needs'].astype(str)
        for c,mapping in self.maps_.items():out[c+' frequency']=out[c].astype(str).map(mapping).fillna(0.).astype(float)
        assert not any(c.startswith('Curricular units') for c in out)
        return out
    def get_feature_names_out(self,input_features=None):
        names=list(self.features)
        if self.variant=='basic':names+=['grade_gap','age_bin']+(['financial_risk'] if all(c in self.features for c in FINANCIAL[:2]) else [])+['support_signal']
        return np.array(names+[c+' frequency' for c in self.maps_],dtype=object)

def numerical_columns(X): return [c for c in X if c in NUMERIC or c.endswith(' frequency')]
def categorical_columns(X): return [c for c in X if c not in numerical_columns(X)]

def pipeline(features, variant='raw', kind='lr', sampler='none', balanced=True, conservative=True, multiclass=False):
    pre=ColumnTransformer([('num',StandardScaler(),numerical_columns),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categorical_columns)])
    if kind=='lr':est=LogisticRegression(C=1.,class_weight='balanced' if balanced else None,max_iter=5000,random_state=SEED)
    elif kind=='rf':est=RandomForestClassifier(n_estimators=TREES,class_weight='balanced',random_state=SEED,n_jobs=N_JOBS)
    else:
        est=XGBClassifier(n_estimators=TREES,learning_rate=.035 if conservative else .05,max_depth=2 if conservative else 3,
                          min_child_weight=3 if conservative else 1,subsample=.9,colsample_bytree=.85,reg_alpha=.1,
                          reg_lambda=5. if conservative else 2.,objective='multi:softprob' if multiclass else 'binary:logistic',
                          eval_metric='mlogloss' if multiclass else 'logloss',tree_method='hist',random_state=SEED,n_jobs=N_JOBS)
    steps=[('feature_engineering',FeatureEngineer(features,variant)),('preprocess',pre)]
    if sampler!='none':steps.append(('sampler',{'adasyn':ADASYN,'ros':RandomOverSampler,'smoteenn':SMOTEENN}[sampler](random_state=SEED)))
    return Pipeline(steps+[('model',est)])

def builders(features,multiclass=False):
    return {'LR':pipeline(features,balanced=False), 'LR_balanced':pipeline(features),
            'RF':pipeline(features,kind='rf'), 'XGBoost':pipeline(features,kind='xgb',conservative=False,multiclass=multiclass),
            'LR_basic':pipeline(features,'basic'), 'LR_freq_ADASYN':pipeline(features,'freq',sampler='adasyn'),
            'XGB_freq_ADASYN':pipeline(features,'freq','xgb','adasyn',multiclass=multiclass)}

def fit_bank(features,X,y,queries,multiclass=False):
    models=builders(features,multiclass); predictions={k:{} for k in queries}; costs={}
    for name,model in models.items():
        start=time.perf_counter()
        with threadpool_limits(limits=N_JOBS):model.fit(X,y)
        costs[name]=time.perf_counter()-start
        for label,query in queries.items():predictions[label][name]=model.predict_proba(query)
    return models,predictions,costs

def score_grid(y,p,thresholds=THRESHOLDS):
    positive=(np.asarray(y)==0)[:,None]; pred=np.asarray(p)[:,None]>=np.asarray(thresholds)[None,:]
    tp=(pred&positive).sum(0);fp=(pred&~positive).sum(0);fn=(~pred&positive).sum(0);tn=(~pred&~positive).sum(0)
    f1=.5*(2*tp/np.maximum(2*tp+fp+fn,1)+2*tn/np.maximum(2*tn+fp+fn,1));rec=tp/np.maximum(tp+fn,1)
    dist=np.sqrt(np.maximum(0,.8-f1)**2+np.maximum(0,.8-rec)**2)
    return f1,rec,dist

def choose(y,p):
    f,r,d=score_grid(y,p)
    i=min(range(len(THRESHOLDS)),key=lambda j:(d[j],-f[j],-r[j],abs(THRESHOLDS[j]-.5),THRESHOLDS[j]))
    return {'threshold':float(THRESHOLDS[i]),'selection_distance':float(d[i]),'val_macro_f1':float(f[i]),'val_recall':float(r[i])}

def tune_family(y,bank,names,weights):
    rows=[]
    for w in weights:
        p=sum(v*bank[n][:,0] for n,v in zip(names,w));choice=choose(y,p)
        rows.append({**choice,'components':names,'weights':list(w)})
    rows.sort(key=lambda r:(r['selection_distance'],-r['val_macro_f1'],-r['val_recall'],abs(r['threshold']-.5),r['weights']))
    return rows[0],rows

def select_configs(y,bank):
    selected={n:{**choose(y,p[:,0]),'components':[n],'weights':[1.]} for n,p in bank.items()}; searches={}
    for name,components,weights in [('Dual_tuned',['LR_basic','XGB_freq_ADASYN'],DUAL_WEIGHTS),
                                    ('Hybrid_tuned',['LR_basic','LR_freq_ADASYN','XGB_freq_ADASYN'],TRI_WEIGHTS)]:
        selected[name],searches[name]=tune_family(y,bank,components,weights)
    return selected,searches

def fuse(bank,config):return sum(w*bank[n] for n,w in zip(config['components'],config['weights']))

def metrics(y,p,t=.5):
    y=np.asarray(y);positive=y==0;pred=p>=t
    tp=int((positive&pred).sum());fn=int((positive&~pred).sum());fp=int((~positive&pred).sum());tn=int((~positive&~pred).sum())
    d_f1=2*tp/max(2*tp+fp+fn,1);g_f1=2*tn/max(2*tn+fp+fn,1)
    return {'accuracy':(tp+tn)/len(y),'macro_f1':(d_f1+g_f1)/2,'weighted_f1':(d_f1*(tp+fn)+g_f1*(tn+fp))/len(y),
            'dropout_recall':tp/max(tp+fn,1),'dropout_precision':tp/max(tp+fp,1),'dropout_f1':d_f1,'fpr':fp/max(fp+tn,1),
            'roc_auc':roc_auc_score(positive,p),'pr_auc_ap':average_precision_score(positive,p),
            'brier':brier_score_loss(positive,p),'tp_dropout':tp,'fn_dropout':fn,'fp_dropout':fp,'tn_dropout':tn,
            'n':len(y),'n_dropout':int(positive.sum()),'n_graduate':int((~positive).sum()),'flagged':int(pred.sum())}

def nested_cv(X,y,features,out):
    outer=RepeatedStratifiedKFold(n_splits=FOLDS,n_repeats=REPEATS,random_state=SEED);rows=[];config_rows=[]
    for fold,(development,evaluation) in enumerate(outer.split(X,y),1):
        tr,va=train_test_split(development,test_size=.25,stratify=y[development],random_state=SEED+fold)
        _,p,_=fit_bank(features,X.iloc[tr],y[tr],{'val':X.iloc[va],'outer':X.iloc[evaluation]})
        configs,_=select_configs(y[va],p['val'])
        for name,c in configs.items():
            rows.append({'fold':fold,'repeat':(fold-1)//FOLDS+1,'model':name,'threshold':c['threshold'],**metrics(y[evaluation],fuse(p['outer'],c)[:,0],c['threshold'])})
            config_rows.append({'fold':fold,'model':name,**c})
        dump(out/'cv_selection_log.json',config_rows)
        pd.DataFrame(rows).to_csv(out/'nested_cv_folds.csv',index=False)
        print(f'  nested CV {fold}/{FOLDS*REPEATS}',flush=True)
    frame=pd.DataFrame(rows)
    frame.groupby('model')[['macro_f1','dropout_recall','roc_auc','pr_auc_ap','brier']].agg(['mean','std']).to_csv(out/'nested_cv_summary.csv')

def bootstrap_and_tests(y,probs,configs,out):
    # Resample the same test rows for every model; stratification preserves class counts.
    rng=np.random.default_rng(SEED);indices=[np.flatnonzero(y==v) for v in [0,1]]
    names=['LR','LR_balanced','RF','XGBoost','Dual_tuned','Hybrid_tuned'];keys=['macro_f1','dropout_recall','roc_auc','pr_auc_ap','brier']
    samples={n:[] for n in names}
    for _ in range(BOOTSTRAPS):
        idx=np.concatenate([rng.choice(a,len(a),replace=True) for a in indices])
        for n in names:
            m=metrics(y[idx],probs[n][idx],configs[n]['threshold']);samples[n].append([m[k] for k in keys])
    intervals=[];comparisons=[];anchor='Hybrid_tuned';a=(probs[anchor]>=configs[anchor]['threshold'])==(y==0)
    for n in names:
        arr=np.asarray(samples[n]);np.save(out/f'bootstrap_{n}.npy',arr)
        for k,j in zip(keys,range(len(keys))):
            lo,hi=np.quantile(arr[:,j],[.025,.975]);intervals.append({'model':n,'metric':k,'low':lo,'high':hi})
        if n==anchor:continue
        b=(probs[n]>=configs[n]['threshold'])==(y==0);wins=int((a&~b).sum());losses=int((~a&b).sum())
        p=binomtest(wins,wins+losses,p=.5).pvalue if wins+losses else 1.
        diff=np.asarray(samples[anchor])-arr
        record={'hybrid':anchor,'baseline':n,'hybrid_correct_baseline_wrong':wins,'hybrid_wrong_baseline_correct':losses,'mcnemar_exact_p':p}
        for j,k in enumerate(keys):record[k+'_delta_low'],record[k+'_delta_high']=np.quantile(diff[:,j],[.025,.975])
        comparisons.append(record)
    order=np.argsort([r['mcnemar_exact_p'] for r in comparisons]);maximum=0.
    for rank,i in enumerate(order):
        maximum=max(maximum,min(1.,(len(order)-rank)*comparisons[i]['mcnemar_exact_p']));comparisons[i]['mcnemar_holm_p']=maximum
    pd.DataFrame(intervals).to_csv(out/'holdout_bootstrap_ci.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired_tests.csv',index=False)

def wilson(k,n):
    if not n:return np.nan,np.nan
    z=1.95996398454;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half

def group_and_plots(X,y,probs,configs,out):
    rows=[];curve=[]
    for name in ['LR_balanced','RF','XGBoost','Hybrid_tuned']:
        p=probs[name];pred=p>=configs[name]['threshold']
        for group in ['Gender','Scholarship holder','Displaced']:
            for value in sorted(X[group].unique()):
                ix=np.asarray(X[group]==value);pos=(y==0)&ix;neg=(y==1)&ix
                tp=int((pred&pos).sum());fp=int((pred&neg).sum());np_=int(pos.sum());nn=int(neg.sum())
                lo,hi=wilson(tp,np_);flo,fhi=wilson(fp,nn)
                rows.append({'model':name,'group':group,'value':value,'n':int(ix.sum()),'n_dropout':np_,'n_graduate':nn,
                             'recall':tp/np_ if np_ else np.nan,'recall_low':lo,'recall_high':hi,'fpr':fp/nn if nn else np.nan,
                             'fpr_low':flo,'fpr_high':fhi,'small_denominator':min(np_,nn)<30})
        frac,mean=calibration_curve(y==0,p,n_bins=10,strategy='quantile')
        for a,b in zip(mean,frac):curve.append({'model':name,'mean_predicted_dropout':a,'observed_dropout_fraction':b})
        plt.plot(mean,frac,marker='o',label=name)
    plt.plot([0,1],[0,1],'k--');plt.xlabel('Predicted dropout probability');plt.ylabel('Observed dropout proportion');plt.legend();plt.tight_layout();plt.savefig(out/'calibration.png',dpi=160);plt.close()
    pd.DataFrame(rows).to_csv(out/'group_metrics.csv',index=False);pd.DataFrame(curve).to_csv(out/'calibration_points.csv',index=False)
    trade=[]
    for name in ['LR_balanced','RF','XGBoost','Hybrid_tuned']:
        f,r,_=score_grid(y,probs[name]);plt.plot(r,f,label=name)
        trade.extend({'model':name,'threshold':t,'macro_f1':a,'recall':b} for t,a,b in zip(THRESHOLDS,f,r))
    plt.xlabel('Dropout recall');plt.ylabel('Macro F1');plt.legend();plt.tight_layout();plt.savefig(out/'test_threshold_tradeoff_descriptive.png',dpi=160);plt.close()
    pd.DataFrame(trade).to_csv(out/'test_threshold_tradeoff_descriptive.csv',index=False)
    # Descriptive test curves above are never used for parameter selection.

def sensitivity_scenario(df,binary,tr,va,te,scenario,features,out):
    out.mkdir(parents=True);X=binary.drop(columns='Target');y=(binary.Target=='Graduate').to_numpy(dtype=int)
    print('SCENARIO',scenario,flush=True)
    models,p,cost=fit_bank(features,X.iloc[tr],y[tr],{'val':X.iloc[va]})
    configs,search=select_configs(y[va],p['val']);dump(out/'selected_before_test.json',configs);dump(out/'validation_weight_search.json',search)
    dump(out/'estimator_parameters.json',{n:m.get_params(deep=True) for n,m in models.items()})
    # Only after selection is written do we predict the held-out test set.
    bank={};latency={}
    for name,m in models.items():
        start=time.perf_counter();bank[name]=m.predict_proba(X.iloc[te]);latency[name]=time.perf_counter()-start
    rows=[];probs={};predictions=pd.DataFrame({'row_id':binary.index[te],'y':y[te]})
    for name,c in configs.items():
        prob=fuse(bank,c)[:,0];probs[name]=prob;predictions[name+'_prob_dropout']=prob
        predictions[name+'_pred_label']=np.where(prob>=c['threshold'],0,1)
        for mode,t in [('default_0.5',.5),('validation_tuned',c['threshold'])]:
            rows.append({'scenario':scenario,'model':name,'mode':mode,'threshold':t,
                         'fit_seconds':sum(cost[n] for n in c['components']),
                         'predict_batch_seconds':sum(latency[n] for n in c['components']),
                         'branches':len(c['components']),**metrics(y[te],prob,t)})
    pd.DataFrame(rows).to_csv(out/'test_metrics.csv',index=False);predictions.to_csv(out/'test_predictions.csv',index=False)
    bootstrap_and_tests(y[te],probs,configs,out);group_and_plots(X.iloc[te],y[te],probs,configs,out)
    # Outer CV evaluation never participates in its own inner parameter selection.
    development=np.concatenate([tr,va]);nested_cv(X.iloc[development].reset_index(drop=True),y[development],features,out)
    return rows,models,configs

def sampler_ablation(binary,tr,va,te,out):
    out.mkdir();X=binary.drop(columns='Target');y=(binary.Target=='Graduate').to_numpy(dtype=int)
    basic=pipeline(S0,'basic');basic.fit(X.iloc[tr],y[tr]);vbasic=basic.predict_proba(X.iloc[va]);tbasic=basic.predict_proba(X.iloc[te]);rows=[];logs=[]
    for sampler in ['none','ros','adasyn','smoteenn']:
        val={'LR_basic':vbasic};test={'LR_basic':tbasic}
        for name,kind in [('LR_freq','lr'),('XGB_freq','xgb')]:
            m=pipeline(S0,'freq',kind,sampler);m.fit(X.iloc[tr],y[tr]);val[name]=m.predict_proba(X.iloc[va]);test[name]=m.predict_proba(X.iloc[te])
        c,search=tune_family(y[va],val,['LR_basic','LR_freq','XGB_freq'],TRI_WEIGHTS);logs.append({'sampler':sampler,'selection':c})
        rows.append({'sampler':sampler,'threshold':c['threshold'],'weights':c['weights'],**metrics(y[te],fuse(test,c)[:,0],c['threshold'])})
    pd.DataFrame(rows).to_csv(out/'sampler_comparison.csv',index=False);dump(out/'selection_log.json',logs)

def multiclass_auxiliary(df,out):
    out.mkdir();y=df.Target.map({'Dropout':0,'Enrolled':1,'Graduate':2}).to_numpy();indices=np.arange(len(df))
    dev,te=train_test_split(indices,test_size=.2,stratify=y,random_state=SEED)
    tr,va=train_test_split(dev,test_size=.25,stratify=y[dev],random_state=SEED)
    pd.DataFrame({'row_id':indices,'split':['train' if i in set(tr) else 'validation' if i in set(va) else 'test' for i in indices]}).to_csv(out/'splits.csv',index=False)
    rows=[]
    for scenario in ['original21','no_financial18']:
        models,p,_=fit_bank(SCENARIOS[scenario],df.iloc[tr],y[tr],{'val':df.iloc[va]},multiclass=True)
        names=['LR_basic','LR_freq_ADASYN','XGB_freq_ADASYN'];choices=[]
        for w in TRI_WEIGHTS:
            prob=sum(v*p['val'][n] for v,n in zip(w,names));choices.append((f1_score(y[va],prob.argmax(1),average='macro'),w))
        best=sorted(choices,key=lambda a:(-a[0],a[1]))[0][1];dump(out/f'{scenario}_selection.json',{'weights':best,'objective':'validation three-class macro F1; no binary threshold'})
        test={n:m.predict_proba(df.iloc[te]) for n,m in models.items()};test['Hybrid_multiclass']=sum(v*test[n] for v,n in zip(best,names))
        for name,prob in test.items():
            pred=prob.argmax(1);r={'scenario':scenario,'model':name,'accuracy':accuracy_score(y[te],pred),'macro_f1':f1_score(y[te],pred,average='macro')}
            rep=classification_report(y[te],pred,labels=[0,1,2],target_names=['Dropout','Enrolled','Graduate'],output_dict=True,zero_division=0)
            for label in ['Dropout','Enrolled','Graduate']:r[label+'_recall']=rep[label]['recall'];r[label+'_n']=rep[label]['support']
            rows.append(r);dump(out/f'{scenario}_{name}_report.json',rep)
            np.savetxt(out/f'{scenario}_{name}_confusion.csv',confusion_matrix(y[te],pred,labels=[0,1,2]),delimiter=',',fmt='%d')
        pd.DataFrame({'row_id':df.index[te],'y':y[te],**{n:prob.argmax(1) for n,prob in test.items()}}).to_csv(out/f'{scenario}_test_predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'multiclass_metrics.csv',index=False)

def legacy_reproduction(binary,tr,va,te,out):
    out.mkdir();X=binary.drop(columns='Target');y=(binary.Target=='Graduate').to_numpy(dtype=int);dev=np.concatenate([tr,va]);p=[];rows=[]
    # Preserved old architecture and fixed settings; not used to select revised models.
    for variant,kind,sampler in [('basic','lr','none'),('freq','lr','adasyn'),('freq','xgb','adasyn')]:
        m=pipeline(S0,variant,kind,sampler)
        # XGBoost histogram training can differ with worker count. Preserve original -1 here.
        if kind=='xgb':m.set_params(model__n_jobs=-1)
        m.fit(X.iloc[dev],y[dev]);p.append(m.predict_proba(X.iloc[te])[:,0])
    prob=.4*p[0]+.2*p[1]+.4*p[2]
    pd.DataFrame([{'threshold':.425,**metrics(y[te],prob,.425)}]).to_csv(out/'legacy_fixed_config_metrics.csv',index=False)
    pd.DataFrame({'row_id':binary.index[te],'y':y[te],'p_dropout':prob}).to_csv(out/'test_predictions.csv',index=False)

def feature_audit(out):
    rows=[];explicit=['Application mode','Application order','Course','Daytime/evening attendance','Previous qualification','Admission grade','Age at enrollment']
    for c in S0+MACRO:
        if c in FINANCIAL:status='Ambiguous collection timestamp; removed in conservative sensitivity analysis'
        elif c in MACRO:status='Annual context; exact release vintage at registration unverified; exploratory sensitivity only'
        elif c in explicit:status='Enrollment-associated definition; per-record timestamp not released'
        else:status='Background/entry-associated definition; exact per-record collection timestamp unverified'
        rows.append({'feature':c,'timing_evidence':status,'sources':'https://doi.org/10.3390/data7110146 ; https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success'})
    pd.DataFrame(rows).to_csv(out/'feature_timing_audit.csv',index=False)

def permutation_diagnostics(data_path,out):
    """Post-selection interpretation only; no hyperparameter or feature selection."""
    out=Path(out);df=pd.read_csv(data_path,sep=';');df.columns=df.columns.str.strip()
    splits=pd.read_csv(out/'binary_split_indices.csv')
    binary=df[df.Target.isin(['Dropout','Graduate'])];yb=(binary.Target=='Graduate').to_numpy(dtype=int)
    dev,test_pos=train_test_split(np.arange(len(binary)),test_size=.2,stratify=yb,random_state=SEED)
    train_pos,val_pos=train_test_split(dev,test_size=.25,stratify=yb[dev],random_state=SEED)
    tr=binary.index[train_pos].to_numpy();te=binary.index[test_pos].to_numpy()
    assert set(tr)==set(splits.loc[splits.split=='train','row_id'])
    assert list(te)==pd.read_csv(out/'original21'/'test_predictions.csv').row_id.tolist()
    ytr=(df.loc[tr,'Target']=='Graduate').to_numpy(dtype=int);yte=(df.loc[te,'Target']=='Graduate').to_numpy(dtype=int)
    for scenario in ['original21','no_financial18']:
        c=json.loads((out/scenario/'selected_before_test.json').read_text())['Hybrid_tuned']
        bank=builders(SCENARIOS[scenario]);models={n:bank[n] for n in c['components']}
        for m in models.values():
            with threadpool_limits(limits=N_JOBS):m.fit(df.loc[tr],ytr)
        def prob(X):return sum(w*models[n].predict_proba(X)[:,0] for n,w in zip(c['components'],c['weights']))
        original=prob(df.loc[te]);saved=pd.read_csv(out/scenario/'test_predictions.csv')['Hybrid_tuned_prob_dropout'].to_numpy()
        assert np.allclose(original,saved,rtol=0,atol=1e-10), 'Diagnostic refit differs from frozen primary model.'
        base=metrics(yte,original,c['threshold'])['macro_f1'];rng=np.random.default_rng(SEED);records=[]
        for feature in SCENARIOS[scenario]:
            diffs=[]
            for repeat in range(5):
                perm=df.loc[te].copy();perm[feature]=rng.permutation(perm[feature].to_numpy())
                diffs.append(base-metrics(yte,prob(perm),c['threshold'])['macro_f1'])
            records.append({'feature':feature,'macro_f1_decrease_mean':np.mean(diffs),'macro_f1_decrease_sd':np.std(diffs,ddof=1),'repeats':5})
        table=pd.DataFrame(records).sort_values('macro_f1_decrease_mean',ascending=False)
        table.to_csv(out/scenario/'permutation_importance.csv',index=False)
        small=table.head(12).iloc[::-1];fig,ax=plt.subplots(figsize=(8,5));ax.barh(small.feature,small.macro_f1_decrease_mean,xerr=small.macro_f1_decrease_sd)
        ax.set_xlabel('Holdout Macro F1 decrease after raw-feature permutation');fig.tight_layout();fig.savefig(out/scenario/'permutation_importance.png',dpi=160);plt.close(fig)
    dump(out/'permutation_diagnostics_completed.json',{'complete':True,'repeats':5,'purpose':'descriptive interpretation only; correlated predictors and off-manifold permutations limit interpretation'})

def validate_engineering(df):
    # Meaningful guards: removed-variable invariance and train-only category frequencies.
    features=SCENARIOS['no_financial18'];sample=df.iloc[:100].copy();changed=sample.copy()
    changed[FINANCIAL]=1-changed[FINANCIAL]
    for variant in ['raw','basic','freq']:
        fe=FeatureEngineer(features,variant).fit(sample);pd.testing.assert_frame_equal(fe.transform(sample),fe.transform(changed))
        assert not any(c in fe.transform(sample) for c in FINANCIAL)
    fe=FeatureEngineer(S0,'freq').fit(sample);saved=json.dumps(fe.maps_,sort_keys=True);test=sample.iloc[:2].copy();test['Course']=999999
    assert (fe.transform(test)['Course frequency']==0).all();assert saved==json.dumps(fe.maps_,sort_keys=True)
    assert len(TRI_WEIGHTS)==36 and all(abs(sum(w)-1)<1e-10 for w in TRI_WEIGHTS)
    print('Feature-removal invariance and train-only frequency checks passed.',flush=True)

def run_all(data_path,output_root):
    start=time.perf_counter();data_path=Path(data_path).resolve();df=pd.read_csv(data_path,sep=';');df.columns=df.columns.str.strip()
    assert df.shape==(4424,37);assert df.isna().sum().sum()==0
    assert df.Target.value_counts().to_dict()=={'Graduate':2209,'Dropout':1421,'Enrolled':794}
    out=Path(output_root)/datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ');out.mkdir(parents=True)
    versions={n:importlib.metadata.version(n) for n in ['numpy','pandas','scikit-learn','imbalanced-learn','xgboost','scipy','matplotlib','nbformat','nbclient','ipykernel','threadpoolctl']}
    dump(out/'protocol_before_run.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'data_path':data_path,'data_sha256':sha(data_path),
         'original_notebook_sha256':sha(ORIGINAL_SOURCE) if ORIGINAL_SOURCE.exists() else None,'seed':SEED,'trees':TREES,'outer_cv':[FOLDS,REPEATS],
         'split':'60% train, 20% validation, 20% historical holdout; freeze fitted models after validation; NO train+validation refit in primary analysis',
         'selection':'min distance below (macro F1=.80, dropout recall=.80); ties macro F1, recall, threshold proximity to .5, deterministic weights',
         'threshold_grid':THRESHOLDS.tolist(),'dual_weights':DUAL_WEIGHTS,'tri_weights':TRI_WEIGHTS,'bootstrap':BOOTSTRAPS,
         'limitations':['historical test set previously examined; revision holdout is not a new untouched external test',
                        '.80 operating target is an analyst-defined heuristic, not an institutionally validated utility',
                        'feature collection timestamps remain unverified; sensitivity cannot establish timing',
                        'nested CV fold results are correlated; do not apply naive independent-fold t-tests'],
         'versions':versions,'python':sys.version,'platform':platform.platform(),'n_jobs':N_JOBS})
    (out/'requirements-lock.txt').write_text('\n'.join(f'{n}=={v}' for n,v in versions.items())+'\n',encoding='utf8')
    validate_engineering(df);feature_audit(out)
    binary=df[df.Target.isin(['Dropout','Graduate'])].copy();y=(binary.Target=='Graduate').to_numpy(dtype=int);ix=np.arange(len(binary))
    dev,te=train_test_split(ix,test_size=.2,stratify=y,random_state=SEED);tr,va=train_test_split(dev,test_size=.25,stratify=y[dev],random_state=SEED)
    assert not set(tr)&set(va) and not set(tr)&set(te) and not set(va)&set(te)
    pd.DataFrame({'row_id':binary.index,'y':y,'split':['train' if i in set(tr) else 'validation' if i in set(va) else 'test' for i in ix]}).to_csv(out/'binary_split_indices.csv',index=False)
    all_rows=[]
    for scenario,features in SCENARIOS.items():
        rows,_,_=sensitivity_scenario(df,binary,tr,va,te,scenario,features,out/scenario);all_rows+=rows
        pd.DataFrame(all_rows).to_csv(out/'all_binary_results.csv',index=False)
    print('Sampler ablation',flush=True);sampler_ablation(binary,tr,va,te,out/'sampler_ablation')
    print('Multiclass auxiliary analysis',flush=True);multiclass_auxiliary(df,out/'multiclass')
    print('Original fixed-configuration reproduction',flush=True);legacy_reproduction(binary,tr,va,te,out/'legacy_reproduction')
    print('Descriptive permutation importance',flush=True);permutation_diagnostics(data_path,out)
    dump(out/'completed.json',{'elapsed_seconds':time.perf_counter()-start,'complete':True})
    print('COMPLETED',out,flush=True)
    return out

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    result=run_all(Path(os.environ.get('IJASEIT_DATA',root/'data.csv')),root/'results')
