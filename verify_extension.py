"""Validate all extension predictions, partitions and pairwise results from the distributed files."""
from verify_results import ROOT,RUN,read_csv,metrics,sha,SCENARIOS
from pathlib import Path
from math import isclose,comb
import json,collections

def verify(folder=None):
    folder=Path(folder or ROOT/'results/extension_20261213')
    plan=json.loads((folder/'design.json').read_text())
    assert (folder/'completed.json').exists() and plan['dataset']==sha(ROOT/'data.csv')
    split=read_csv(RUN/'binary_split_indices.csv')
    target={int(a['row_id']):int(a['y']) for a in split}
    parts={k:{int(a['row_id']) for a in split if a['split']==k} for k in ['train','validation','test']}
    dev=parts['train']|parts['validation']
    count=0
    for scenario in SCENARIOS:
        root=folder/scenario
        rows=read_csv(root/'test.csv')+read_csv(root/'folds.csv')
        reference={(int(a['fold']),a['model']):a for a in read_csv(RUN/scenario/'nested_cv_folds.csv')}
        assert len(rows)==357
        outer=[]
        for fold in range(16):
            d=root/f'fold_{fold:02d}'
            lock=json.loads((d/'locked.json').read_text())
            eva=read_csv(d/'evaluation.csv')
            val=read_csv(d/'validation.csv')
            fit=set(lock['fit_ids'])
            va={int(a['row_id']) for a in val}
            te={int(a['row_id']) for a in eva}
            assert len(fit)+len(va)+len(te)==len(fit|va|te)
            assert not fit&va and not (fit|va)&te
            assert va==set(lock['val_ids']) and len(te)==len(eva)
            if fold:
                assert fit|va|te==dev
                outer.extend(te)
            else:
                assert (fit,va,te)==(parts['train'],parts['validation'],parts['test'])
                assert {int(a['row_id']) for a in read_csv(d/'stack_oof.csv')}==fit
            assert all(target[int(a['row_id'])]==int(a['y']) for a in eva+val)
            assert all(float(a['Hard'])==sum(float(a[k])>=.5 for k in ['RF','XGBoost'])/2 for a in eva+val)
            selected=[r for r in rows if int(r['fold'])==fold]
            assert len({r['model'] for r in selected})==21
            y=[int(a['y']) for a in eva]
            ok={}
            for r in selected:
                k=r['model']
                t=float(r['threshold'])
                if r['mode']=='selected':
                    assert t==lock['configs'][k]['threshold'] and t in plan['thresholds']
                    ok[k]=[(float(a[k])>=t)==(int(a['y'])==0) for a in eva]
                p=[float(a[k]) for a in eva]
                for metric,v in metrics(y,p,t).items():
                    assert isclose(v,float(r[metric]),abs_tol=1e-9),(scenario,fold,k,metric)
                if (fold,k) in reference:
                    for met in ['threshold','macro_f1','dropout_recall']:
                        assert isclose(float(r[met]),float(reference[fold,k][met]),abs_tol=1e-9)
                count+=1
            if fold==0:
                tests=read_csv(root/'paired.csv')
                assert len(tests)==12
                prev=0.
                for j,t in enumerate(sorted(tests,key=lambda r:float(r['p']))):
                    ab=list(zip(ok['Hybrid_tuned'],ok[t['model']]))
                    w=ab.count((True,False));l=ab.count((False,True))
                    assert (w,l)==(int(t['wins']),int(t['losses']))
                    p=min(1,2*sum(comb(w+l,b) for b in range(min(w,l)+1))/2**(w+l))
                    prev=max(prev,min(1,p*(12-j)))
                    assert isclose(prev,float(t['holm_p']),abs_tol=1e-12)
        assert set(outer)==dev and set(collections.Counter(outer).values())=={3}
    return dict(scenarios=4,models=21,holdout_rows=168,outer_rows=count-168,paired_checks=48,pass_checks=True)
if __name__=='__main__':print(verify())

