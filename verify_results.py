"""Verify saved results without third-party packages, retraining, or local author files."""
from pathlib import Path
import csv, hashlib, json, math

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'results' / 'run_20261210T144620_345697Z'
SCENARIOS = ['original21', 'no_financial18', 'with_macro24', 'no_financial_with_macro21']

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def metrics(labels, scores, threshold):
    positive = [v == 0 for v in labels]
    predicted = [p >= threshold for p in scores]
    tp = sum(a and b for a, b in zip(positive, predicted))
    fn = sum(a and not b for a, b in zip(positive, predicted))
    fp = sum(not a and b for a, b in zip(positive, predicted))
    tn = sum(not a and not b for a, b in zip(positive, predicted))
    n = len(labels); np = tp + fn; ng = tn + fp
    df = 2 * tp / max(2 * tp + fp + fn, 1)
    gf = 2 * tn / max(2 * tn + fp + fn, 1)
    # Mann–Whitney AUC with half credit for ties.
    grouped = {}
    for y, p in zip(positive, scores):
        grouped.setdefault(p, [0, 0])[0 if y else 1] += 1
    lower_negative = 0; wins = 0
    for p in sorted(grouped):
        pos, neg = grouped[p]
        wins += pos * (lower_negative + 0.5 * neg)
        lower_negative += neg
    # Non-interpolated AP; each distinct threshold contributes its recall increment.
    seen = 0; positives_seen = 0; ap = 0
    for p in sorted(grouped, reverse=True):
        pos, neg = grouped[p];seen += pos + neg;positives_seen += pos
        ap += (pos / np) * (positives_seen / seen)
    return {
        'accuracy': (tp + tn) / n, 'macro_f1': (df + gf) / 2,
        'weighted_f1': (df * np + gf * ng) / n,
        'dropout_recall': tp / np, 'dropout_precision': tp / max(tp + fp, 1),
        'dropout_f1': df, 'fpr': fp / ng, 'roc_auc': wins / (np * ng),
        'pr_auc_ap': ap, 'brier': sum((p - int(y))**2 for y, p in zip(positive, scores)) / n,
        'tp_dropout': tp, 'fn_dropout': fn, 'fp_dropout': fp, 'tn_dropout': tn,
        'n': n, 'n_dropout': np, 'n_graduate': ng, 'flagged': tp + fp,
    }

def main():
    protocol = json.loads((RUN / 'protocol_before_run.json').read_text(encoding='utf8'))
    assert sha(ROOT / 'data.csv') == protocol['data_sha256'], 'Dataset hash differs'
    manifest = json.loads((ROOT / 'MANIFEST_SHA256.json').read_text(encoding='utf8'))
    for relative, digest in manifest.items():
        assert sha(ROOT / relative) == digest, f'File changed: {relative}'
    splits = read_csv(RUN / 'binary_split_indices.csv')
    assert len(splits) == len({r['row_id'] for r in splits}) == 3630
    assert {s:sum(r['split'] == s for r in splits) for s in ['train','validation','test']} == {'train':2178,'validation':726,'test':726}
    holdout = {r['row_id'] for r in splits if r['split'] == 'test'}
    checked = 0; cv_checked = 0
    for scenario in SCENARIOS:
        folder = RUN / scenario
        predictions = read_csv(folder / 'test_predictions.csv')
        assert {r['row_id'] for r in predictions} == holdout and len(predictions) == 726
        labels = [int(r['y']) for r in predictions]
        rows = read_csv(folder / 'test_metrics.csv');assert len(rows) == 18
        configs = json.loads((folder / 'selected_before_test.json').read_text(encoding='utf8'))
        for row in rows:
            model = row['model'];t = float(row['threshold'])
            scores = [float(r[model + '_prob_dropout']) for r in predictions]
            if row['mode'] == 'validation_tuned':
                assert t == configs[model]['threshold']
                assert math.isclose(sum(configs[model]['weights']), 1)
                assert [int(r[model+'_pred_label']) for r in predictions] == [0 if p >= t else 1 for p in scores]
            for key, actual in metrics(labels, scores, t).items():
                # XGBoost probabilities were serialized from float32; permit its rounding error in Brier.
                tolerance = 1e-7 if key == 'brier' else 1e-10
                assert math.isclose(actual, float(row[key]), rel_tol=0, abs_tol=tolerance), (scenario, model, key, actual, row[key])
            checked += 1
        cv = read_csv(folder / 'nested_cv_folds.csv')
        assert len(cv) == 135 and len({r['fold'] for r in cv}) == 15
        cv_checked += len(cv)
        assert len(read_csv(folder / 'paired_tests.csv')) == 5
        assert len(read_csv(folder / 'holdout_bootstrap_ci.csv')) == 30
    assert len(read_csv(RUN/'multiclass'/'multiclass_metrics.csv')) == 16
    assert len(read_csv(RUN/'sampler_ablation'/'sampler_comparison.csv')) == 4
    assert (RUN/'permutation_diagnostics_completed.json').exists()
    print(json.dumps({'passed':True,'binary_metric_rows_recomputed':checked,
        'cv_output_rows_checked':cv_checked,'manifest_files_checked':len(manifest),
        'dataset_hash_verified':True,'original_author_notebook_required':False,
        'scope':'Checks saved predictions and artifacts; does not retrain or prove absence of leakage.'},indent=2))

if __name__ == '__main__':
    main()
