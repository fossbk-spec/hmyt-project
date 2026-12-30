"""Recompute final threshold-development metrics locally; emit aggregates only."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

PUBLIC = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retained-scores', type=Path, required=True)
    parser.add_argument('--candidate-scores', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(args.output.resolve() not in {p.resolve() for p in [args.retained_scores, args.candidate_scores, args.manifest]}, 'Output overlaps private input')
    keys = ['patient_id', 'cxr_filename']
    retained = pd.read_csv(args.retained_scores, dtype={'patient_id': str}, float_precision='round_trip')
    candidate = pd.read_csv(args.candidate_scores, dtype={'patient_id': str}, float_precision='round_trip')
    manifest = pd.read_csv(args.manifest, dtype={'patient_id': str})
    require(not manifest.duplicated(keys).any(), 'Duplicate manifest examination')
    require(manifest.groupby('patient_id').role.nunique().max() == 1, 'Patient-role overlap')
    role_digest = hashlib.sha256(manifest[[*keys, 'role']].sort_values(keys).to_csv(index=False, lineterminator='\n').encode()).hexdigest()
    require(role_digest == '1e9ec1209af40c8e3582f1eb3a3cdfa36a24fa64b0c1fcce2f34da9f5b13c425', 'Frozen role digest mismatch')
    require(not retained.duplicated(keys).any() and not candidate.duplicated(keys).any(), 'Duplicate score examination')
    target = 'composite_slvh_dlv'
    threshold = retained[retained.role.eq('threshold')].copy()
    expected = manifest[manifest.role.eq('threshold')]
    paired = threshold.merge(expected[keys + [target]], on=keys, how='outer', validate='one_to_one', indicator=True, suffixes=('', '_manifest'))
    require(paired['_merge'].eq('both').all(), 'Threshold keys mismatch')
    require(paired[target].eq(paired[target + '_manifest']).all(), 'Threshold labels mismatch')
    paired = threshold.merge(candidate, on=keys, how='outer', validate='one_to_one', indicator=True, suffixes=('', '_candidate'))
    require(paired['_merge'].eq('both').all(), 'Candidate key coverage mismatch')
    require(paired[target].eq(paired[target + '_candidate']).all(), 'Candidate label mismatch')
    require(np.allclose(paired.probability, paired.original_probability, atol=1e-12, rtol=0), 'Original scores differ across run artifacts')
    require(len(paired) == 2212 and paired.patient_id.nunique() == 741 and int(paired[target].sum()) == 285, 'Unexpected evaluation cohort')
    decision = json.loads((PUBLIC / 'results/completed_20261211/chexpert_multitask/public/research_decision.json').read_text())
    results = {}
    for name, column, saved_name in [('retained', 'probability', 'original'), ('candidate', 'candidate_probability', 'candidate_threshold_result')]:
        saved = decision[saved_name]
        y = paired[target].to_numpy(); p = paired[column].to_numpy()
        require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Invalid probabilities')
        tn, fp, fn, tp = confusion_matrix(y, p >= saved['threshold'], labels=[0, 1]).ravel()
        metrics = dict(roc_auc=float(roc_auc_score(y, p)), average_precision=float(average_precision_score(y, p)),
                       tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn), fnr=float(fn/(tp+fn)), fpr=float(fp/(fp+tn)))
        for key, value in metrics.items():
            require(abs(value - saved[key]) < 1e-12, 'Recomputed aggregate differs from saved report')
        results[name] = dict(threshold=saved['threshold'], **metrics, all_reported_metrics_match=True)
    result = dict(status='PASSED', scope='recompute from original saved per-examination predictions, not fresh inference or training',
                  images=2212, patients=741, positive_images=285, role='threshold development, reused',
                  frozen_role_digest_matches=True, independent_validation=False, fresh_inference=False, retraining=False,
                  sources_sha256={name: sha(p) for name, p in [('retained_scores', args.retained_scores), ('candidate_scores', args.candidate_scores), ('manifest', args.manifest)]},
                  results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
