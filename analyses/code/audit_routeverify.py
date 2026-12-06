"""Audit des plis et des prédictions RouteVerify recalculées, sans lire ses scores publiés."""
import argparse
import csv
import gzip
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import warnings

SEED = 20260829
SHA = '2978b6edd123a33649dc821474467792aaed2b23'
MODELS = {
    'gemma4': 'Gemma 4 26B-A4B', 'nemotron3_nano': 'Nemotron-3 Nano 30B-A3B',
    'nemotron35_lightning': 'Nemotron-3.5 Lightning 30B-A3B', 'qwen36_moe': 'Qwen3.6-35B-A3B',
    'gpt_oss': 'GPT-OSS-20B', 'qwen3_moe': 'Qwen3-30B-A3B',
    'glm4_moe_lite': 'GLM-4.7-Flash', 'gpt_oss_120b': 'GPT-OSS-120B',
}


def load_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def pair_concordance(scores, rows):
    pairs = defaultdict(dict)
    for value, row in zip(scores, rows, strict=True):
        pair = pairs[row['pair_id']]
        assert row['label'] not in pair
        pair[row['label']] = value
    assert len(pairs) == 290
    diffs = [pair['corrupt'] - pair['clean'] for pair in pairs.values()]
    return float(np.mean([(delta > 0) + 0.5 * (delta == 0) for delta in diffs]))


def bootstrap_auc(scores, labels, weights):
    # Les ex aequo reçoivent un demi-crédit, comme roc_auc_score.
    _, bins = np.unique(scores, return_inverse=True)
    result = []
    for w in weights:
        pos = np.bincount(bins, weights=w * labels)
        neg = np.bincount(bins, weights=w * ~labels)
        numerator = pos @ (np.cumsum(neg) - 0.5 * neg)
        result.append(numerator / (pos.sum() * neg.sum()))
    return np.asarray(result)


def grouped_scores(features, labels, folds):
    features = np.asarray(features, dtype=np.float64)
    result = np.full(len(labels), np.nan)
    with warnings.catch_warnings(), threadpool_limits(limits=2):
        warnings.simplefilter('error', ConvergenceWarning)
        for fold in sorted(set(folds)):
            train = folds != fold
            scaler = StandardScaler().fit(features[train])
            probe = LogisticRegression(C=1, class_weight='balanced', solver='liblinear', max_iter=2000, random_state=SEED)
            probe.fit(scaler.transform(features[train]), labels[train].astype(int))
            result[~train] = probe.decision_function(scaler.transform(features[~train]))
    assert np.isfinite(result).all()
    return result


def audit(repo, fitted):
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == SHA
    root = repo / 'secondary/probe'
    index = load_json(root / 'features/index.json')
    manifest = load_json(root / index['folds']['path'])
    reference_groups = {pair['pair_id']: pair['analysis_group_id'] for pair in manifest['pairs']}
    fold_groups = manifest['split_manifest']['folds']
    groups = sorted(set(reference_groups.values()))
    fold_by_group = {}
    for fold in fold_groups:
        train, test = set(fold['train_group_ids']), set(fold['eval_group_ids'])
        assert train.isdisjoint(test) and train | test == set(groups)
        assert test.isdisjoint(fold_by_group)
        fold_by_group.update({group: fold['fold_index'] for group in test})
    assert len(groups) == len(fold_by_group) == 235
    rng = np.random.default_rng(SEED)
    boot_counts = [np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups)) for _ in range(1000)]
    grouped_counts = np.stack(boot_counts)
    paths = [fitted / name for name in ('validation.json', 'interface_access_summary.csv', 'interface_access_oof_predictions.jsonl.gz')]
    with paths[1].open() as handle:
        cells = list(csv.DictReader(handle))
    oof = defaultdict(dict)
    with gzip.open(paths[2], 'rt') as handle:
        for line in handle:
            row = json.loads(line)
            cell = (row['model_id'], row['anchor'], row['feature_family'])
            assert row['sample_id'] not in oof[cell]
            oof[cell][row['sample_id']] = row
    assert len(cells) == len(oof) == 138
    model_outputs = []
    common_split = None
    for entry in index['models']:
        model = entry['model_id']
        rows = [json.loads(line) for line in (root / entry['rows']['path']).read_text().splitlines()]
        row_ids = [row['sample_id'] for row in rows]
        assignment = {(row['sample_id'], row['pair_id'], row['analysis_group_id'], row['fold_index'], row['label']) for row in rows}
        if common_split is None:
            common_split = assignment
        assert assignment == common_split and len(assignment) == 580
        for row in rows:
            assert reference_groups[row['pair_id']] == row['analysis_group_id']
            assert fold_by_group[row['analysis_group_id']] == row['fold_index']
        folds = np.array([row['fold_index'] for row in rows])
        labels = np.array([row['label'] == 'corrupt' for row in rows])
        features = np.array([[row['boundary_step'], row['token_position']] for row in rows])
        group_index = {group: idx for idx, group in enumerate(groups)}
        weights = grouped_counts[:, [group_index[row['analysis_group_id']] for row in rows]]
        meta_scores = grouped_scores(features, labels, folds)
        meta_auc = float(roc_auc_score(labels, meta_scores))
        pairs = defaultdict(dict)
        for row in rows:
            pairs[row['pair_id']][row['label']] = row['boundary_step']
        n_different = sum(pair['corrupt'] != pair['clean'] for pair in pairs.values())
        selected = {'model_id': model, 'name': MODELS[model], 'middle_layer': entry['anchors']['middle']['layer'],
                    'fold_eval_rows': np.bincount(folds).tolist(), 'pairs_with_different_boundary_step': n_different,
                    'metadata_only': {'features': ['boundary_step', 'token_position'], 'auroc': meta_auc,
                                      'pair_concordance': pair_concordance(meta_scores, rows)}, 'middle': {}}
        middle_scores = {}
        for cell in (item for item in cells if item['model_id'] == model):
            key = (model, cell['anchor'], cell['feature_family'])
            preds = oof[key]
            assert set(preds) == set(row_ids)
            for item in rows:
                pred = preds[item['sample_id']]
                assert all(pred[k] == item[k] for k in ['label', 'fold_index', 'group_id', 'analysis_group_id'])
            scores = np.array([preds[s]['score'] for s in row_ids])
            auc = float(roc_auc_score(labels, scores))
            assert abs(auc - float(cell['micro_oof_auroc'])) < 1e-12
            if cell['anchor'] == 'middle':
                middle_scores[cell['feature_family']] = scores
                selected['middle'][cell['feature_family']] = {
                    'auroc': auc, 'ci95_conditional': [float(cell['ci_low']), float(cell['ci_high'])],
                    'pair_concordance': pair_concordance(scores, rows),
                }
        layer = selected['middle_layer']
        with np.load(root / entry['bundle']['path'], allow_pickle=False) as arrays:
            residual = arrays[f'layer_{layer}.post_moe_residual']
            logits = arrays[f'layer_{layer}.router_logits']
            features_joint = np.concatenate((residual, logits), axis=1)
        joint_scores = grouped_scores(features_joint, labels, folds)
        repeat_control = grouped_scores(residual, labels, folds)
        np.testing.assert_allclose(repeat_control, middle_scores['post_moe_residual'], atol=1e-7, rtol=1e-5)
        joint_auc = float(roc_auc_score(labels, joint_scores))
        selected['residual_plus_logits'] = {'feature_dim': features_joint.shape[1], 'auroc': joint_auc,
                                             'pair_concordance': pair_concordance(joint_scores, rows)}
        compared = dict(middle_scores, metadata_only=meta_scores, joint=joint_scores)
        boot = {name: bootstrap_auc(compared[name], labels, weights) for name in ['router_logits', 'post_moe_residual', 'metadata_only', 'joint']}
        selected['paired_differences'] = {}
        selected['paired_differences']['joint_minus_post_moe_residual'] = {
            'delta_auroc': joint_auc - selected['middle']['post_moe_residual']['auroc'],
            'ci95_conditional': np.quantile(boot['joint'] - boot['post_moe_residual'], [0.025, 0.975]).tolist(),
        }
        for other, other_auc in [('post_moe_residual', selected['middle']['post_moe_residual']['auroc']), ('metadata_only', meta_auc)]:
            selected['paired_differences']['logits_minus_' + other] = {
                'delta_auroc': selected['middle']['router_logits']['auroc'] - other_auc,
                'ci95_conditional': np.quantile(boot['router_logits'] - boot[other], [0.025, 0.975]).tolist(),
            }
        model_outputs.append(selected)
    return {'repo': 'https://github.com/yucheng-du/RouteVerify', 'commit': commit, 'npz_bytes': index['compressed_npz_bytes'],
            'folds_sha256': digest(root / index['folds']['path']), 'validation': load_json(paths[0]),
            'refit_artifact_sha256': {path.name: digest(path) for path in paths},
            'fold_eval_component_counts': [len(fold['eval_group_ids']) for fold in fold_groups],
            'checked_all_cells_against_sklearn_auc': len(cells), 'identical_rows_labels_group_folds_across_models': True,
            'bootstrap': {'unit': 'source_component', 'draws': 1000, 'seed': SEED, 'conditional_on_fitted_OOF': True},
            'models': model_outputs}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('repo', type=Path)
    ap.add_argument('fitted', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    result = audit(args.repo, args.fitted)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
