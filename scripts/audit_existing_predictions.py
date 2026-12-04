"""Paired, group-level retrospective analysis of saved HBN predictions.

Use the unmodified predictions.csv, splits.json and results.json from one run.
No model fitting or raw EEG access is required. Bootstrap intervals describe
this cohort and are not guarantees under future dataset shift.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def load_run(folder):
    folder = Path(folder)
    results = json.loads((folder / 'results.json').read_text(encoding='utf-8'))
    splits = json.loads((folder / 'splits.json').read_text(encoding='utf-8'))
    with (folder / 'predictions.csv').open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    if results['study'] != 'hbn' or not rows:
        raise ValueError('Expected nonempty HBN predictions')
    fold_by_group = {}
    for split in splits:
        for group in split['test']:
            if group in fold_by_group:
                raise ValueError('Group appears in more than one test fold')
            fold_by_group[group] = split['fold']
    thresholds = {item['fold']: item['threshold'] for item in results['policies']}
    by_subject = {}
    for row in rows:
        sid, group = row['subject'], row['group']
        if group not in fold_by_group:
            raise ValueError(f'No held-out fold for {group}')
        item = by_subject.setdefault(sid, {'group': group, 'label': int(row['label']), 'checkpoints': []})
        if item['group'] != group or item['label'] != int(row['label']):
            raise ValueError(f'Inconsistent subject rows for {sid}')
        item['checkpoints'].append((int(row['checkpoint_seconds']), float(row['probability']), int(row['stopped'])))
    names = sorted(by_subject)
    groups, labels, probabilities, seconds = [], [], [], []
    policies = ('full', 'first', 'stable_stop', 'confidence_only', 'first_or_full')
    for sid in names:
        item = by_subject[sid]
        cp = sorted(item['checkpoints'])
        times = np.array([x[0] for x in cp])
        p = np.array([x[1] for x in cp])
        stopped = np.array([x[2] for x in cp])
        if len(times) != len(results['steps']) or not np.array_equal(times, 4 * np.array(results['steps'])):
            raise ValueError(f'Incomplete or duplicate checkpoints for {sid}')
        if np.sum(stopped) != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError(f'Invalid probabilities or stopping flag for {sid}')
        tau = thresholds[fold_by_group[item['group']]]
        eligible = np.flatnonzero(np.maximum(p, 1-p) >= tau)
        idx = dict(full=len(cp)-1, first=0, stable_stop=int(np.flatnonzero(stopped)[0]),
                   confidence_only=int(eligible[0]) if len(eligible) else len(cp)-1,
                   first_or_full=0 if 0 in eligible else len(cp)-1)
        groups.append(item['group'])
        labels.append(item['label'])
        probabilities.append([p[idx[policy]] for policy in policies])
        seconds.append([times[idx[policy]] for policy in policies])
    return names, np.asarray(groups), np.asarray(labels), np.asarray(probabilities), np.asarray(seconds), policies


def score(y, p, metric):
    if len(np.unique(y)) != 2:
        return float('nan')
    if metric == 'auc':
        return float(roc_auc_score(y, p))
    return float(balanced_accuracy_score(y, p >= .5))


def percentile(values):
    return np.quantile(values, [.025, .975]).tolist() if values else None


def audit(folder, repeats=2000, seed=900):
    names, groups, y, p, sec, policies = load_run(folder)
    unique = np.unique(groups)
    positions = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        indices = np.concatenate([positions[group] for group in rng.choice(unique, len(unique), replace=True)])
        if len(np.unique(y[indices])) == 2:
            draws.append(indices)
    out = {'subjects': len(names), 'groups': len(unique), 'bootstrap_draws': len(draws),
           'interval': '95% percentile bootstrap over held-out subject groups; descriptive',
           'first_or_full': 'At 8 s accept if confidence exceeds the fold-specific stable-policy threshold; otherwise use 48 s. Retrospective comparator, not independently tuned.'}
    for j, name in enumerate(policies):
        out[name] = {'balanced_accuracy': score(y, p[:, j], 'ba'), 'auc': score(y, p[:, j], 'auc'),
                     'mean_seconds': float(sec[:, j].mean()), 'early_fraction': float(np.mean(sec[:, j] < sec[:, 0]))}
        for metric in ('ba', 'auc'):
            out[name][metric + '_ci95'] = percentile([score(y[ix], p[ix, j], metric) for ix in draws])
        out[name]['seconds_ci95'] = percentile([float(sec[ix, j].mean()) for ix in draws])
    out['paired_differences'] = {}
    for a, b in [('stable_stop', 'full'), ('stable_stop', 'first'), ('stable_stop', 'confidence_only'),
                 ('stable_stop', 'first_or_full'), ('first', 'full')]:
        ia, ib = policies.index(a), policies.index(b)
        key = a + '_minus_' + b
        out['paired_differences'][key] = {}
        for metric in ('ba', 'auc'):
            value = score(y, p[:, ia], metric)-score(y, p[:, ib], metric)
            boot = [score(y[ix], p[ix, ia], metric)-score(y[ix], p[ix, ib], metric) for ix in draws]
            out['paired_differences'][key][metric] = {'difference': value, 'ci95': percentile(boot)}
        duration = sec[:, ia] - sec[:, ib]
        out['paired_differences'][key]['mean_seconds'] = {'difference': float(duration.mean()),
                                                             'ci95': percentile([float(duration[ix].mean()) for ix in draws])}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Directory containing predictions.csv, results.json and splits.json')
    parser.add_argument('--repeats', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=900)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    result = audit(args.run, args.repeats, args.seed)
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.write_text(payload, encoding='utf-8')
    else:
        print(payload, end='')


if __name__ == '__main__':
    main()
