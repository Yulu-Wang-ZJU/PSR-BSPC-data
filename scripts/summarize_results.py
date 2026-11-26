"""Recompute aggregates from released record scores; no training or forecasts."""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def mean(rows, field):
    return math.fsum(float(row[field]) for row in rows) / len(rows)


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f'Aggregate mismatch: {a} versus {b}')


def summarize():
    sources = read_json(ROOT / 'metadata/source_files.json')
    for item in sources:
        path = ROOT / item['published']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Source integrity mismatch: {item["published"]}')
    with (ROOT / 'results/main_record_scores.csv').open(newline='') as f:
        records = list(csv.DictReader(f))
    groups = collections.defaultdict(list)
    identities = set()
    for row in records:
        key = row['dataset'], row['method']
        identity = (*key, row['record_id'])
        if identity in identities:
            raise ValueError(f'Duplicate record score: {identity}')
        identities.add(identity)
        groups[key].append(row)
    membership = read_json(ROOT / 'protocol/dataset_membership.json')
    tables = {}
    for (dataset, method), rows in groups.items():
        if {r['record_id'] for r in rows} != set(membership[dataset]['ids']):
            raise ValueError(f'Membership mismatch: {dataset}/{method}')
        tables.setdefault(dataset, {})[method] = dict(
            records=len(rows), NMSE=mean(rows, 'NMSE'), NMAE=mean(rows, 'NMAE'))
    with (ROOT / 'results/main_fold_scores.csv').open(newline='') as f:
        folds = list(csv.DictReader(f))
    for fold in folds:
        rows = [r for r in groups[fold['dataset'], fold['method']]
                if r['fold'] == fold['fold']]
        if len(rows) != int(fold['records']):
            raise ValueError('Fold record count mismatch')
        for metric in ['NMSE', 'NMAE']:
            close(mean(rows, metric), float(fold[metric]))
    stats = read_json(ROOT / 'results/main_statistics_eight_comparators.json')
    for row in stats['comparisons']:
        d, m, metric = row['domain'], row['comparator'], row['metric']
        close(tables[d]['PSR'][metric], row['PSR_mean'])
        close(tables[d][m][metric], row['baseline_mean'])
        close(tables[d][m][metric] - tables[d]['PSR'][metric], row['mean_delta'])
    comparisons = {}
    for d, methods in tables.items():
        best = min((m for m in methods if m != 'PSR'), key=lambda m: methods[m]['NMSE'])
        comparisons[d] = dict(baseline=best,
            NMSE_reduction_percent=100 * (1 - methods['PSR']['NMSE'] / methods[best]['NMSE']))
    with (ROOT / 'results/paired_record_scores.csv').open(newline='') as f:
        paired = list(csv.DictReader(f))
    paired_saved = read_json(ROOT / 'results/paired_dam_summary.json')['datasets']
    paired_summary = {}
    for d in tables:
        rows = [r for r in paired if r['dataset'] == d]
        if len(rows) != paired_saved[d]['records']:
            raise ValueError('Paired count mismatch')
        paired_summary[d] = {'records': len(rows)}
        for metric in ['NMSE', 'NMAE']:
            without, with_dam = mean(rows, 'without_DAM_' + metric), mean(rows, 'PSR_' + metric)
            close(without, paired_saved[d][metric]['without_DAM'])
            close(with_dam, paired_saved[d][metric]['with_DAM'])
            paired_summary[d][metric] = dict(without_DAM=without, with_DAM=with_dam,
                                           reduction_percent=100 * (1 - with_dam / without))
    configs = read_json(ROOT / 'configs/selected_training_configurations.json')
    if len(configs) != 135 or len({(r['dataset'], r['fold'], r['method']) for r in configs}) != 135:
        raise ValueError('Expected 135 distinct selected fits')
    supplementary = read_json(ROOT / 'results/additional_saved_summaries.json')
    for d in tables:
        for metric in ['NMSE', 'NMAE']:
            close(supplementary['component_summary'][d]['full'][metric], tables[d]['PSR'][metric])
    return dict(main=tables, strongest_NMSE_comparisons=comparisons,
                historical_DAM=paired_summary,
                additional_saved_summaries={k: v for k, v in supplementary.items()
                                            if k.endswith('_summary')},
                checks=dict(source_files=len(sources), fold_rows=len(folds),
                            paired_comparisons=len(stats['comparisons']), selected_fits=len(configs),
                            membership_and_aggregates='passed'),
                scope='Aggregated from saved record scores; no forecast regeneration.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/result_summary.json')
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(checks=result['checks'], comparisons=result['strongest_NMSE_comparisons']), indent=2))
