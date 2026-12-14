"""Estimate a constant link-budget offset and evaluate held-out measurements."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean


def evaluate(report, measurements):
    predicted = {(l['tx'], l['rx']): l['rx_dbm'] for l in report['links']}
    errors = {'fit': {}, 'test': {}}
    for row in measurements:
        key = (row['tx'], row['rx'])
        split = row['split']
        if key not in predicted or predicted[key] is None:
            raise ValueError(f'Unknown or unserved link {key}')
        if key in errors['test'] or key in errors['fit']:
            raise ValueError(f'Duplicate link {key}. Average repeated measurements first.')
        value = float(row['rx_dbm'])
        if not math.isfinite(value) or split not in errors:
            raise ValueError(f'Invalid row {row}')
        errors[split][key] = value - predicted[key]
    if not all(errors.values()):
        raise ValueError('Need disjoint fit and test links')
    offset = fmean(errors['fit'].values())
    def stats(bias):
        residuals = [v-bias for v in errors['test'].values()]
        return dict(mae_db=fmean(map(abs, residuals)),
                    rmse_db=math.sqrt(fmean(v*v for v in residuals)))
    return dict(offset_db=offset, n_fit=len(errors['fit']), n_test=len(errors['test']),
                before=stats(0), after=stats(offset))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('measurements', type=Path)
    args = parser.parse_args()
    with args.measurements.open(encoding='utf-8-sig', newline='') as stream:
        print(json.dumps(evaluate(json.loads(args.result.read_text(encoding='utf8')),
                                  csv.DictReader(stream)), indent=2))
