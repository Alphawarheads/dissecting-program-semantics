"""Recalculate paper-level summaries from the frozen tables using Python 3."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import csv

ROOT = Path(__file__).resolve().parents[1] / 'tables'


def read(name):
    with (ROOT / (name + '.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def report(label, data, key, flag):
    values = [float(row[key]) for row in data]
    supported = sum(row[flag] == 'True' for row in data)
    print(f'{label:27} n={len(data):4}  median={100*median(values):+.3f} pp  supported={supported}')


def main():
    rows = read('E1_by_problem')
    assert len({(r['model'], r['language'], r['id']) for r in rows}) == len(rows) == 5320
    assert sum(int(r['predictions']) for r in rows) == 532000
    groups = defaultdict(list)
    for r in rows:
        assert int(r['passed']) + int(r['failed']) == 100
        if r['retained'] == 'True' and r['eligible_row'] == 'True':
            groups[r['model'], r['language']].append(float(r['delta']))
    assert len(groups) == 21
    gain = median(sum(a) / len(a) for a in groups.values())
    delta = [d for a in groups.values() for d in a]
    print(f'E1 same-ID gain across 21 rows {100*gain:.3f} pp, {sum(d>0 for d in delta)}/{len(delta)} positive instances')
    assert len(delta) == 1202 and sum(d > 0 for d in delta) == 1076
    outcomes = [r for r in read('E1_outcomes') if int(r['questions']) >= 20]
    assert sum(float(r['correct_minus_error']) > 0 for r in outcomes) == 20
    assert sum(r['assessment'] == 'correct_higher' for r in outcomes) == 12
    report('E1 outcome separation', outcomes, 'within_outcome_minus_mixed', 'supported_separation')
    report('E2.1 CC minus EE', [r for r in read('E21_across_IDs') if int(r['n']) >= 20], 'gap', 'support_gap')
    for name in ['E22_cross_language', 'E23_category']:
        group = [r for r in read(name) if int(r['n']) >= 20 and r.get('eligible','True') == 'True']
        for pair in ('CC', 'EE', 'CE'):
            report(name+' '+pair, group, 'delta_'+pair, 'support_'+pair)
    native = read('E24_native')
    assert len(native) == 1064 and sum(r['native'] == 'True' for r in native) == 877
    for policy in ['correct', 'normalized_correct']:
        tasks = [r for r in read('E24_contrasts') if r['policy'] == policy]
        assert len(tasks) == 1400
        report('E2.4 '+policy, [r for r in tasks if r['eligible'] == 'True'], 'delta', 'support')
    wording = read('E25_interim')
    for model in sorted(set(r['model'] for r in wording)):
        group = [r for r in wording if r['model']==model and r['cohort']=='common4' and int(r['n']) >= 20]
        for pair in ('CC', 'EE', 'CE'):
            report('E2.5 '+model+' '+pair, [r for r in group if r['outcome']==pair], 'problem', 'support')


if __name__ == '__main__':
    main()
