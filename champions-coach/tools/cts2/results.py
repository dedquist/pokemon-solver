"""Read sealed local data, validate matched trials and analyse independent rollout results."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics as stat
import sys
import os
import time

ROOT = Path(__file__).resolve().parents[2] / 'runs' / 'cts2'


def read(path):
    return json.loads(path.read_bytes())


def commit_file(tmp, path):
    """Atomic replacement even when a short-lived Windows reader still has a handle."""
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt==9:raise
            time.sleep(min(.25,.005*2**attempt))


def save(path, data):
    tmp = path.with_name(f'{path.name}.{os.getpid()}.{time.time_ns()}.tmp')
    try:
        with tmp.open('x', encoding='utf8') as f:
            json.dump(data, f, allow_nan=False, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        commit_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verified(path, sha):
    if digest(path) != sha:
        raise ValueError(f'Checksum failed: {path}')
    return read(path)


def rows(run):
    meta = read(run / 'complete.json')
    config = verified(run / 'manifest.json', meta['manifest'])
    schedule = ROOT / config['plan']
    pilot = config['split'] == 'pilot'
    split = config['split']
    if config.get('individualSeal') or (pilot and config['seal']==digest(schedule/'pilot.json')):
        index=config['seal']
        if (schedule/'schedule-index.json').exists() and read(schedule/'schedule-index.json')['splits'][split]['hash'] != index:
            raise ValueError('Split differs from campaign seal')
    else:
        index=verified(schedule / 'schedule-index.json', config['seal'])['splits'][split]['hash']
    plan = [(p['id'], p['seed']) for p in verified(schedule / (split+'.json'), index)]
    seen = set()
    attempted = 0
    for part in meta['parts']:
        batch = verified(run / 'parts' / part['file'], part['hash'])
        if batch['offset'] != attempted:
            raise ValueError('Gap or overlap between saved blocks')
        for record in batch['rows']:
            if (record['id'], record['seed']) != plan[attempted] or record['split'] != split:
                raise ValueError('Wrong source identity')
            attempted += 1
            if 'row' not in record:
                continue
            r = record['row']
            ids = r['indices']
            if (len(set(ids)) != len(ids) or set(ids) != set(r['control'] + r['expanded'])
                    or not all(0 <= i < len(r['menu']) for i in ids) or r['selected'] != ids[0]
                    or len(r['control']) != len(r['expanded']) or len(ids) < 2
                    or not math.isfinite(r['logProbability']) or r['logProbability'] > 0
                    or r['y'] not in (0, .5, 1) or not 0 <= r['baseline'] <= 1):
                raise ValueError('Invalid policy row')
            used = set()
            for group in ('fit', 'audit'):
                if group == 'audit' and group not in r and not pilot:
                    continue
                trials = r[group]
                seeds = trials['seeds']
                if len(seeds) < 2 or len(set(seeds)) != len(seeds) or used.intersection(seeds):
                    raise ValueError('Missing or reused seeds')
                used.update(seeds)
                if (len(trials['results']) != len(ids)
                        or any(len(m) != len(seeds) or any(len(v) != len(r['replies'])
                               or any(x not in ((0, .5, 1) if group == 'fit' else (0, .5, 1, None)) for x in v)
                               for v in m) for m in trials['results'])):
                    raise ValueError('Unmatched branches')
            if record['seed'] in seen:
                raise ValueError('Duplicate game')
            seen.add(record['seed'])
            yield record, r
    if len(seen) != meta['done'] or len(seen) != config['count'] or attempted != meta['attempted']:
        raise ValueError('Incomplete run')


def interval(values, seed=81163, draws=5000, alpha=.05):
    if not values:
        return {'n': 0, 'score': None, 'ci': None}
    n = len(values)
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(values, k=n))/n for _ in range(draws))
    return dict(n=n, score=stat.fmean(values),
                ci=[samples[int(draws*alpha/2)], samples[math.ceil(draws*(1-alpha/2))-1]])


def means(row, group):
    return {i: stat.fmean(stat.fmean(v) for v in m)
            for i, m in zip(row['indices'], row[group]['results'])}


def switch(cmd):
    return any(slot.startswith('switch ') for slot in cmd.split(', '))


def preferences(row, arm, group='fit'):
    """One independent unit per seed. The three fixed replies are strata."""
    import itertools
    scores = dict(zip(row['indices'], row[group]['results']))
    pairs = []
    for i, j in itertools.combinations(row[arm], 2):
        gaps = [stat.fmean(a)-stat.fmean(b) for a, b in zip(scores[i], scores[j])]
        m = stat.fmean(gaps)
        se = stat.stdev(gaps)/math.sqrt(len(gaps))
        if abs(m) > max(.05, se):
            pairs.append((i if m > 0 else j, j if m > 0 else i, min(1., abs(m)-se)))
    return pairs


def full_audit(row):
    return 'audit' in row and all(None not in v for m in row['audit']['results'] for v in m)


def analyse(run):
    counts, stages, turns, sources, diversity = (Counter() for _ in range(5))
    delta, switch_delta, predicted_switch_gain, retained, choice_gain = [], [], [], [], []
    for record, r in rows(run):
        stages[r['stage']] += 1
        turns[r['turn']] += 1
        sources[record['source'] + '/' + r['stage']] += 1
        diversity[len(set(x['protocol'] for x in r['replies']))] += 1
        counts['examples'] += 1
        counts['changed'] += r['changed'] >= 0
        counts['menu'] += len(r['menu'])
        counts['simulated'] += len(r['indices'])
        counts['legalSwitch'] += r['stage'] != 'replacement' and any(map(switch,r['menu']))
        for arm in ('control','expanded'):
            counts[arm+'Usable'] += bool(preferences(r,arm))
            counts[arm+'Switch'] += r['stage'] != 'replacement' and any(switch(r['menu'][i]) for i in r[arm])
        if not full_audit(r):
            counts['incompleteAudit' if 'audit' in r else 'noAudit'] += 1
            continue
        fit, test = means(r, 'fit'), means(r, 'audit')
        best = {k:max(r[k], key=fit.get) for k in ('control','expanded')}
        counts['differentWinner'] += best['control'] != best['expanded']
        delta.append(test[best['expanded']]-test[best['control']])
        choice_gain.append(test[best['expanded']]-test[r['selected']])
        pairs=preferences(r,'expanded')
        if pairs:
            retained.append(stat.fmean(test[i]-test[j] for i,j,w in pairs))
            for i,j,w in pairs:
                counts['retained' if test[i]>test[j] else 'reversed' if test[i]<test[j] else 'tie'] += 1
        if r['stage']=='replacement':
            continue
        swaps=[i for i in r['expanded'] if switch(r['menu'][i])]
        stay=[i for i in r['expanded'] if i not in swaps]
        if swaps and stay:
            i,j=max(swaps,key=fit.get),max(stay,key=fit.get)
            diff=test[i]-test[j]
            switch_delta.append(diff)
            counts['swapBetter' if diff>0 else 'swapWorse' if diff<0 else 'swapTie']+=1
            if fit[i]>fit[j]:
                predicted_switch_gain.append(diff)
                counts['swapConfirmed' if diff>0 else 'swapReversed' if diff<0 else 'swapEqual']+=1
    result = dict(counts=counts, stages=stages, turns=turns, sources=sources, uniqueReplies=diversity,
                  independentExpandedMinusControl=interval(delta), independentExpandedMinusPlayed=interval(choice_gain),
                  independentSwitchMinusStay=interval(switch_delta), whenSwitchPreferred=interval(predicted_switch_gain),
                  independentPreferredMinusRejected=interval(retained),unit='source game',bootstrap=5000,
                  source=digest(run/'complete.json'))
    save(run/'diagnostics.json',result)
    return result


if __name__ == '__main__':
    print(json.dumps(analyse(ROOT/sys.argv[1]), indent=2))
