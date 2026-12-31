"""CPU reconstruction on archived scores. Run python -m src.acl_validation.geometry.

Layer zero is the embedding. PCA is never refitted. Partial-support curves are
preserved for historical comparisons only. Require min_count >= 1 for the
six-band outcome and min_count_no3 >= 1 for outer-only comparisons.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, spearmanr, t

from src.beta_fine import fit_continuous

G = (1, 2, 4, 5, 7, 8)
OUTER = (1, 2, 7, 8)
SEEDS = (45, 46, 47)
OUT = Path('results/acl_validation/geometry')
NA = float('nan')


def middle(depth):
    return range(round(5 * depth / 16), round(11 * depth / 16) + 1)


def curve(x, b):
    return np.expm1(b*x)/b if b else x


def fit(x, y):
    """Variable projection with explicit log limit and intercept."""
    keys = ('beta', 'log_beta', 'slope', 'r2', 'bound_distance')
    if len(x) < 3 or not np.all(np.isfinite(y)) or not np.ptp(y) or not np.ptp(x):
        return dict.fromkeys(keys, NA) | {'converged': False}
    yc = y-y.mean()

    def regression(b):
        z = curve(x, b)
        z -= z.mean()
        slope = (z @ yc)/(z @ z)
        residual = yc-z*slope
        return residual @ residual, slope

    result = minimize_scalar(lambda b: regression(b)[0], bounds=(-6, 6), method='bounded')
    # A single bounded search assumes a unimodal loss. Check competing basins
    # and endpoints, retaining the legacy solution within numerical tolerance.
    grid = np.linspace(-6., 6., 61)
    z = np.expm1(grid[:, None]*x)
    z[len(grid)//2] = x
    z -= z.mean(axis=1, keepdims=True)
    gain = np.einsum("ij,j->i", z, yc)**2 / np.einsum("ij,ij->i", z, z)
    peaks = np.flatnonzero((gain[1:-1] > gain[:-2]) & (gain[1:-1] >= gain[2:]))+1
    for i in peaks:
        if abs(grid[i]-result.x) > .2:
            candidate = minimize_scalar(lambda b: regression(b)[0],
                bounds=(grid[i-1], grid[i+1]), method="bounded")
            if candidate.fun < result.fun:
                result = candidate
    b = result.x
    for edge in (-6., 6.):
        if abs(edge-b) > 1e-5 and regression(edge)[0] < regression(b)[0]:
            b = edge
    sse, slope = regression(b)
    return dict(beta=np.exp(b), log_beta=b, slope=slope, r2=1-sse/(yc @ yc),
                bound_distance=6-abs(b), converged=result.success)


def position(m, centered=False):
    low, high = (m[:2].mean(0), m[-2:].mean(0)) if centered else (m[0], m[-1])
    direction = high-low
    norm = np.dot(direction, direction)
    return np.dot(m[2:4].mean(0)-low, direction)/norm if norm else NA


def profile(x, g, scores, verify=False):
    """Scores are stored in all-band PCA coordinates. Calibration uses observed x."""
    y = scores[:, 0]
    if (x-x.mean()) @ y < 0:
        y = -y
    keep, outer = np.isin(g, G), np.isin(g, OUTER)
    row = fit(x[keep], y[keep])
    no3 = fit(x[outer], y[outer])
    row.update({k+'_no3': v for k, v in no3.items()})
    if verify:
        ref, _ = fit_continuous(x[keep], y[keep])
        row['original_beta'] = ref
        row['log_error'] = abs(row['log_beta'] - np.log(ref))
    masks = [g == k for k in G]
    pred = curve(x, no3['log_beta'])
    m = np.array([y[k].mean() if k.any() else NA for k in masks])
    smooth = np.array([pred[k].mean() if k.any() else NA for k in masks])
    row.update(span=m[-1]-m[0], p3=position(m), p3_centered=position(m, True),
               excess=position(m)-position(smooth),
               rho=spearmanr(x, y).statistic if np.ptp(y) else NA)
    for i, mask in zip(G, masks):
        row[f'm{i}'] = y[mask].mean() if mask.any() else NA
        row[f'sd{i}'] = y[mask].std() if mask.any() else NA
    row.update({f'gap{i}_{j}': d for i, j, d in zip(G, G[1:], np.diff(m))})
    row.update(pc5=NA, pc5_centered=NA, pc5_ratio=NA)
    if scores.shape[1] >= 5 and all(k.any() for k in masks):
        centroids = np.array([scores[k, :5].mean(0) for k in masks])
        q = centroids[2:4].mean(0)
        a, b = np.linalg.norm(centroids[[0,-1]]-q, axis=1)
        row.update(pc5=position(centroids), pc5_centered=position(centroids, True),
                   pc5_ratio=a/(a+b) if a+b else NA)
    return row


def measure(path, layers=None, *, coverage=None, fixed=False, verify=False):
    """Flat estimate, optional per-layer and per-band diagnostics."""
    path = Path(path)
    sidecar = path.with_suffix('.json')
    stats = json.loads(sidecar.read_text()).get('filter', {}) if coverage is not None and sidecar.exists() else {}
    rows, counts = [], []
    maximum = 0
    with np.load(path, allow_pickle=False) as d:
        prefix = 'fine_' if 'fine_seed45_targets' in d else ''
        for seed in SEEDS:
            key = f'{prefix}seed{seed}_'
            n, g, raw = (d[key+k] for k in ('targets','groups','pc_scores'))
            depth = len(raw)-1
            if raw.shape[1] != len(g) or len(n) != len(g) or np.any(n <= 0) or not np.isfinite(raw).all():
                raise ValueError(f'Bad data {path} seed {seed}')
            maximum = max(maximum, n.max())
            x = np.log10(n.astype(float))-1
            counts.append(np.bincount(g, minlength=10))
            if coverage is not None:
                for i in range(10):
                    f = stats.get(str(seed), {}).get(str(i), {})
                    coverage.append(dict(path=str(path), seed=seed, group=i, count=counts[-1][i],
                                         distinct=len(np.unique(n[g==i])), tried=f.get('tried'),
                                         failed_slots=f.get('failed_slots')))
            evr = d.get(key+'pc_evr')
            for l in range(5,12) if fixed else middle(depth):
                r = profile(x, g, raw[l].astype(float), verify)
                r.update(path=str(path), seed=seed, layer=l, depth=depth, dtype=str(raw.dtype),
                         variance=evr[l,0] if evr is not None else NA)
                rows.append(r)
    if layers is not None:
        layers.extend(rows)
    counts = np.array(counts)
    def grid(key):
        return np.array([r[key] for r in rows]).reshape(len(SEEDS), -1)
    metrics = ('beta', 'p3', 'beta_no3', 'excess', 'p3_centered', 'pc5', 'pc5_centered', 'pc5_ratio')
    out = {k: np.median(grid(k).mean(1)) for k in metrics}
    out.update(beta_median=np.median(np.median(grid('beta'), axis=1)),
               beta_geometric=np.median(np.exp(grid('log_beta').mean(1))),
               min_count=counts[:,G].min(), min_count_no3=counts[:,OUTER].min(),
               bounds=(grid('bound_distance') < .01).sum(),
               bounds_no3=(grid('bound_distance_no3') < .01).sum(),
               min_span=np.abs(grid('span')).min(), max_target=maximum,
               failed=(~grid('converged')).sum(), failed_no3=(~grid('converged_no3')).sum())
    return out


def write(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / (name+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def cross_family(record):
    root = Path('aaai_stage/results_rebuttal')
    paths = [p for stage in ('paper', 'k2') for p in (root/stage/'fine').glob('*/arrays.npz')]
    lookup = {json.loads(p.with_name('filtered.json').read_text())['model']: p for p in paths}
    with open('aaai_stage/results_aaai/data/alpha_beta_model_selection.csv') as f:
        rows = [r | record(lookup[r['model_name']]) for r in csv.DictReader(f)]
    assert len(rows) == len(paths) == len(lookup) == 22
    write('cross_family', rows)
    summary = []
    for flag in ('included', 'training_stage_pass', 'all'):
        chosen = [r for r in rows if flag=='all' or r[flag]=='True']
        datasets = sorted({r['dataset'] for r in chosen})
        for metric in ('beta', 'beta_median', 'beta_geometric'):
            for skip in [None, *datasets]:
                a, b = np.array([np.mean([[float(r['alpha']),r[metric]] for r in chosen
                                         if r['dataset']==d], axis=0)
                                 for d in datasets if d != skip]).T
                summary.append(dict(subset=flag, metric=metric, dropped=skip, n=len(a),
                                    pearson=np.corrcoef(a,b)[0,1], spearman=spearmanr(a,b).statistic))
    write('corpus_summary', summary)


def paired(record):
    models, pairs, summary = [], [], []
    for mode, folder in [('filtered','a1'), ('unfiltered','c/eqnf')]:
        root = Path('results/e18')/folder
        paths = sorted(root.glob('dolma1_7__*.npz'))
        assert len(paths)==15
        for p in paths:
            a, b = p, p.with_name(p.name.replace('1_7__','1_7-no-code__'))
            left, right = record(a),record(b)
            if mode=='unfiltered':
                with np.load(a) as da, np.load(b) as db:
                    for s in SEEDS:
                        for field in ('targets','groups'):
                            k = f'seed{s}_{field}'
                            np.testing.assert_array_equal(da[k], db[k])
            for v, src in [(left,a),(right,b)]:
                models.append(dict(mode=mode,model=src.stem,**v))
            row = dict(mode=mode,pair=p.stem,min_count=min(left['min_count'],right['min_count']),
                       min_count_no3=min(left['min_count_no3'],right['min_count_no3']))
            for field in ('beta','p3','beta_no3','fixed_p3','fixed_beta_no3'):
                row.update({field+'_code':left[field],field+'_nocode':right[field],
                            field:left[field]-right[field]})
            pairs.append(row)
    write('matched_models', models)
    write('pairs', pairs)
    for mode in ('filtered','unfiltered'):
        for metric in ('beta','p3','beta_no3','fixed_p3','fixed_beta_no3'):
            for threshold in (0,1,100):
                for rule in ('own','intersection','six'):
                    if rule=='six' and 'no3' not in metric:
                        continue
                    support = 'min_count_no3' if 'no3' in metric and rule!='six' else 'min_count'
                    eligible = [r for r in pairs if r[support]>=threshold and np.isfinite(r[metric])]
                    ids = [r['pair'] for r in eligible]
                    sample = [r for r in eligible if r['mode']==mode and
                              (rule!='intersection' or ids.count(r['pair'])==2)]
                    x = np.array([r[metric] for r in sample])
                    wins, n = int((x>0).sum()), int((x!=0).sum())
                    lo,hi = t.interval(.95,len(x)-1,loc=x.mean(),scale=x.std(ddof=1)/np.sqrt(len(x)))
                    summary.append(dict(mode=mode,metric=metric,threshold=threshold,rule=rule,
                                        valid=len(x),positive=wins,negative=n-wins,ties=len(x)-n,
                                        missing=15-len(x),mean=x.mean(),median=np.median(x),
                                        lo=lo,hi=hi,two_sided=binomtest(wins,n).pvalue if n else NA,
                                        omitted='|'.join(sorted(set(r['pair'] for r in pairs)-
                                                                  set(r['pair'] for r in sample)))))
    write('paired_summary', summary)


def main():
    layers, coverage = [], []
    def record(path):
        m=measure(path,layers,coverage=coverage,verify=True)
        return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**m)

    refs=json.loads(Path('results/e20/recipes.json').read_text())
    assert len(refs)==25
    recipes=[]
    for fmt in ('eqcsp','eq','prose'):
        root=Path('results/beta_fine/step69369-seed-default' if fmt=='eq' else 'results/e20/recipes/'+fmt)
        for name in sorted(refs):
            r=record(root/(name+'.npz'))
            err=abs(r['beta']-refs[name][fmt])
            assert err<1e-7, (name,fmt,err)
            recipes.append(dict(recipe=name,format=fmt,absolute_error=err,**r))
    write('recipes',recipes)
    cross_family(record)

    def historical(path):
        m=record(path)
        old=measure(path,fixed=True)
        return m | dict(fixed_p3=old['p3'],fixed_beta_no3=old['beta_no3'])
    paired(historical)
    write('layers',layers)
    write('counts',coverage)
    print('archives',len(coverage)//30,'layers',len(layers),'max log beta discrepancy',
          max(r['log_error'] for r in layers))


if __name__ == '__main__':
    main()
