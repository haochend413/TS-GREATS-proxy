#!/usr/bin/env python3
"""Rebuild the paper's result tables and figures from saved runs.

    python paper/tools/build_results.py            # from the repository root

Final-epoch test MSE, seed 0, 7x7 grid. --base holds random selection and the
offline proxies, --online holds GREATS and OPUS. A model whose online runs are
incomplete is printed as pending and left out of every pooled number, so after
the next sync rerunning this fills it in. The numbers quoted in the prose are
printed to stdout; they are not substituted into paper.tex.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
MODELS = {'cats': 'CATS', 'dlinear': 'DLinear', 'lsinet': 'LSINet', 'semixer': 'SEMixer',
          'timexer': 'TimeXer', 'mlf': 'MLF', 'pdf': 'PDF'}
TRAIN = {'ETTh1:OT:0:8': 'ETTh1 OT', 'monash_oikolab_weather:T6:0:8': 'Weather T6',
         'PSM-data:feature_0:0:8': 'PSM f0', 'electricity:187:0:8': 'Electricity 187',
         'PSM-data:feature_2:0:8': 'PSM f2', 'PSM-data:feature_1:0:8': 'PSM f1',
         'exchange_rate:5:0:8': 'Exchange 5'}
GUIDE = {'monash_oikolab_weather:T2:8:9': 'Weather T2', 'traffic:790:8:9': 'Traffic 790',
         'PSM-data:feature_0:8:9': 'PSM f0', 'electricity:187:8:9': 'Electricity 187',
         'monash_wind_farms:T11:8:9': 'Wind T11', 'SWaT:FIT504:8:9': 'FIT504',
         'SWaT:LIT301:8:9': 'LIT301'}
FAR, N = 'SWaT:LIT301:8:9', 49
ONLINE = {'greats': 'GREATS', 'opus': 'OPUS'}
PROXY = {'mmd_val': 'MMD-Val', 'wasserstein_val': 'Wasserstein-Val'}
COLOR = {'mmd_val': 'plotmmdval', 'wasserstein_val': 'plotwval'}
PENDING = r'\pending'


# ---------- data ----------
def load(base, online):
    (cache,) = (base/'_sweep').glob('matrix_distances_*.json')
    gap = {(d['role'], d['selector']): d['scores'] for d in json.loads(cache.read_text())['distances']}
    name = lambda s: ':'.join(map(str, s))
    rows, subset = [], {}
    for path in sorted(base.glob('*/*/results_last.json')):
        doc = json.loads(path.read_text())
        (train,), guide = doc['source_fingerprint']['train'], name(doc['source_fingerprint']['val'])
        train, model = name(train), path.parent.name
        if model not in MODELS or train not in TRAIN or guide not in GUIDE:
            continue
        runs = [r for r in doc['runs'] if r['arm'] in ('random', *PROXY)]
        new = online/path.relative_to(base)
        if new.exists():
            runs += [r for r in json.loads(new.read_text())['runs'] if r['arm'] in ONLINE]
        runs = [r for r in runs if r['seed'] == 0]
        row = {'model': model, 'train': train, 'guide': guide,
               'mse': {r['arm']: r['summary']['last_test_mse'] for r in runs},
               'secs': {r['arm']: r['train_secs'] for r in runs},
               'gap': {'train': gap['train', train], 'guide': gap['val', guide]}}
        assert all(math.isfinite(v) and v > 0 for v in row['mse'].values()), path
        rows.append(row)
        stored = json.loads((path.parents[1]/'subsets.json').read_text())['subsets']
        subset[train, guide] = {p: stored[p]['seconds'] for p in PROXY}
    assert len(rows) == N*len(MODELS) and len(subset) == N, (len(rows), len(subset))
    return rows, subset


def H(row, arm):
    return row['mse']['random'] - row['mse'][arm]


def B(row, arm):
    return 100*H(row, arm)/row['mse']['random']


def rho(rows, a, b):
    return float(spearmanr([H(r, a) for r in rows], [H(r, b) for r in rows]).statistic)


def sign(rows, a, b):
    return 100*float(np.mean([np.sign(H(r, a)) == np.sign(H(r, b)) for r in rows]))


# ---------- tables ----------
def table(out, spec, columns, body):
    """body: list of rows of ready-to-print strings; None gives a midrule."""
    lines = [rf'\begin{{tabular}}{{{spec}}}', r'\toprule', *columns, r'\midrule']
    lines += [r'\midrule' if r is None else ' & '.join(r) + r' \\' for r in body]
    out.write_text('\n'.join(lines + [r'\bottomrule', r'\end{tabular}']) + '\n')


def tables(rows, done, by, subset, out):
    f3, pct = (lambda v: f'${v:.3f}$'), (lambda v: f'${v:+.2f}$')
    pool = 'All models' if len(by) == len(MODELS) else 'Finished models'

    def cells(m, fn, width):
        return fn(by[m]) if m in by else [PENDING]*width

    agree = lambda R: [f3(rho(R, p, a)) for a in ONLINE for p in PROXY]
    head = [r' & \multicolumn{2}{c}{GREATS} & \multicolumn{2}{c}{OPUS} \\',
            r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
            r'Model & MMD & $W_2$ & MMD & $W_2$ \\']
    table(out/'agreement_by_model.tex', 'lrrrr', head,
          [[MODELS[m], *cells(m, agree, 4)] for m in MODELS] + [None, [pool, *agree(done)]])

    near = lambda R: [r for r in R if r['guide'] != FAR]
    sens = lambda R: [f3(rho(S, p, a)) for a in ONLINE for p in PROXY for S in (R, near(R))]
    table(out/'sensitivity.tex', 'l' + 'r'*8, [
        r' & \multicolumn{4}{c}{GREATS} & \multicolumn{4}{c}{OPUS} \\',
        r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
        r' & \multicolumn{2}{c}{MMD-Val} & \multicolumn{2}{c}{Wasserstein-Val}'
        r' & \multicolumn{2}{c}{MMD-Val} & \multicolumn{2}{c}{Wasserstein-Val} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
        'Model' + r' & All & No LIT301'*4 + r' \\'],
        [[MODELS[m], *cells(m, sens, 8)] for m in MODELS] + [None, [pool, *sens(done)]])

    def gains(m, R):
        on = [pct(np.mean([B(r, a) for r in R])) if m in by else PENDING for a in ONLINE]
        off = [pct(np.mean([B(r, p) for r in R])) for p in PROXY]
        s = [' / '.join(f'{sign(R, p, a):.1f}' for p in PROXY) if m in by else PENDING for a in ONLINE]
        return on + off + s
    table(out/'gains_and_signs.tex', 'lrrrrrr', [
        r' & \multicolumn{4}{c}{Mean relative benefit (\%)} & \multicolumn{2}{c}{Sign agreement (MMD / $W_2$, \%)} \\',
        r'\cmidrule(lr){2-5}\cmidrule(lr){6-7}',
        r'Model & GREATS & OPUS & MMD-Val & Wasserstein-Val & with GREATS & with OPUS \\'],
        [[MODELS[m], *gains(m, [r for r in rows if r['model'] == m])] for m in MODELS]
        + [None, [pool, *gains(next(iter(by)), done)]])

    lines = []
    for role, label, arm, R in (('train', 'Training', 'random', rows), ('guide', 'Guide', 'greats', done),
                                ('guide', 'Guide', 'opus', done)):
        for g, gname in (('mmd', 'MMD$^2$'), ('wasserstein', '$W_2$')):
            x = [r['gap'][role][g] for r in R]
            y = [r['mse'][arm] if role == 'train' else H(r, arm) for r in R]
            lines.append([label, gname, 'Random MSE' if role == 'train' else f'{ONLINE[arm]} benefit',
                          f'${pearsonr(x, y).statistic:+.3f}$', f'${spearmanr(x, y).statistic:+.3f}$'])
    table(out/'shift.tex', 'lllrr', [r'Source & Distance & Outcome & Pearson & Spearman \\'], lines)

    outside = lambda R: [f'${sum(max(abs(H(r, a)), abs(H(r, p))) > .04 for r in R)}$' for a in ONLINE for p in PROXY]
    cover = lambda R: [f'${len(R)}$', *outside(R)]
    table(out/'scatter_coverage.tex', 'lrrrrr', [
        r' & & \multicolumn{2}{c}{GREATS} & \multicolumn{2}{c}{OPUS} \\',
        r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
        r'Model & Total & MMD-Val & Wasserstein-Val & MMD-Val & Wasserstein-Val \\'],
          [[MODELS[m], *cells(m, cover, 5)] for m in MODELS] + [None, [pool, *cover(done)]])

    hours = {a: sum(r['secs'][a] for r in done)/3600 for a in ('random', *ONLINE, *PROXY)}
    build = {p: sum(s[p] for s in subset.values())/3600 for p in PROXY}
    table(out/'time.tex', 'lrrr', [r'Method & Run time & Subset & With random \\'],
          [[{**ONLINE, **PROXY}[a], f3(hours[a]), f3(build[a]) if a in build else '---',
            f3(hours[a] + build.get(a, 0) + hours['random'])] for a in (*ONLINE, *PROXY)])
    return hours, build


# ---------- figures ----------
def nice(span):
    raw = span/4.5
    base = 10**math.floor(math.log10(raw))
    return next(s*base for s in (1, 2, 2.5, 5, 10) if s*base >= raw)


def points(xy, per=7):
    xy = [f'({x:.6g},{y:.6g})' for x, y in xy]
    return '\n'.join('  ' + ' '.join(xy[i:i + per]) for i in range(0, len(xy), per))


def dots(xy, color, size, opacity):
    return (rf'\addplot[forget plot,only marks,mark=*,mark size={size}pt,opacity={opacity},mark options='
            rf'{{draw=white,line width=.15pt,fill={color}}}] coordinates {{' + f'\n{points(xy)}\n}};')


def gap_figure(path, rows, models, role, g, y, ylabel, zero, wide):
    """One panel per model plus the pooled panel; models without data are left blank."""
    side = 'Training' if role == 'train' else 'Guide'
    order = lambda R: sorted(R, key=lambda r: (r['gap'][role][g], y(r)))
    X = [r['gap'][role][g] for r in rows]
    pad = .05*(max(X) - min(X))
    lo, hi = min(X) - pad, max(X) + pad
    size, mean = (1.4, 2.4) if wide else (.95, 1.65)
    xs = '1' if g == 'wasserstein' else ('0.05' if role == 'train' else '0.1')
    head = ['group style={group size=4 by 2,horizontal sep=1.15cm,vertical sep=.95cm,',
            '    xticklabels at=edge bottom},', '  width=.172\\textwidth,height=2.75cm,scale only axis,'] if wide else [
            'group style={group size=2 by 4,horizontal sep=1.1cm,vertical sep=.72cm,',
            '    xticklabels at=edge bottom},', '  width=.315\\columnwidth,height=1.35cm,scale only axis,',
            '  tick label style={font=\\fontsize{5.5}{6.5}\\selectfont},',
            '  title style={font=\\fontsize{6}{7}\\selectfont},']
    t = ['% Generated by paper/tools/build_results.py', r'\begin{tikzpicture}', r'\begin{groupplot}[',
         '  paper plot,', '  ' + head[0], *head[1:],
         f'  xmin={lo:.6g},xmax={hi:.6g},xtick distance={xs},ymajorgrids,',
         f'  xticklabel style={{/pgf/number format/.cd,fixed,fixed zerofill,precision={0 if g == "wasserstein" else 2}}},',
         ']']
    pooled = 'All models' if len(models) == len(MODELS) else 'Finished models'
    for m, label in [*MODELS.items(), (None, pooled)]:
        t.append(f'% {label}')
        if m and m not in models:
            t += [rf'\nextgroupplot[title={{\textbf{{{label}}}}},ymin=0,ymax=1,ytick=\empty,ymajorgrids=false]',
                  r'\addplot[draw=none,forget plot] coordinates {(' + f'{lo:.6g},0) ({hi:.6g},1)}};',
                  rf'\node[font=\scriptsize] at (rel axis cs:.5,.5) {{{PENDING}}};']
            continue
        R = order([r for r in rows if m is None or r['model'] == m])
        x, v = np.array([r['gap'][role][g] for r in R]), np.array([y(r) for r in R])
        p = .1*(v.max() - v.min())
        step = nice(v.max() - v.min() + 2*p)
        digits = max(0, -math.floor(math.log10(step)) + (1 if f'{step:.1e}'[2] != '0' else 0))
        value = spearmanr(x, v).statistic
        t += [r'\nextgroupplot[',
              rf'  title={{\textbf{{{label}}}\enspace\mbox{{\fontsize{{6}}{{7}}\selectfont $\rho={value:+.2f}$}}}},',
              f'  ymin={v.min() - p:.6g},ymax={v.max() + p:.6g},ytick distance={step:.6g},',
              f'  yticklabel style={{/pgf/number format/.cd,fixed,fixed zerofill,precision={digits}}}]']
        if zero:
            t.append(rf'\addplot[gray,forget plot] coordinates {{({lo:.6g},0) ({hi:.6g},0)}};')
        for k in ([m] if m else models):
            S = [r for r in R if r['model'] == k]
            t.append(dots([(r['gap'][role][g], y(r)) for r in S], f'plot{k}',
                          size if m else round(.68*size, 2), .68 if m else .4))
        a, b = np.polyfit(x, v, 1)
        t.append(r'\addplot[forget plot,black,densely dashed,semithick] coordinates '
                 f'{{({x.min():.6g},{b + a*x.min():.6g}) ({x.max():.6g},{b + a*x.max():.6g})}};')
        mid = [(u, np.mean(v[x == u])) for u in sorted(set(x))]
        t += [rf'\addplot[forget plot,only marks,mark=diamond*,mark size={mean}pt,mark options='
              r'{draw=black,fill=white}] coordinates {', points(mid), '};']
    dist = 'MMD$^2$' if g == 'mmd' else '$W_2$ distance'
    t.append(r'\end{groupplot}')
    if wide:
        t += [r'\path (group c1r1.north west) -- (group c1r2.south west)',
              rf'  node[midway,xshift=-1.38cm,rotate=90,font=\footnotesize] {{{ylabel}}};',
              r'\path (group c2r2.south east) -- (group c3r2.south west)',
              rf'  node[midway,yshift=-.78cm,font=\footnotesize] {{{side}-to-test {dist}}};']
    else:
        t += [r'\path (group c1r1.north west) -- (group c1r4.south west)',
              rf'  node[midway,xshift=-1.08cm,rotate=90,font=\scriptsize] {{{ylabel}}};',
              r'\path (group c1r4.south west) -- (group c2r4.south east)',
              rf'  node[midway,yshift=-.55cm,font=\scriptsize] {{{side}-to-test {dist}}};']
    path.write_text('\n'.join(t + [r'\end{tikzpicture}']) + '\n')


def proxy_grid(path, done, view=.04):
    """One panel per guided method and offline proxy. Benefit over random on both axes."""
    t = ['% Generated by paper/tools/build_results.py', r'\begin{tikzpicture}', r'\begin{groupplot}[',
         r'  paper plot,group style={group size=4 by 1,horizontal sep=1.5cm},',
         r'  width=.155\textwidth,height=.155\textwidth,scale only axis,clip mode=individual,',
         f'  xmin={-view},xmax={view},ymin={-view},ymax={view},xtick distance=.04,ytick distance=.02,grid=major,',
         '  tick label style={font=\\fontsize{5.5}{6.5}\\selectfont,/pgf/number format/.cd,fixed,fixed zerofill,precision=2},',
         '  label style={font=\\scriptsize},ylabel style={yshift=-3pt},', ']']
    for a in ONLINE:
        for q in PROXY:
            xy = [(H(r, a), H(r, q)) for r in done]
            clip = lambda v: max(-view, min(view, v))
            near = [z for z in xy if max(map(abs, z)) <= view]
            far = [(clip(u), clip(v)) for u, v in xy if max(abs(u), abs(v)) > view]
            t += [rf'\nextgroupplot[title={{\textbf{{{ONLINE[a]} vs.\ {PROXY[q]}}}}},',
                  '  title style={font=\\fontsize{6.5}{7.5}\\selectfont},',
                  f'  xlabel={{{ONLINE[a]} benefit}},ylabel={{{PROXY[q]} benefit}}]',
                  rf'\addplot[gray,forget plot] coordinates {{({-view},0) ({view},0)}};',
                  rf'\addplot[gray,forget plot] coordinates {{(0,{-view}) (0,{view})}};',
                  rf'\addplot[black,densely dashed,semithick,forget plot] coordinates {{({-view},{-view}) ({view},{view})}};',
                  dots(near, COLOR[q], 1.15, .6),
                  rf'\addplot[forget plot,only marks,mark=triangle,mark size=1.5pt,draw={COLOR[q]}] coordinates {{'
                  f'\n{points(far)}\n}};',
                  rf'\node[anchor=north west,font=\scriptsize,inner sep=2pt] at (rel axis cs:0,1) {{$\rho={rho(done, q, a):.2f}$}};']
    path.write_text('\n'.join(t + [r'\end{groupplot}', r'\end{tikzpicture}']) + '\n')


def heatmap(path, by):
    t = ['% Generated by paper/tools/build_results.py', r'\begin{tikzpicture}', r'\begin{axis}[',
         r'  paper plot,width=.7\textwidth,height=5.2cm,scale only axis,',
         '  xmin=-.5,xmax=6.5,ymin=-.5,ymax=6.5,y dir=reverse,axis lines=box,',
         '  xtick={0,...,6},xticklabels={' + ','.join(TRAIN.values()) + '},',
         '  ytick={0,...,6},yticklabels={' + ','.join(MODELS.values()) + '},',
         '  xticklabel style={rotate=25,anchor=north east,inner sep=1pt},',
         '  colormap={benefit}{rgb255=(103,0,31) rgb255=(178,24,43) rgb255=(214,96,77) rgb255=(244,165,130)',
         '    rgb255=(253,219,199) rgb255=(247,247,247) rgb255=(209,229,240) rgb255=(146,197,222)',
         '    rgb255=(67,147,195) rgb255=(33,102,172) rgb255=(5,48,97)},']
    value = {(i, j): np.mean([B(r, 'greats') for r in by[m] if r['train'] == s])
             for j, m in enumerate(MODELS) if m in by for i, s in enumerate(TRAIN)}
    top = 10*math.ceil(max(map(abs, value.values()))/10)
    t += [f'  point meta min={-top},point meta max={top},colorbar,',
          f'  colorbar style={{paper plot,axis lines=box,width=.25cm,ytick distance={10 if top <= 40 else 20},',
          r'    ylabel={Mean test-MSE reduction (\%)},ylabel style={at={(axis description cs:6,.5)},anchor=center}},', ']',
          r'\addplot[matrix plot*,mesh/cols=7,point meta=explicit] coordinates {']
    for j in range(len(MODELS)):
        t.append('  ' + ' '.join(f'({i},{j}) [{value.get((i, j), 0):.3f}]' for i in range(7)))
    t.append('};')
    for j, m in enumerate(MODELS):
        if m not in by:
            t += [rf'\fill[white] (axis cs:-.5,{j - .5}) rectangle (axis cs:6.5,{j + .5});',
                  rf'\node[font=\footnotesize] at (axis cs:3,{j}) {{{PENDING}}};']
            continue
        for i in range(7):
            v = value[i, j]
            t.append(rf'\node[font=\footnotesize{",text=white" if abs(v) > .65*top else ""}] '
                     rf'at (axis cs:{i},{j}) {{${v:+.1f}$}};')
    path.write_text('\n'.join(t + [r'\end{axis}', r'\end{tikzpicture}']) + '\n')


def by_guide(path, by, done):
    gap = {r['guide']: r['gap']['guide']['mmd'] for r in done}
    order = sorted(gap, key=gap.get)
    line = lambda R, a: [(gap[g], -np.mean([B(r, a) for r in R if r['guide'] == g])) for g in order]
    lines = {m: line(R, 'greats') for m, R in by.items()}
    v = [y for xy in (*lines.values(), line(done, 'opus')) for _, y in xy]
    t = ['% Generated by paper/tools/build_results.py', r'\begin{tikzpicture}', r'\begin{axis}[',
         r'  paper plot,width=.47\textwidth,height=5.2cm,scale only axis,',
         f'  xmin=-.01,xmax=.22,ymin={min(v) - 4:.3g},ymax={max(v) + 12:.3g},xtick distance=.05,ytick distance=10,grid=major,',
         '  xticklabel style={/pgf/number format/.cd,fixed,fixed zerofill,precision=2},',
         r'  xlabel={Guide-to-test MMD$^2$},ylabel={Test MSE change vs.\ random (\%)},',
         '  legend style={at={(.02,.98)},anchor=north west,cells={anchor=west}},', ']',
         r'\addplot[black,densely dashed,forget plot] coordinates {(-.01,0) (.22,0)};']
    for i, xy in enumerate(lines.values()):
        t.append(rf'\addplot[lightgray,mark=*,mark size=1pt{"" if i == 0 else ",forget plot"}] coordinates '
                 f'{{\n{points(xy)}\n}};')
        if i == 0:
            t.append(r'\addlegendentry{GREATS, individual models}')
    for a, c, k in (('greats', 'plotmmdval', '*'), ('opus', 'plotwval', 'square*')):
        t += [rf'\addplot[{c},very thick,mark={k},mark size=1.8pt] coordinates {{' + f'\n{points(line(done, a))}\n}};',
              rf'\addlegendentry{{{ONLINE[a]}, mean across models}}']
    path.write_text('\n'.join(t + [r'\end{axis}', r'\end{tikzpicture}']) + '\n')


# ---------- numbers quoted in the prose ----------
def report(rows, done, by, hours, build, subset):
    say = lambda *a: print(*(str(x).replace("np.float64(", "").replace(")", "") if isinstance(x, (dict, list)) else x for x in a))
    say('finished:', ', '.join(by), '| pairs', len(done))
    x = lambda R, role, g: [r['gap'][role][g] for r in R]
    near = [r for r in done if r['guide'] != FAR]
    for arm in ONLINE:
        say(f'\n== {arm}')
        ps = {m: pearsonr(x(R, 'guide', 'mmd'), [H(r, arm) for r in R]).statistic for m, R in by.items()}
        say('guide MMD Pearson by model', {m: round(v, 3) for m, v in ps.items()},
            'R2', [round(v*v, 2) for v in (min(ps.values(), key=abs), max(ps.values(), key=abs))])
        say('guide MMD Spearman by model', {m: round(spearmanr(x(R, 'guide', 'mmd'), [H(r, arm) for r in R]).statistic, 3)
                                            for m, R in by.items()})
        for tag, R in (('all', done), ('no LIT301', near)):
            q = x(R, 'guide', 'mmd'), [H(r, arm) for r in R]
            say(f'pooled {tag}: Pearson {pearsonr(*q).statistic:+.3f} Spearman {spearmanr(*q).statistic:+.3f}',
                f'mean benefit {np.mean([B(r, arm) for r in R]):+.2f}%')
        for p in PROXY:
            same = sum(np.sign(H(r, p)) == np.sign(H(r, arm)) for r in done)
            say(f'{p}: rho {rho(done, p, arm):.3f} no LIT301 {rho(near, p, arm):.3f}; signs {same}/{len(done)}'
                f' = {100*same/len(done):.1f}%; MAE {np.mean([abs(H(r, p) - H(r, arm)) for r in done]):.5f}',
                f'by model {[round(rho(R, p, arm), 3) for R in by.values()]}')
        pos = sum(H(r, arm) > 0 for r in done)
        say(f'zero estimate MAE {np.mean([abs(H(r, arm)) for r in done]):.5f}; helps in {pos}/{len(done)}; majority sign'
            f' {100*max(pos, len(done) - pos)/len(done):.1f}%',
            {m: round(100*max(k := sum(H(r, arm) > 0 for r in R), N - k)/N, 1) for m, R in by.items()})
        for p in PROXY:
            for role, names in (('guide', GUIDE), ('train', TRAIN)):
                prof = {s: [r for r in done if r[role] == s] for s in names}
                pooled = {s: rho(R, p, arm) for s, R in prof.items()}
                within = {s: np.mean([rho([r for r in R if r['model'] == m], p, arm) for m in by]) for s, R in prof.items()}
                gaps = {g: [prof[s][0]['gap'][role][g] for s in names] for g in ('mmd', 'wasserstein')}
                say(f'conditional {p} by {role}:', {names[s]: round(v, 3) for s, v in pooled.items()},
                    {g: (round(spearmanr(q, list(pooled.values())).statistic, 3),
                         round(spearmanr(q, list(within.values())).statistic, 3)) for g, q in gaps.items()}, '(pooled, within)')
    say('\n== by guide: mean MSE benefit, mean %')
    for s, name in GUIDE.items():
        R = [r for r in done if r['guide'] == s]
        say(f'{name:16} mmd {R[0]["gap"]["guide"]["mmd"]:.3f} w2 {R[0]["gap"]["guide"]["wasserstein"]:.2f}',
            {a: (round(np.mean([H(r, a) for r in R]), 4), round(np.mean([B(r, a) for r in R]), 1)) for a in (*ONLINE, *PROXY)})
    say('\nmean MSE', {a: round(np.mean([r['mse'][a] for r in done]), 4) for a in ('random', *ONLINE, *PROXY)})
    say('opus vs greats benefit rho', round(rho(done, 'greats', 'opus'), 3),
        'opus lower MSE than greats in', sum(r['mse']['opus'] < r['mse']['greats'] for r in done))
    say('training MMD Pearson, random, by model', {m: round(pearsonr(*zip(*[(r['gap']['train']['mmd'], r['mse']['random'])
        for r in rows if r['model'] == m])).statistic, 3) for m in MODELS})
    say('seconds', {a: round(h*3600, 1) for a, h in hours.items()}, {p: round(h*3600, 1) for p, h in build.items()})
    for a in ONLINE:
        for p in PROXY:
            with_, base = hours[p] + build[p], hours['random']
            say(f'{p} saves vs {a}: {100*(1 - (with_ + base)/(hours[a] + base)):.1f}% with random, {100*(1 - with_/hours[a]):.1f}% without')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base', type=Path, default=ROOT/'results/grid_8x8_proxy_4536_504_504')
    p.add_argument('--online', type=Path, default=ROOT/'results/grid_8x8_greats_opus_4536_504_504')
    p.add_argument('--output', type=Path, default=ROOT/'paper/images')
    args = p.parse_args()
    rows, subset = load(args.base, args.online)
    by = {m: [r for r in rows if r['model'] == m] for m in MODELS}
    by = {m: R for m, R in by.items() if all(a in r['mse'] for r in R for a in ONLINE)}
    done = [r for R in by.values() for r in R]
    if not by:
        raise SystemExit('no model has all 49 pairs finished')

    plots = args.output/'plots'
    hours, build = tables(rows, done, by, subset, args.output/'tables')
    for g, wide in (('mmd', False), ('wasserstein', True)):
        gap_figure(plots/f'random_test_mse_vs_training_{g}.tex', rows, list(MODELS), 'train', g,
                   lambda r: r['mse']['random'], 'Random-selection test MSE', False, wide)
        gap_figure(plots/f'greats_benefit_vs_validation_{g}.tex', done, list(by), 'guide', g,
                   lambda r: H(r, 'greats'), 'GREATS benefit (MSE)', True, wide)
        gap_figure(plots/f'opus_benefit_vs_validation_{g}.tex', done, list(by), 'guide', g,
                   lambda r: H(r, 'opus'), 'OPUS benefit (MSE)', True, True)
    proxy_grid(plots/'proxy_vs_guided.tex', done)
    heatmap(plots/'greats_by_training_source.tex', by)
    by_guide(plots/'greats_by_guide.tex', by, done)
    report(rows, done, by, hours, build, subset)


if __name__ == '__main__':
    main()
