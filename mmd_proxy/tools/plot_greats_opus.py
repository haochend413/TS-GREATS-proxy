#!/usr/bin/env python3
"""Spearman correlations and paper-style figures for second-order GREATS and OPUS.

Same quantities as the paper's 7x7 figures (final epoch, seed 0, no PSM clock):
training gap against test MSE, guide gap against benefit, and the offline
proxies' benefit against each online selector's benefit. Random, first-order
GREATS and the proxies come from --old, the two new arms from --new. A model
enters the figures and the pooled numbers only when all 49 pairs are finished;
partial models are listed in the statistics. Reads saved files only.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import spearmanr

MODELS = {'cats': ('CATS', '#0072B2'), 'dlinear': ('DLinear', '#D55E00'),
          'lsinet': ('LSINet', '#009E73'), 'semixer': ('SEMixer', '#CC79A7'),
          'timexer': ('TimeXer', '#56B4E9'), 'mlf': ('MLF', '#A67519'),
          'pdf': ('PDF', '#7851A9')}
ARMS = {'greats_old': 'GREATS, penalty off (paper)', 'greats': 'GREATS, penalty on', 'opus': 'OPUS'}
PROXIES = {'mmd_val': 'MMD-Val', 'wasserstein_val': 'Wasserstein-Val'}
GAPS = {'mmd': 'MMD²', 'wasserstein': 'Wasserstein distance'}
CLOCK, FAR_GUIDE, N = 'timestamp_(min)', 'SWaT:LIT301:8:9', 49
INK, MUTED, GRID = '#202830', '#69737D', '#E3E7EB'


def read(path, arms):
    """(train selector, guide selector, {arm: final-epoch seed-0 test MSE})."""
    doc = json.loads(path.read_text())
    mse = {r['arm']: r['summary'].get('last_test_mse') for r in doc['runs']
           if r['seed'] == 0 and r['arm'] in arms}
    fp = doc['source_fingerprint']
    name = lambda s: ':'.join(map(str, s))
    return '+'.join(map(name, fp['train'])), name(fp['val']), mse


def load(old_root, new_root):
    """One row per finished pair; new-arm entries are absent where not yet run."""
    (cache,) = (old_root/'_sweep').glob('matrix_distances_*.json')
    gap = {(d['role'], d['selector']): d['scores']
           for d in json.loads(cache.read_text())['distances']}
    rows = []
    for path in sorted(old_root.glob('*/*/results_last.json')):
        model = path.parent.name
        train, guide, old = read(path, ('random', 'greats', *PROXIES))
        if model not in MODELS or CLOCK in train or CLOCK in guide:
            continue
        mse = {('greats_old' if a == 'greats' else a): v for a, v in old.items()}
        new = new_root/path.relative_to(old_root)
        if new.exists():
            mse.update(read(new, ('greats', 'opus'))[2])
        rows.append({'model': model, 'train': train, 'guide': guide, 'mse': mse,
                     'train_gap': gap['train', train], 'guide_gap': gap['val', guide]})
    return rows


def benefit(row, arm):
    return row['mse']['random'] - row['mse'][arm]


def rho(x, y):
    return float(spearmanr(x, y).statistic)


def statistics(rows):
    """Every correlation for one group of pairs."""
    out = {'pairs': len(rows)}
    for g in GAPS:
        for arm in ('random', *ARMS):
            out[f'train_{g}_vs_mse/{arm}'] = rho([r['train_gap'][g] for r in rows],
                                                 [r['mse'][arm] for r in rows])
        for arm in ARMS:
            out[f'guide_{g}_vs_benefit/{arm}'] = rho([r['guide_gap'][g] for r in rows],
                                                     [benefit(r, arm) for r in rows])
    for arm in ARMS:
        b = np.array([benefit(r, arm) for r in rows])
        out[f'mean_benefit_pct/{arm}'] = float(np.mean(
            [100*benefit(r, arm)/r['mse']['random'] for r in rows]))
        for p in PROXIES:
            q = np.array([benefit(r, p) for r in rows])
            out[f'{p}_vs_benefit/{arm}'] = rho(q, b)
            out[f'{p}_sign_agreement/{arm}'] = float(np.mean(np.sign(q) == np.sign(b)))
    out['opus_vs_greats_benefit'] = rho([benefit(r, 'opus') for r in rows],
                                        [benefit(r, 'greats') for r in rows])
    out['greats_vs_old_max_mse_difference'] = max(
        abs(r['mse']['greats'] - r['mse']['greats_old']) for r in rows)
    return out


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, linewidth=.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=8, length=3, color=MUTED)
    ax.margins(x=.055, y=.1)


def panel(ax, rows, x, y, source, zero):
    X, Y = np.array([x(r) for r in rows]), np.array([y(r) for r in rows])
    if zero:
        ax.axhline(0, color='#8B929A', linewidth=.9, zorder=1)
    ax.scatter(X, Y, c=[MODELS[r['model']][1] for r in rows], s=24, alpha=.65,
               edgecolors='white', linewidths=.3, zorder=2)
    names = sorted({r[source] for r in rows})
    mean = [(np.mean([v for v, r in zip(X, rows) if r[source] == n]),
             np.mean([v for v, r in zip(Y, rows) if r[source] == n])) for n in names]
    slope, icept = np.polyfit(X, Y, 1)
    ends = np.array([X.min(), X.max()])
    ax.plot(ends, icept + slope*ends, '--', color=INK, linewidth=1.3, zorder=3)
    ax.scatter(*zip(*mean), marker='D', s=36, facecolor='white', edgecolor=INK,
               linewidth=1.1, zorder=4)
    style(ax)
    ax.set_title(f'ρ = {rho(X, Y):+.2f}', fontsize=9, color='#49545E', loc='right')


def gap_figure(rows, models, columns, x, y, source, xlabel, ylabel, zero, title, out):
    """Models as rows and arms as columns; each row shares one y axis."""
    groups = [(MODELS[m][0], [r for r in rows if r['model'] == m]) for m in models]
    groups.append(('All models', rows))
    fig, axes = plt.subplots(len(groups), len(columns), sharex=True, sharey='row', squeeze=False,
                             figsize=(3.5*len(columns) + .6, 2.0*len(groups) + 1.3),
                             layout='constrained')
    for line, (label, group) in zip(axes, groups):
        for ax, (arm, name) in zip(line, columns.items()):
            panel(ax, group, x, lambda r, a=arm: y(r, a), source, zero)
            ax.set_title(label, fontsize=9.5, fontweight='bold', loc='left')
    for ax, name in zip(axes[0], columns.values()):
        ax.annotate(name, (.5, 1.24), xycoords='axes fraction', ha='center',
                    fontsize=10.5, color=INK)
    fig.suptitle(title, fontsize=12)
    axes[-1][len(columns)//2].set_xlabel(xlabel, fontsize=10, labelpad=8)
    fig.supylabel(ylabel, fontsize=10)
    fig.legend(handles=[
        Line2D([], [], marker='o', ls='none', color='#687E90', ms=5, label='One pair'),
        Line2D([], [], marker='D', ls='none', mfc='white', mec=INK, ms=5,
               label='Training-source mean' if source == 'train' else 'Guide mean'),
        Line2D([], [], ls='--', color=INK, label='Linear fit')],
        loc='outside lower center', ncols=3, frameon=False, fontsize=9)
    save(fig, out)


def paper_figure(rows, models, arm, gap, gname, out):
    """The paper's two-column layout for one selector: one panel per model, then all."""
    groups = [(MODELS[m][0], [r for r in rows if r['model'] == m]) for m in models]
    groups.append(('All models', rows))
    n = (len(groups) + 1)//2
    with plt.rc_context({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix'}):
        fig, axes = plt.subplots(n, 2, sharex=True, squeeze=False,
                                 figsize=(7, 1.75*n + .5), layout='constrained')
        for ax, (label, group) in zip(axes.flat, groups):
            panel(ax, group, lambda r: r['guide_gap'][gap], lambda r: benefit(r, arm), 'guide', True)
            value = ax.get_title(loc='right')
            ax.set_title('', loc='right')
            ax.set_title(label, fontsize=11, fontweight='bold', loc='left')
            ax.set_title(value, fontsize=11, loc='right')
            ax.tick_params(labelsize=9.5)
            ax.locator_params(axis='y', nbins=5)
        for ax in axes.flat[len(groups):]:
            ax.set_visible(False)
            axes[-2][1].tick_params(labelbottom=True)
        fig.supxlabel(f'Guide-to-test {gname}', fontsize=12)
        fig.supylabel(f'{"OPUS" if arm == "opus" else "GREATS"} benefit (MSE)', fontsize=12)
        save(fig, out)


def proxy_figure(rows, models, out, limit=.04):
    """The paper's proxy scatter (selector minus random, negative = gain)."""
    fig, axes = plt.subplots(len(PROXIES), len(ARMS), sharex=True, sharey=True,
                             figsize=(3.5*len(ARMS) + .4, 8.4), layout='constrained')
    for line, (p, pname) in zip(axes, PROXIES.items()):
        for ax, (arm, name) in zip(line, ARMS.items()):
            X = np.array([-benefit(r, arm) for r in rows])
            Y = np.array([-benefit(r, p) for r in rows])
            style(ax)
            ax.grid(axis='x', color=GRID, linewidth=.7)
            ax.axhline(0, color='#8B929A', linewidth=.9)
            ax.axvline(0, color='#8B929A', linewidth=.9)
            ax.plot([-limit, limit], [-limit, limit], '--', color=INK, linewidth=1.1)
            ax.scatter(X, Y, c=[MODELS[r['model']][1] for r in rows], s=24, alpha=.65,
                       edgecolors='white', linewidths=.3, zorder=2)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect='equal')
            outside = int(np.sum((abs(X) > limit) | (abs(Y) > limit)))
            ax.set_title(f'ρ = {rho(X, Y):+.2f}   ({outside} of {len(rows)} outside view)',
                         fontsize=9, color='#49545E')
            if p == next(iter(PROXIES)):
                ax.annotate(name, (.5, 1.12), xycoords='axes fraction', ha='center',
                            fontsize=10.5, color=INK)
        line[0].set_ylabel(f'{pname} − random test MSE', fontsize=10)
    axes[-1][1].set_xlabel('Online selector − random test MSE (negative = gain)', fontsize=10,
                           labelpad=8)
    fig.legend(handles=[Line2D([], [], marker='o', ls='none', color=MODELS[m][1], ms=6,
                               label=MODELS[m][0]) for m in models],
               loc='outside lower center', ncols=len(models), frameon=False, fontsize=9)
    fig.suptitle(f'Offline proxies against online selection\n{len(models)} complete models, '
                 f'{len(rows)} pairs, final epoch, seed 0', fontsize=12)
    save(fig, out)


def save(fig, out):
    for ext in ('png', 'pdf'):
        fig.savefig(out.with_suffix('.' + ext), dpi=200)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--old', type=Path, required=True)
    p.add_argument('--new', type=Path, required=True)
    p.add_argument('--output', type=Path, help='Default: <new>/figures')
    args = p.parse_args(argv)
    out = args.output or args.new/'figures'
    out.mkdir(parents=True, exist_ok=True)

    needed = {'random', *ARMS, *PROXIES}
    rows = [r for r in load(args.old, args.new)
            if all(r['mse'].get(a) is not None for a in needed)]
    by_model = {m: [r for r in rows if r['model'] == m] for m in MODELS}
    models = [m for m in MODELS if len(by_model[m]) == N]
    partial = [m for m in MODELS if 2 < len(by_model[m]) < N]
    if not models:
        raise SystemExit('no model has all 49 pairs finished')
    done = [r for r in rows if r['model'] in models]
    far = lambda group: [r for r in group if r['guide'] != FAR_GUIDE]
    stats = {'complete_models': models, 'partial_models': partial,
             'pooled': statistics(done), 'pooled_without_LIT301': statistics(far(done)),
             'by_model': {m: statistics(by_model[m]) for m in models + partial},
             'by_model_without_LIT301': {m: statistics(far(by_model[m])) for m in models}}
    (out/'statistics.json').write_text(json.dumps(stats, indent=2) + '\n')

    scope = f'{len(models)} complete models, {len(done)} pairs, final epoch, seed 0'
    for g, gname in GAPS.items():
        gap_figure(done, models, {'random': 'Random', 'greats': ARMS['greats'], 'opus': 'OPUS'},
                   lambda r: r['train_gap'][g], lambda r, a: r['mse'][a], 'train',
                   f'Training-to-test {gname}', 'Test MSE (lower is better)', False,
                   f'Training gap and test error\n{scope}', out/f'test_mse_vs_training_{g}')
        gap_figure(done, models, ARMS,
                   lambda r: r['guide_gap'][g], benefit, 'guide',
                   f'Guide-to-test {gname}', 'Benefit: random − selector test MSE', True,
                   f'Guide gap and selection benefit\n{scope}', out/f'benefit_vs_guide_{g}')
        for arm in ('greats', 'opus'):
            paper_figure(done, models, arm, g, gname, out/f'paper_{arm}_benefit_vs_guide_{g}')
    proxy_figure(done, models, out/'proxy_vs_selector_benefit')

    columns = [(m, stats['by_model'][m]) for m in models] + [('pooled', stats['pooled']),
              ('no LIT301', stats['pooled_without_LIT301'])] + [
              (m + '*', stats['by_model'][m]) for m in partial]
    print(f'{"Spearman":<42}' + ''.join(f'{n:>11}' for n, _ in columns))
    for key in stats['pooled']:
        fmt = '>11d' if key == 'pairs' else '>+11.3f'
        if 'difference' in key:
            fmt = '>11.5f'
        print(f'{key:<42}' + ''.join(f'{s[key]:{fmt}}' for _, s in columns))
    if partial:
        print('* unfinished; not in the figures or the pooled columns')
    print(f'\nfigures -> {out}')
    return stats


if __name__ == '__main__':
    main()
