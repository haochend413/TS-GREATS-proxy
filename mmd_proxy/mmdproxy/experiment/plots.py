"""The four figures, one per level of the question in `report.py`.

Each one is drawn only when the stage that feeds it has run, so a partially
finished experiment produces the figures it can and says which it could not.
"""

import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Longest prefix wins, so `mmd_batch` is not coloured as `mmd_b...` by whichever
# `mmd_*` key happened to be first.
C = {'wasserstein_val': '#3266B0', 'wasserstein_batch': '#8A4EA8',
     'wasserstein_val_no_window_norm': '#8856A7',
     'mmd_val_no_window_norm': '#C17C16',
     'mmd_val_history_norm': '#008B8B',
     'wasserstein_val_history_norm': '#CC79A7',
     'greats': '#C44E52', 'opus': '#E17C05', 'mmd_val': '#2E7D32',
     'mmd_batch': '#DDA15E', 'attr_val': '#8FBF8F',
     'random': '#999999', 'full': '#555555', 'pool': '#333333'}


def _color(name):
    hit = [k for k in C if name.startswith(k)]
    return C[max(hit, key=len)] if hit else '#7F7F7F'


def _int_epochs(ax):
    """Epochs are whole numbers; matplotlib's default ticker interpolates them."""
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _finish(fig, ax, path, title, sub=None):
    ax = ax if isinstance(ax, plt.Axes) else ax[0]
    fig.suptitle(title + (f'\n{sub}' if sub else ''), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return os.path.basename(path)


def plot_windows(doc, cfg, path):
    """Overlap with each offline subset, per epoch, against the chance line."""
    w = doc.get('windows')
    if not w:
        return None
    refs = list(dict.fromkeys(ref for rows in w.values()
                              for row in rows.values() for ref in row))
    fig, axes = plt.subplots(1, len(refs), figsize=(5.5 * len(refs), 4),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, ref in zip(axes, refs):
        drew = False
        for run, rows in sorted(w.items()):
            eps = sorted(rows)
            y = [rows[e].get(ref, {}).get('recall') if rows[e].get(ref) else None
                 for e in eps]
            if not any(v is not None for v in y):
                continue
            ax.plot(eps, y, marker='o', ms=3, label=run, color=_color(run))
            drew = True
        ch = cfg.selection['ratio']
        ax.axhline(ch, ls='--', lw=1, color='#333333')
        ax.annotate('chance', (eps[0] if drew else 0, ch), fontsize=8,
                    va='bottom', color='#333333')
        ax.set_title(f'covered fraction of {ref}', fontsize=10)
        ax.set_xlabel('epoch')
        _int_epochs(ax)
        ax.grid(alpha=.25)
    axes[0].set_ylabel('recall of the offline subset')
    axes[0].legend(fontsize=8, frameon=False)
    return _finish(fig, axes, path, '1. WINDOWS — do the selectors keep the same windows?',
                   'above the dashed line = agreeing more than chance')


def plot_scores(doc, cfg, path):
    """Rank agreement between the gradient score and the kernel attraction."""
    s = doc.get('scores_per_batch')
    t = doc.get('scores_in_training')
    if not s and not t:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    if s:
        labels, means, stds = [], [], []
        for state, cells in s.items():
            v = (cells.get('val') or {}).get('spearman')
            if v:
                labels.append(state)
                means.append(v['mean'])
                stds.append(v['std'])
        ax.bar(range(len(labels)), means, yerr=stds, capsize=3,
               color='#4C72B0', alpha=.85)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
    ax.axhline(0, lw=1, color='#333333')
    ax.set_ylabel('Spearman (greats score vs MMD attraction)')
    ax.set_title('within a batch, by model state', fontsize=10)
    ax.grid(alpha=.25, axis='y')

    ax = axes[1]
    if t:
        for run, rows in sorted(t.items()):
            eps = sorted(rows)
            ax.plot(eps, [rows[e]['spearman'] for e in eps], marker='o', ms=3,
                    label=run, color=_color(run))
        ax.legend(fontsize=8, frameon=False)
    ax.axhline(0, lw=1, color='#333333')
    ax.set_xlabel('epoch')
    _int_epochs(ax)
    ax.set_title('across the whole corpus, during training', fontsize=10)
    ax.grid(alpha=.25)
    return _finish(fig, axes, path,
                   '2. SCORES — do the two rules rank windows the same way?',
                   '0 = no relationship; 1 = identical ranking')


def plot_distribution(doc, cfg, path):
    """Where each corpus ended up, in the shared kernel."""
    d = doc.get('distribution')
    if not d:
        return None
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4))
    axes = [ax]
    for ax, tgt in zip(axes, ('val',)):
        for name, cell in (d.get('reference') or {}).items():
            if cell and cell.get(tgt):
                ax.axhline(cell[tgt]['mean'], ls='--', lw=1.2,
                           color=_color(name), label=f'{name} (offline)')
        for run, rows in (d.get('arms') or {}).items():
            eps = sorted(rows)
            y = [rows[e][tgt]['mean'] if rows[e] and rows[e].get(tgt) else None
                 for e in eps]
            e = [rows[e][tgt]['std'] if rows[e] and rows[e].get(tgt) else 0
                 for e in eps]
            if not any(v is not None for v in y):
                continue
            ax.errorbar(eps, y, yerr=e, marker='o', ms=3, capsize=2,
                        label=run, color=_color(run))
        ax.set_title(f'corpus -> {tgt}', fontsize=10)
        ax.set_xlabel('epoch')
        _int_epochs(ax)
        ax.grid(alpha=.25)
    axes[0].set_ylabel(d['metric'])
    axes[0].legend(fontsize=7, frameon=False, ncol=2, loc='best')
    return _finish(fig, axes, path,
                   '3. DISTRIBUTION — did the selector land where the MMD optimum sits?',
                   'dashed = the offline subsets; lower is closer to the target')


def plot_outcome(doc, cfg, path):
    """The test metric per arm, with `random` as the reference line."""
    o = doc.get('outcome')
    if not o:
        return None
    arms = o['ranking']
    means = [o['arms'][a]['mean'] for a in arms]
    stds = [o['arms'][a]['std'] for a in arms]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(range(len(arms)), means, yerr=stds, capsize=3,
           color=[_color(a) for a in arms], alpha=.88)
    if 'random' in o['arms']:
        ax.axhline(o['arms']['random']['mean'], ls='--', lw=1.2, color='#333333')
        ax.annotate('random', (len(arms) - .4, o['arms']['random']['mean']),
                    fontsize=8, va='bottom', ha='right')
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms, fontsize=9)
    ax.set_ylabel(o['metric'])
    lo, hi = min(means), max(means)
    pad = max((hi - lo) * 0.35, hi * 0.02)
    ax.set_ylim(max(0, lo - pad), hi + pad)
    ax.grid(alpha=.25, axis='y')
    return _finish(fig, ax, path, '4. OUTCOME — what each selection rule is worth',
                   'lower is better; bars are the spread over seeds')


def draw(doc, cfg, out_dir):
    fig_dir = os.path.join(out_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    made = []
    for fn, name in ((plot_windows, '1_windows.png'),
                     (plot_scores, '2_scores.png'),
                     (plot_distribution, '3_distribution.png'),
                     (plot_outcome, '4_outcome.png')):
        got = fn(doc, cfg, os.path.join(fig_dir, name))
        if got:
            made.append(got)
    return made
