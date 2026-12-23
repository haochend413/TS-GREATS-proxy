"""Report overlap of full-corpus selections, including previously saved runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def write_report(path, steps_per_epoch, corpus_size):
    with np.load(path) as archive:
        steps = archive['steps']
        reference = archive['mmd_positions']
        selections = archive['greats_positions']
    k = len(reference)
    rows = []
    previous = None
    first = set(selections[0])
    offline = set(reference)
    for step, ids in zip(steps, selections, strict=True):
        current = set(ids)
        if len(current) != k or len(offline) != k or len(ids) != k:
            raise ValueError(f'Inconsistent selection sizes in {path}')
        shared = len(current & offline)
        epoch, offset = divmod(int(step) - 1, steps_per_epoch)
        retained = len(current & previous) if previous is not None else None
        rows.append(dict(optimizer_step=step, epoch=epoch + 1, step_in_epoch=offset + 1,
                         shared_windows=shared, selected_windows=k, overlap_percent=100 * shared / k,
                         steps_since_previous=None if previous is None else step - rows[-1]['optimizer_step'],
                         previous_shared_windows=retained,
                         previous_overlap_percent=None if retained is None else 100 * retained / k,
                         replaced_windows=None if retained is None else k - retained,
                         first_overlap_percent=100 * len(current & first) / k))
        previous = current

    with path.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig = Figure(figsize=(9, 4.6), layout='constrained')
    ax = fig.subplots()
    for step in range(steps_per_epoch, steps[-1] + 1, steps_per_epoch):
        ax.axvline(step, color='0.92', lw=0.7)
    ax.axhline(100 * k / corpus_size, color='0.45', ls='--', label='Random expectation')
    for key, label in [('overlap_percent', 'Offline MMD-val'),
                       ('previous_overlap_percent', 'Previous GREATS selection'),
                       ('first_overlap_percent', 'First GREATS selection')]:
        ax.plot(steps, [row[key] for row in rows], '.-', label=label)
    run_dir = path.parent
    ax.set(xlabel='Optimizer step', ylabel='Selection overlap (%)', ylim=(-2, 103),
           title=f'{run_dir.parent.parent.name} · {run_dir.name}')
    axis = ax.secondary_xaxis('top', functions=(lambda s: s / steps_per_epoch,
                                                lambda e: e * steps_per_epoch))
    axis.set_xlabel('Epoch')
    ax.legend()
    fig.savefig(path.with_suffix('.png'), dpi=160)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_dir', type=Path)
    root = parser.parse_args().results_dir
    paths = sorted(root.rglob('overlap.npz'))
    if not paths:
        parser.error(f'No overlap.npz records under {root}')
    for path in paths:
        run = json.loads((path.parent / 'run.json').read_text())
        write_report(path, run['steps_per_epoch'], run['n_corpus_windows'])
        print(f'Updated {path.with_suffix(".csv")} and {path.with_suffix(".png")}')
