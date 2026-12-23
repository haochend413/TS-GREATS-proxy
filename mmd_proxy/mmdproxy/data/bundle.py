"""The three datasets an experiment is made of, built once.

    Bundle(train_sels, val_sel, test_sel, geometry) -> .train / .val / .test

Four conventions, each of which changes what the experiment measures:

Leakage. A training source drawn from the val or test *dataset* loses those
blocks, whatever channel it is — contemporaneous channels of one dataset share
the events the test block is made of, so training on them is training on the
answer. `overlap='truncate'` (the default) drops them; `allow` trains on them
anyway; `error` refuses the experiment.

Scaling. Each series is standardised by a StandardScaler fit on the blocks that
are neither the val block nor the test block — the region a model is allowed to
learn from. Different datasets get different scalers because traffic and
electricity live in different units, and every model here instance-normalises
each window anyway, which is what makes them feedable to one network at all.

Budget. `budget` caps how many windows the training corpus supplies, so two
experiments over corpora of very different length stay comparable. Windows are
taken evenly spread over the source, never as a prefix, so a subsampled corpus
still describes its whole series rather than its first era.

Window context. Blocks are strictly self-contained by default — each window lies
entirely inside its own block — so a training block never reads into the val or
test block that follows it.
"""

import collections

import numpy as np
from torch.utils.data import Subset

from ..spec import resolve_span, sel_name, span_label, train_name
from .series import CACHE_DIR, load_series
from .windows import (ConcatSubset, MultiSpanDataset, SpanDataset, WindowSubset, pick_indices,
                      resolve_window_parts, split_budget, windows_of)


class Bundle:
    """One training corpus, one val block, one test block."""

    def __init__(self, train_sels, val, test, seq_len=96, label_len=48,
                 pred_len=96, n_blocks=10, data_path=None, cache_dir=CACHE_DIR,
                 budget=None, budget_mode='even', seed=0, overlap='truncate',
                 scale='self', context=False, held_out=None,
                 val_budget=None, test_budget=None):
        self.seq_len, self.label_len, self.pred_len = seq_len, label_len, pred_len
        self.n_blocks, self.context, self.overlap = n_blocks, context, overlap
        # Blocks the *study* evaluates on, beyond this triple's own val and
        # test. Without it the excluded set — and therefore the scaler, and
        # therefore the units every loss is reported in — is decided by the
        # cell: a cell whose val sits on the test dataset fits that series'
        # scaler on one block fewer than its neighbours do, and reports a test
        # MSE on a different ruler for identical weights. A sweep fills this
        # with the union over its whole val axis plus test, so one series has
        # one scaler in every cell of the grid. {dataset: [block, ...]}.
        self.held_out = {str(k): {int(b) for b in v}
                         for k, v in (held_out or {}).items()}
        self.budget_mode, self.seed, self.scale = budget_mode, seed, scale
        self.data_path, self.cache_dir = data_path, cache_dir
        self.val_budget, self.test_budget = val_budget, test_budget
        for key, value in (('val_budget', val_budget), ('test_budget', test_budget)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f'{key} must be a positive integer or None')
        self.train_sels = list(train_sels)
        self.val_sel, self.test_sel = val, test
        self.enc_in = 1
        self.name = train_name(self.train_sels)

        self.val_blocks = set(range(*resolve_span(val, n_blocks, 'val')))
        self.test_blocks = set(range(*resolve_span(test, n_blocks, 'test')))
        if (val.data, str(val.channel)) == (test.data, str(test.channel)):
            clash = self.val_blocks & self.test_blocks
            if clash:
                raise SystemExit(
                    f'val and test overlap on blocks {sorted(clash)} of '
                    f'{val.data}:{val.channel} — the reported number would be '
                    'measured partly on the data used to pick the epoch.')

        self._series = {}
        self.val = self._eval_dataset(val, 'val')
        # Test windows are deliberately lazy. Offline stages and selectors can
        # construct a Bundle without materialising the holdout; the training
        # loop opens it only after validation has fixed the checkpoint.
        self._test = None

        pools = [self._pool(s) for s in self.train_sels]
        avail = sum(len(p) for p in pools)
        if avail == 0:
            raise SystemExit(
                'the training corpus is empty. Check the block ranges against '
                f'seq_len + pred_len = {seq_len + pred_len}, and check `overlap`: '
                'a source drawn from the val or test dataset loses those blocks, '
                f'which for this experiment are {sorted(self._evaluated(self.train_sels[0].data))}.')

        # The scaler fallback in load_series is only safe while nothing trains on
        # the series it applied to. That is true by construction — a series with
        # no un-evaluated block has no pool — but it is guaranteed by two facts
        # in two places, so it is checked rather than assumed.
        for sel, pool in zip(self.train_sels, pools):
            ser = self._series[(sel.data, str(sel.channel))]
            if ser['scaler_on_all'] and len(pool):
                raise SystemExit(
                    f'{sel.data}:{sel.channel} is evaluated on every one of its '
                    f'{n_blocks} blocks, so its scaler had to be fit on all of '
                    'them — but the training corpus still draws '
                    f'{len(pool)} windows from it, which would put test '
                    'statistics into the training units.')

        asked = avail if budget in (None, 'max', 'all') else int(budget)
        self.budget = max(1, min(asked, avail))
        # A corpus that cannot supply the requested budget is capped to what it
        # has — which silently breaks the one thing the budget is for. Two
        # corpora compared at different sizes differ in how much data they had,
        # not only in which windows, so this is said loudly rather than left in
        # the metadata for a reader to notice.
        self.budget_short = self.budget < asked
        if self.budget_short:
            print(f'  NOTE  {self.name} can supply only {avail:,} windows, not '
                  f'the {asked:,} asked for, so it trains on {self.budget:,}. '
                  'Against corpora that did meet the budget it is no longer a '
                  'controlled comparison — lower data.budget for the whole '
                  'study, or drop this corpus.', flush=True)
        rng = np.random.default_rng(seed)
        parts = split_budget(self.budget, [s.weight for s in self.train_sels]) \
            if len(self.train_sels) > 1 else [self.budget]
        subsets, rows = [], []
        for sel, pool, want in zip(self.train_sels, pools, parts):
            ser = self._series[(sel.data, str(sel.channel))]
            idx = pick_indices(len(pool), want, budget_mode, rng)
            subsets.append(Subset(pool, idx.tolist()))
            rows.append(dict(data=sel.data, channel=sel.channel, column=ser['col'],
                             weight=sel.weight, asked=list(pool.asked),
                             blocks=pool.kept_blocks,
                             dropped_blocks=pool.dropped_blocks,
                             label=span_label(*pool.asked),
                             n_available=len(pool), n_used=int(len(idx))))
        self.train = subsets[0] if len(subsets) == 1 else ConcatSubset(subsets)
        self.train.enc_in = self.enc_in
        self.train_sources = rows

    # -- construction -----------------------------------------------------

    def _evaluated(self, data):
        """Which blocks of `data` are evaluated on, and so may not be trained on.

        Channel-agnostic on purpose: another channel of the same dataset covers
        the same wall-clock period as the test range, so training on it is
        training on contemporaneous knowledge of the answer.

        `held_out` is merged in, so every cell of a grid excludes the same
        blocks of a given dataset whether or not this particular cell is the one
        evaluating on them.
        """
        out = set(self.held_out.get(str(data), ()))
        if self.val_sel.data == data:
            out |= self.val_blocks
        if self.test_sel.data == data:
            out |= self.test_blocks
        return out

    def _series_for(self, data, channel):
        key = (data, str(channel))
        if key not in self._series:
            self._series[key] = load_series(
                data, channel, self.data_path, self.cache_dir,
                n_blocks=self.n_blocks, exclude=self._evaluated(data),
                scale=(self.scale != 'none'))
        return self._series[key]

    def _multi(self, ser, block_ids):
        return MultiSpanDataset([
            SpanDataset(ser['values'], ser['stamps'], ser['blocks'][i],
                        self.seq_len, self.label_len, self.pred_len, self.context)
            for i in block_ids])

    def _eval_dataset(self, sel, what):
        ser = self._series_for(sel.data, sel.channel)
        a, b = resolve_span(sel, len(ser['blocks']), what)
        ds = self._multi(ser, range(a, b))
        if len(ds) == 0:
            raise SystemExit(
                f'the {what} range {span_label(a, b)} of {sel.data}:{sel.channel} '
                f'spans {ds.span[1] - ds.span[0]} steps but a window needs '
                f'seq_len + pred_len = {self.seq_len + self.pred_len}.')
        ds.asked, ds.kept_blocks = (a, b), list(range(a, b))
        quota = self.val_budget if what == 'val' else self.test_budget
        if quota is not None:
            if len(ds) < quota:
                raise SystemExit(f'{what} {sel_name(sel)} has {len(ds):,} windows, '
                                 f'below data.{what}_budget={quota:,}')
            indices = pick_indices(len(ds), quota, self.budget_mode,
                                   np.random.default_rng(self.seed))
            ds = WindowSubset(ds, indices)
        return ds

    def _pool(self, sel):
        ser = self._series_for(sel.data, sel.channel)
        a, b = resolve_span(sel, len(ser['blocks']), 'train')
        drop = set() if self.overlap == 'allow' else \
            (self._evaluated(sel.data) & set(range(a, b)))
        if drop and self.overlap == 'error':
            raise SystemExit(
                f'training source {sel.data}:{sel.channel} {span_label(a, b)} '
                f'covers blocks {sorted(drop)}, which val or test is measured on. '
                'Use overlap=truncate to drop them, or overlap=allow to train on '
                'them anyway (which leaks the target into training).')
        keep = [i for i in range(a, b) if i not in drop]
        pool = self._multi(ser, keep)
        pool.asked, pool.kept_blocks, pool.dropped_blocks = (a, b), keep, sorted(drop)
        return pool

    # -- reading ----------------------------------------------------------

    @property
    def test(self):
        if self._test is None:
            self._test = self._eval_dataset(self.test_sel, 'test')
        return self._test

    def windows(self, which='train', on='xy', pool=None, positions=None):
        """[N, T, C] for 'train', 'val' or 'test'.

        For 'train', `positions` names rows of the training corpus and the array
        comes back in that order, which is what makes a selector's choice
        directly measurable.
        """
        if which == 'train':
            return windows_of(self.train, on=on, pool=pool, positions=positions)
        ds = self.val if which == 'val' else self.test
        return ds.window_array(on=on, pool=pool, indices=positions)

    def restricted(self, positions):
        """The training corpus narrowed to `positions` — what an offline selector
        hands the training loop. Positions index the corpus itself (0..len-1)."""
        pos = np.asarray(sorted({int(i) for i in positions}), dtype=int)
        if len(pos) == 0:
            raise SystemExit('the selected subset is empty')
        n = len(self.train)
        if pos.min() < 0 or pos.max() >= n:
            raise SystemExit(
                f'the subset names window {pos.max()} of a {n}-window corpus, so '
                'it was built against a different experiment (a different budget '
                'or block geometry). Re-run the `subset` stage against this one.')
        sub = Subset(self.train, pos.tolist())
        sub.enc_in = self.enc_in
        return sub

    # -- reporting --------------------------------------------------------

    def _meta(self, sel, ds):
        ser = self._series[(sel.data, str(sel.channel))]
        a, b = ds.asked
        return dict(data=sel.data, channel=sel.channel, column=ser['col'],
                    start=a, end=b, label=span_label(a, b), blocks=ds.kept_blocks,
                    n_blocks=self.n_blocks, n=ser['n'], span=list(ds.span),
                    n_windows=len(ds), n_available=getattr(ds, 'n_available', len(ds)),
                    budget=self.val_budget if ds is self.val else self.test_budget)

    def meta(self):
        return dict(
            name=self.name,
            train=dict(sources=self.train_sources, n_windows=len(self.train),
                       budget=self.budget, budget_short=self.budget_short,
                       selectors=[sel_name(s) for s in self.train_sels]),
            val=self._meta(self.val_sel, self.val),
            test=(self._meta(self.test_sel, self._test) if self._test is not None
                  else dict(data=self.test_sel.data,
                            channel=self.test_sel.channel,
                            start=resolve_span(self.test_sel, self.n_blocks,
                                               'test')[0],
                            end=resolve_span(self.test_sel, self.n_blocks,
                                             'test')[1],
                            label=span_label(*resolve_span(
                                self.test_sel, self.n_blocks, 'test')),
                            held_out=True, materialized=False,
                            budget=self.test_budget)),
            geometry=dict(seq_len=self.seq_len, label_len=self.label_len,
                          pred_len=self.pred_len, n_blocks=self.n_blocks,
                          overlap=self.overlap, scale=self.scale,
                          context=self.context, budget_mode=self.budget_mode,
                          val_budget=self.val_budget, test_budget=self.test_budget,
                          held_out={k: sorted(v) for k, v in
                                    sorted(self.held_out.items())}))

    def describe(self):
        m = self.meta()
        print(f'train  {self.name}', flush=True)
        for s in m['train']['sources']:
            drop = (f'   [P{",P".join(map(str, s["dropped_blocks"]))} held out]'
                    if s['dropped_blocks'] else '')
            print(f'         {s["data"]}:{s["channel"]}({s["column"]})  {s["label"]}'
                  f'  {len(s["blocks"])} blocks  {s["n_used"]:,}/{s["n_available"]:,}w'
                  f'{drop}', flush=True)
        for tag in ('val', 'test'):
            b = m[tag]
            if tag == 'test' and not b.get('materialized', True):
                print(f'{tag:<6} {b["data"]}:{b["channel"]}  {b["label"]} '
                      '[held out; windows not materialized]', flush=True)
                continue
            print(f'{tag:<6} {b["data"]}:{b["channel"]}({b["column"]})  {b["label"]}'
                  f' of {b["n_blocks"]}  span{tuple(b["span"])}  '
                  f'{b["n_windows"]:,} windows', flush=True)
        print(f'corpus {len(self.train):,} windows'
              f'   geometry seq{self.seq_len}/pred{self.pred_len}', flush=True)


def build_bundle(cfg):
    """A Bundle from a resolved Config."""
    if cfg.data.get('prepared_root'):
        from .prepared import PreparedBundle
        return PreparedBundle(cfg)
    return Bundle(
        cfg.train_sels, cfg.val_sel, cfg.test_sel,
        seq_len=cfg.data['seq_len'], label_len=cfg.data['label_len'],
        pred_len=cfg.data['pred_len'], n_blocks=cfg.data['n_blocks'],
        data_path=cfg.data['path'], cache_dir=cfg.data['cache_dir'],
        budget=cfg.data['budget'], budget_mode=cfg.data['budget_mode'],
        seed=cfg.data['budget_seed'], overlap=cfg.data['overlap'],
        scale=cfg.data['scale'], context=cfg.data['context'],
        held_out=cfg.data.get('held_out'),
        val_budget=cfg.data.get('val_budget'), test_budget=cfg.data.get('test_budget'))
