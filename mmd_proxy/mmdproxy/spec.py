"""How a train/val/test triple is written down.

One selector shape for all three parts of an experiment:

    ["ETTh1", "OT", "0:8"]      dataset, channel, block range [0, 8)
    ["ETTh1", 6, "9:10"]        channel by index
    ["ETTh1", "OT", 9]          a single block — shorthand for "9:10"
    ["ETTh1", "OT"]             the whole series
    "ETTh1:OT:0:8"              the same thing on a command line
    "ETTh1:OT@0.5"              a mixture weight, read only by a mixed train set

Every series is cut into `n_blocks` equal chronological blocks and a selector
names a half-open range of them, so `0:8`, `8:9` and `9:10` tile a 10-block
series without overlapping. That is the property that makes a train/val/test
triple checkable by intersection rather than by convention.
"""

import collections
import json
import re

Sel = collections.namedtuple('Sel', 'data channel start end weight')


def parse_span(text, what='span'):
    """'0:8' -> (0, 8) | '8' -> (8, 9) | ':8' -> (0, 8) | '8:' -> (8, None).

    `None` on either side means "to the edge of the series" and is resolved once
    the series is loaded and its block count is known.
    """
    if text is None or text == '':
        return (None, None)
    if isinstance(text, (list, tuple)):
        if len(text) != 2:
            raise SystemExit(f'{what} {text!r}: expected [start, end]')
        a, b = text
        return (None if a in (None, '') else int(a),
                None if b in (None, '') else int(b))
    if isinstance(text, int):
        return (int(text), int(text) + 1)
    text = str(text).strip()
    if ':' not in text:
        try:
            k = int(text)
        except ValueError:
            raise SystemExit(f'{what} {text!r}: expected START:END (end exclusive), '
                             'a single block index, or "" for the whole series')
        return (k, k + 1)
    a, _, b = text.partition(':')
    try:
        return (None if a.strip() == '' else int(a),
                None if b.strip() == '' else int(b))
    except ValueError:
        raise SystemExit(f'{what} {text!r}: START and END must be integers')


def parse_sel(text, what='selector'):
    """Any of the written forms above -> Sel(data, channel, start, end, weight)."""
    weight = 1.0
    if isinstance(text, dict):
        if 'data' not in text or 'channel' not in text:
            raise SystemExit(f'{what} {text!r} needs both "data" and "channel"')
        a, b = parse_span(text.get('blocks', text.get('split', '')), what)
        return Sel(str(text['data']), str(text['channel']), a, b,
                   float(text.get('weight', 1.0)))
    if isinstance(text, (list, tuple)):
        if not 2 <= len(text) <= 4:
            raise SystemExit(f'{what} {text!r}: expected [dataset, channel] or '
                             '[dataset, channel, "start:end"]')
        span = text[2] if len(text) > 2 else ''
        if len(text) == 4:
            weight = float(text[3])
        a, b = parse_span(span, what)
        return Sel(str(text[0]), str(text[1]), a, b, weight)

    body, _, w = str(text).partition('@')
    if w:
        try:
            weight = float(w)
        except ValueError:
            raise SystemExit(f'{what} {text!r}: weight {w!r} is not a number')
    parts = body.split(':')
    if len(parts) < 2:
        raise SystemExit(
            f'{what} {text!r}: expected DATASET:CHANNEL[:START[:END]], e.g. '
            'ETTh1:OT:0:8. The channel is required — every part of an experiment '
            'must be one channel wide or they would not share an input dimension.')
    data, channel = parts[0].strip(), parts[1].strip()
    if not data or not channel:
        raise SystemExit(f'{what} {text!r}: empty dataset or channel')
    if len(parts) == 2:
        a, b = None, None
    elif len(parts) == 3:
        a, b = parse_span(parts[2], what)
    elif len(parts) == 4:
        a, b = parse_span(':'.join(parts[2:]), what)
    else:
        raise SystemExit(f'{what} {text!r}: too many ":" fields')
    if weight <= 0:
        raise SystemExit(f'{what} {text!r}: weight must be > 0')
    return Sel(data, channel, a, b, weight)


def parse_train(spec):
    """The training set -> [Sel, ...].

    One selector, or several joined into a mixture whose window budget is split
    between them by weight. Written as a list of selectors in a config file, or
    as "A+B" on a command line.
    """
    if spec is None:
        raise SystemExit('no training set given')
    # The ambiguous case is a list, which is either *one* selector written as
    # [dataset, channel, range] or a *list* of selectors. It is read as a list
    # when its entries are themselves lists or dicts, or when its first entry is
    # a string carrying a ":" — a bare dataset name never does and a selector
    # string always does, so the two shapes cannot collide.
    if isinstance(spec, (list, tuple)) and spec:
        if all(isinstance(x, (list, tuple, dict)) for x in spec):
            return [parse_sel(x, 'train') for x in spec]
        if isinstance(spec[0], str) and (':' in spec[0] or '+' in spec[0]):
            return [s for x in spec for s in parse_train(x)]
        return [parse_sel(spec, 'train')]
    if isinstance(spec, dict):
        return [parse_sel(spec, 'train')]
    sels = [parse_sel(s, 'train') for s in str(spec).split('+') if s.strip()]
    if not sels:
        raise SystemExit(f'train {spec!r} is empty')
    return sels


def resolve_span(sel, n_blocks, what='selector'):
    """(start, end) clipped to a real series, with the open ends filled in."""
    a = 0 if sel.start is None else sel.start
    b = n_blocks if sel.end is None else sel.end
    if a < 0:
        a += n_blocks
    if b < 0:
        b += n_blocks
    if not (0 <= a < b <= n_blocks):
        raise SystemExit(
            f'{what} {sel.data}:{sel.channel} block range [{a},{b}) is not inside '
            f'[0,{n_blocks}) — the series is cut into {n_blocks} blocks, start '
            'inclusive and end exclusive.')
    return a, b


def span_label(a, b):
    """'P8' for one block, 'P0-P7' for a range — how a selector is named on plots."""
    return f'P{a}' if b - a == 1 else f'P{a}-P{b - 1}'


def sel_name(sel):
    """dataset:channel[:start:end] — the default label for a selector."""
    base = f'{sel.data}:{sel.channel}'
    if sel.start is None and sel.end is None:
        return base
    return f'{base}:{"" if sel.start is None else sel.start}:' \
           f'{"" if sel.end is None else sel.end}'


def train_name(sels):
    return '+'.join(sel_name(s) for s in sels)


def slug(name):
    """A filesystem-safe version of a name, for run directories."""
    return re.sub(r'[^A-Za-z0-9._-]+', '-', str(name)).strip('-') or 'x'


def experiment_slug(train_sels, val, test, n_blocks):
    """A directory name that says what the experiment measures.

    Built only from the geometry — train corpus, val block, test block — so
    re-running the same triple lands back in the folder that already holds its
    results and extends them, and a *different* triple can never quietly merge
    into it.
    """
    def lab(sel, what):
        return span_label(*resolve_span(sel, n_blocks, what))

    tr = '+'.join(f'{s.data}-ch{s.channel}-{lab(s, "train")}' for s in train_sels)
    return slug(f'{tr}__val_{val.data}-ch{val.channel}-{lab(val, "val")}'
                f'__test_{test.data}-ch{test.channel}-{lab(test, "test")}')


def load_study(path):
    """{"train": ..., "val": ..., "test": ...} from a JSON file."""
    with open(path) as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise SystemExit(f'{path}: expected a JSON object')
    return cfg
