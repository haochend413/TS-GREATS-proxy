#!/usr/bin/env python3
"""Disabled compatibility entry point for the former test-distance screener."""


def main():
    raise SystemExit(
        'gap_plot is disabled by the holdout policy: ranking corpora or '
        'validation blocks against test uses the holdout to design the '
        'experiment. Use `run.py gap`, which measures train against validation '
        'without opening test.')


if __name__ == '__main__':
    main()
