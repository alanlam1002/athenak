#!/usr/bin/env python3
"""Storage policy (R-299 item 4, user-approved 2026-12-03): keep a run's milestone restarts (every file hard-linked
under <run>/checkpoints/<stage>/, i.e. the stage ends the chain scripts keep) plus the last N restarts (default 3)
in <run>/rst/; everything else in rst/ is a candidate for removal.

Dry run by default: prints what it would remove and the space freed. --delete removes them, and is only to be
used on runs the user has cleared for pruning (memory rule: no deletions of restarts without the user's
go-ahead). Never touches checkpoints/; a file hard-linked into checkpoints/ is kept whatever its age.
    prune_restarts.py RUNDIR [RUNDIR ...] [--keep-last 3] [--delete]"""
import argparse
import glob
import os


def plan(run, keep_last):
    rst = sorted(glob.glob(os.path.join(run, 'rst', '*.rst')))
    milestones = {os.stat(f).st_ino for f in glob.glob(os.path.join(run, 'checkpoints', '*', '*.rst'))}
    keep = set(rst[-keep_last:]) if keep_last > 0 else set()
    drop = [f for f in rst if f not in keep and os.stat(f).st_ino not in milestones]
    return rst, drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--keep-last', type=int, default=3)
    ap.add_argument('--delete', action='store_true')
    a = ap.parse_args()
    tot = 0
    for run in a.runs:
        rst, drop = plan(run, a.keep_last)
        # a file whose last link is in rst/ frees its space; a milestone link would not (excluded above)
        sz = sum(os.stat(f).st_size for f in drop)
        tot += sz
        print(f'{run}: {len(rst)} restarts, {len(drop)} to remove ({sz / 1e12:.3f} TB)')
        for f in drop:
            print(f'  {"rm" if a.delete else "would rm"} {os.path.basename(f)} ({os.stat(f).st_size / 1e9:.1f} GB)')
            if a.delete:
                os.remove(f)
    print(f'total {tot / 1e12:.3f} TB {"freed" if a.delete else "(dry run)"}')


if __name__ == '__main__':
    main()
