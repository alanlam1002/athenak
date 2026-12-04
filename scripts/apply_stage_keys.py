#!/usr/bin/env python3
"""Apply a stage-action file to an AthenaK deck in place (R-291 addendum: the C1 remnant-only switch).
    apply_stage_keys.py DECK STAGEFILE
STAGEFILE lines: '<block> <key> = <value>' ('#' comments). Each key is replaced inside its <block>; a key absent
from the block is added at the block's end. The previous deck is kept as DECK.pre_<stagefile basename>.
Exit 1 if a block is missing (nothing written)."""
import os, re, shutil, sys

deck, stage = sys.argv[1], sys.argv[2]
want = []
for l in open(stage):
    l = l.split('#', 1)[0].strip()
    if not l:
        continue
    m = re.match(r'(\S+)\s+(\S+)\s*=\s*(.+)$', l)
    if not m:
        sys.exit(f'bad stage line: {l!r}')
    want.append(m.groups())
lines = open(deck).read().split('\n')
blk = None; pos = {}; ends = {}
for i, l in enumerate(lines):
    m = re.match(r'\s*<(\w+)>', l)
    if m:
        blk = m.group(1); ends.setdefault(blk, i); continue
    if blk:
        ends[blk] = i
        m = re.match(r'\s*(\w+)\s*=', l)
        if m: pos[(blk, m.group(1))] = i
tag = os.path.basename(stage)
for b, k, v in want:
    if b not in ends:
        sys.exit(f'{deck}: no <{b}> block for {k}')
new = list(lines); add = {}
for b, k, v in want:
    line = f'{k} = {v}   # stage action {tag}'
    if (b, k) in pos:
        new[pos[(b, k)]] = line
    else:
        add.setdefault(ends[b], []).append(line)
for i in sorted(add, reverse=True):
    new[i + 1:i + 1] = add[i]
shutil.copy2(deck, f'{deck}.pre_{tag}')
open(deck, 'w').write('\n'.join(new))
for b, k, v in want:
    print(f'{deck}: <{b}> {k} = {v}')
