"""Training list of the version 7.3 detector.

Rows are ``(key, path, y, group, source)``. Clips and accounts of the frozen tests
are excluded, external datasets are capped per generator by a stable hash order,
and every clip linked to another by a shared TikTok video id ends in one group.
:func:`build_rows` is pure; :func:`load_sources` and :func:`write_list` do the I/O.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
from dataclasses import dataclass, field

from .v73_config import expand

_VIDEO_ID = re.compile(r'\d{17,20}')


def stable_hash(text):
    """First 32 bits of the MD5 of ``text`` as an integer (order and buckets)."""
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


@dataclass
class Sources:
    """Everything the list is built from, already parsed."""
    items: list[dict]
    votes: dict[str, dict]
    pairs: dict[str, dict]
    test_rows: list[list[str]]
    external: dict[str, dict[str, dict]] = field(default_factory=dict)


def _rejected(votes, key, rejecting):
    return key in votes and any(v['label'] in rejecting for v in votes[key].values())


def _our_rows(src, rejecting, trend_buckets):
    for item in src.items:
        key = item['id']
        if item['set'] == 'ai' and key in src.votes and not _rejected(src.votes, key, rejecting):
            yield key, item['path'], 1, item['group'], 'our AI (approved)'
        if item['set'] == 'live' and not _rejected(src.votes, key, rejecting):
            yield key, item['path'], 0, item['group'], 'our live'
        if item['set'] == 'trend' and not _rejected(src.votes, key, rejecting):
            bucket = stable_hash(key) % trend_buckets
            yield key, item['path'], 0, f"trend:{item['group']}:{bucket}", 'our trend corpus'
    for key, entry in src.pairs.items():
        if entry['dom'] != 'pairs':
            continue
        head = key.split('__')[0]
        at = head.find('t.')
        driver = 'pair:' + (head[at:] if at >= 0 else key)
        y = int(entry['y'])
        yield key, entry['path'], y, driver, 'our copy pairs' if y == 1 else 'our drivers'


def _external_rows(name, manifest, cap, buckets):
    by = collections.defaultdict(list)
    for entry in manifest.values():
        generator = entry.get('generator', '')
        by[(entry['y'], generator)].append((entry['key'], entry['path'], entry['y'], generator))
    totals = collections.Counter()
    for (y, _), rows in by.items():
        totals[y] += len(rows)
    for (y, _), rows in by.items():
        rows = sorted(rows, key=lambda r: stable_hash(r[0]))
        if cap is None:
            n = len(rows)
        elif y == 0:
            n = min(len(rows), cap)
        else:
            n = max(1, cap * len(rows) // max(1, totals[y]))
        for key, path, label, generator in rows[:n]:
            group = f"ext:{name}:{generator or 'real'}:{stable_hash(key) % buckets}"
            yield key, path, label, group, f'ext {name}'


class _UnionFind:
    """Union-find with path halving; the root of a union is the later argument's root."""

    def __init__(self):
        self.parent = {}

    def find(self, a):
        parent = self.parent
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def attach(self, a, b):
        root_b = self.find(b)
        root_a = self.find(a)
        self.parent[root_a] = root_b


def link_groups(rows):
    """Replace each row's group by one shared by all rows linked through a video id."""
    uf = _UnionFind()
    for key, _, _, group, _ in rows:
        for video in _VIDEO_ID.findall(key):
            uf.attach('v' + video, 'g' + group)
    return [(k, p, y, uf.find('g' + g), s) for k, p, y, g, s in rows]


def build_rows(src, rejecting, trend_buckets, caps, buckets):
    """The training rows from parsed sources (pure)."""
    test_accounts = {r[3] for r in src.test_rows}
    test_keys = {r[0] for r in src.test_rows}
    rows = [r for r in _our_rows(src, set(rejecting), trend_buckets)
            if r[0] not in test_keys and r[3] not in test_accounts]
    for name, cap in caps.items():
        rows.extend(_external_rows(name, src.external[name], cap, buckets))
    seen, unique = set(), []
    for row in rows:
        if row[0] not in seen:
            seen.add(row[0])
            unique.append(row)
    return link_groups(unique)


def load_sources(cfg):
    """Read the inputs named in the ``training_list`` section."""
    tl = cfg.training_list

    def load(template):
        with open(expand(template), encoding='utf-8') as handle:
            return json.load(handle)

    test_rows = []
    for template in tl.test_lists:
        with open(expand(template), encoding='utf-8') as handle:
            test_rows += [line.split('\t') for line in handle if line.strip()]
    root = expand(tl.external_root)
    external = {}
    for name in tl.external_caps:
        with open(root / name / 'manifest.json', encoding='utf-8') as handle:
            external[name] = json.load(handle)
    return Sources(load(tl.items), load(tl.votes), load(tl.pairs_manifest), test_rows, external)


def make_rows(cfg):
    tl = cfg.training_list
    return build_rows(load_sources(cfg), tl.rejecting_labels, tl.trend_buckets,
                      tl.external_caps, tl.external_buckets)


def write_list(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(''.join('\t'.join(map(str, r)) + '\n' for r in rows), encoding='utf-8')
    tmp.replace(path)


def read_list(path):
    """Clip list rows: key, path, y, group, source (missing trailing columns are empty)."""
    rows = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                cells = line.rstrip('\n').split('\t')
                rows.append(tuple((cells + [''] * 5)[:5]))
    return rows
