"""Training list of the version 7.3 detector: rows of key, path, label, group and source."""

from __future__ import annotations

import collections
import hashlib
import json
import re
from dataclasses import dataclass

from .v73_config import expand

_VIDEO_ID = re.compile(r'\d{17,20}')


def stable_hash(text):
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


@dataclass
class Sources:
    clips: list[dict]
    votes: dict[str, dict]
    pairs: dict[str, dict]
    held_out: list[list[str]]
    external: dict[str, dict[str, dict]]


def rejected(votes, key, rejecting):
    return key in votes and any(v['label'] in rejecting for v in votes[key].values())


def own_rows(src, rejecting, trend_buckets):
    for clip in src.clips:
        key, kind = clip['id'], clip['set']
        if rejected(src.votes, key, rejecting):
            continue
        if kind == 'ai' and key in src.votes:
            yield key, clip['path'], 1, clip['group'], 'our AI (approved)'
        elif kind == 'live':
            yield key, clip['path'], 0, clip['group'], 'our live'
        elif kind == 'trend':
            bucket = stable_hash(key) % trend_buckets
            yield key, clip['path'], 0, f"trend:{clip['group']}:{bucket}", 'our trend corpus'
    for key, entry in src.pairs.items():
        if entry['dom'] != 'pairs':
            continue
        head = key.split('__')[0]
        at = head.find('t.')
        y = int(entry['y'])
        driver = 'pair:' + (head[at:] if at >= 0 else key)
        yield key, entry['path'], y, driver, 'our copy pairs' if y == 1 else 'our drivers'


def approved_keys(src, rejecting):
    """Our live and AI clips with a vote and no rejecting label."""
    return {c['id'] for c in src.clips if c['set'] in ('ai', 'live') and c['id'] in src.votes
            and not rejected(src.votes, c['id'], set(rejecting))}


def external_rows(name, manifest, cap, buckets):
    """AI clips capped at ``cap`` per dataset, shared by generator in proportion; live clips capped alike."""
    by_generator = collections.defaultdict(list)
    for entry in manifest.values():
        generator = entry.get('generator', '')
        by_generator[(entry['y'], generator)].append((entry['key'], entry['path'], entry['y'], generator))
    totals = collections.Counter()
    for (y, _), rows in by_generator.items():
        totals[y] += len(rows)
    for (y, _), rows in by_generator.items():
        rows = sorted(rows, key=lambda r: stable_hash(r[0]))
        n = min(len(rows), cap) if y == 0 else max(1, cap * len(rows) // max(1, totals[y]))
        for key, path, label, generator in rows[:n]:
            group = f"ext:{name}:{generator or 'real'}:{stable_hash(key) % buckets}"
            yield key, path, label, group, f'ext {name}'


class UnionFind:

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
        self.parent[self.find(a)] = root_b


def link_groups(rows):
    """Merge the groups of rows that share a video id."""
    uf = UnionFind()
    for key, _, _, group, _ in rows:
        for video in _VIDEO_ID.findall(key):
            uf.attach('v' + video, 'g' + group)
    return [(k, p, y, uf.find('g' + g), s) for k, p, y, g, s in rows]


def build_rows(src, cfg):
    held_accounts = {r[3] for r in src.held_out}
    held_keys = {r[0] for r in src.held_out}
    rows = [r for r in own_rows(src, set(cfg.rejecting_labels), cfg.trend_buckets)
            if r[0] not in held_keys and r[3] not in held_accounts]
    for name, cap in cfg.external_caps.items():
        rows.extend(external_rows(name, src.external[name], cap, cfg.external_buckets))
    seen, unique = set(), []
    for row in rows:
        if row[0] not in seen:
            seen.add(row[0])
            unique.append(row)
    return link_groups(unique)


def read_json(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def read_list(path):
    """Rows of a tab-separated clip list, padded to five columns."""
    with open(path, encoding='utf-8') as handle:
        return [tuple((line.rstrip('\n').split('\t') + [''] * 5)[:5]) for line in handle if line.strip()]


def load_sources(cfg):
    held_out = []
    for path in sorted(expand(cfg.held_out).glob('*.tsv')):
        held_out += read_list(path)
    external = {name: read_json(expand(cfg.external) / name / 'manifest.json') for name in cfg.external_caps}
    return Sources(read_json(expand(cfg.clips)), read_json(expand(cfg.votes)), read_json(expand(cfg.pairs)),
                   held_out, external)


def write_list(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(''.join('\t'.join(map(str, r)) + '\n' for r in rows), encoding='utf-8')
    tmp.replace(path)
