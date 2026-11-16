"""Clip lists, TikTok AI labels and the headline split of a benchmark batch.

A clip key is ``<kind><batch>.<account>.<video id>``, for example
``slop11.bianca_virtual_ia.7636136996468968725`` (kind ``slop`` = AI account,
``live`` = camera footage).
"""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass

AIGC_LABEL = re.compile(r'"(?:aigcLabelType|moderationAigcLabelType)"\s*:\s*"?[0-9]')
LABEL_WINDOW = 60000


def parse_clip_list(text: str) -> list[tuple[str, str]]:
    """Rows ``key <tab> path [<tab> ...]`` -> [(key, path)]; blank lines are skipped."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.rstrip('\n').split('\t')
        if len(parts) < 2:
            raise ValueError(f'clip list row needs key and path: {line!r}')
        rows.append((parts[0], parts[1]))
    return rows


def read_clip_list(path: str) -> list[tuple[str, str]]:
    with open(path, encoding='utf-8') as handle:
        return parse_clip_list(handle.read())


def account(key: str) -> str:
    return key.split('.')[1]


def video_id(key: str) -> str:
    return key.rsplit('.', 1)[1]


def kind(key: str) -> str:
    """``slop`` or ``live`` (the batch number is stripped)."""
    return key.split('.')[0].rstrip('0123456789')


def label_in_page(text: str) -> bool | None:
    """TikTok's AI-generated label of the item in a page dump; None if the item is absent."""
    start = text.find('"itemStruct"')
    if start < 0:
        return None
    return bool(AIGC_LABEL.search(text[start:start + LABEL_WINDOW]))


def page_label(pages_dir: str, vid: str) -> bool | None:
    """Read the first page dump of a video id (side effect); None if there is no dump."""
    files = sorted(glob.glob(os.path.join(pages_dir, f'{vid}_*.dump')))
    if not files:
        return None
    with open(files[0], errors='ignore') as handle:
        return label_in_page(handle.read())


@dataclass(frozen=True)
class Split:
    """Headline sets of a frozen test. ``ai``: AI accounts, labelled clips, secondary
    accounts excluded; ``live``: test live accounts, unlabelled clips."""
    ai: list[str]
    live: list[str]
    ai_unlabelled: list[str]
    ai_secondary: list[str]


def headline_split(keys: list[str], labels: dict[str, bool | None], secondary: list[str],
                   test_live: list[str]) -> Split:
    sec, test = set(secondary), set(test_live)
    slop = [k for k in keys if kind(k) == 'slop']
    return Split(
        ai=[k for k in slop if labels.get(k) and account(k) not in sec],
        live=[k for k in keys if kind(k) == 'live' and account(k) in test and not labels.get(k)],
        ai_unlabelled=[k for k in slop if not labels.get(k) and account(k) not in sec],
        ai_secondary=[k for k in slop if account(k) in sec],
    )


def load_bench_meta(keep_path: str, roles_path: str) -> tuple[list[str], list[str]]:
    """(secondary AI accounts, test live accounts) of a batch."""
    with open(keep_path, encoding='utf-8') as handle:
        keep = json.load(handle)
    with open(roles_path, encoding='utf-8') as handle:
        roles = json.load(handle)
    return list(keep.get('slop_secondary', [])), list(roles['test_live'])
