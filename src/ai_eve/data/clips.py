"""Clip lists, TikTok AI labels and the headline split of a test batch."""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass

AI_LABEL = re.compile(r'"(?:aigcLabelType|moderationAigcLabelType)"\s*:\s*"?[0-9]')
LABEL_WINDOW = 60000


def parse_clip_list(text: str) -> list[tuple[str, str]]:
    """Rows of key, tab, video path; further columns are ignored."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split('\t')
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
    """Key prefix without the batch number: slop for AI accounts, live for camera footage."""
    return key.split('.')[0].rstrip('0123456789')


def label_in_page(text: str) -> bool | None:
    """TikTok's AI label of the item in a page dump, or None when the page has no item."""
    start = text.find('"itemStruct"')
    if start < 0:
        return None
    return bool(AI_LABEL.search(text[start:start + LABEL_WINDOW]))


def page_label(pages_dir: str, vid: str) -> bool | None:
    files = sorted(glob.glob(os.path.join(pages_dir, f'{vid}_*.dump')))
    if not files:
        return None
    with open(files[0], errors='ignore') as handle:
        return label_in_page(handle.read())


@dataclass(frozen=True)
class Split:
    ai: list[str]
    live: list[str]
    ai_unlabelled: list[str]
    ai_secondary: list[str]


def headline_split(keys: list[str], labels: dict[str, bool | None], secondary: list[str],
                   test_live: list[str]) -> Split:
    """Labelled clips of the primary AI accounts against unlabelled clips of the test live accounts."""
    sec, test = set(secondary), set(test_live)
    ai = [k for k in keys if kind(k) == 'slop']
    return Split(
        ai=[k for k in ai if labels.get(k) and account(k) not in sec],
        live=[k for k in keys if kind(k) == 'live' and account(k) in test and not labels.get(k)],
        ai_unlabelled=[k for k in ai if not labels.get(k) and account(k) not in sec],
        ai_secondary=[k for k in ai if account(k) in sec],
    )


def load_batch_roles(batch_dir: str) -> tuple[list[str], list[str]]:
    """Secondary AI accounts (keep.json) and test live accounts (roles.json) of a batch."""
    with open(os.path.join(batch_dir, 'keep.json'), encoding='utf-8') as handle:
        keep = json.load(handle)
    with open(os.path.join(batch_dir, 'roles.json'), encoding='utf-8') as handle:
        roles = json.load(handle)
    return list(keep.get('slop_secondary', [])), list(roles['test_live'])
