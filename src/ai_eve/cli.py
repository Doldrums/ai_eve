"""Command line of AI-EVE version 7.3: ``ai-eve <group> <command> [options]``.

  v73 lists      training list (our clips, trend corpus, external datasets; test accounts excluded)
  v73 features   missing inputs of a clip list: DINOv3, V-JEPA 2, DWPose + blur, MTVCrafter tokens, families
  v73 props      clip properties (resolution, duration, person size) of a list
  v73 train      fit and freeze the model (same as scripts/train_v73.py)
  v73 score      score a clip list with a frozen model (same as scripts/score_v73.py)
  latents sae | find | clipfeat
                 rebuild the MTVCrafter latent families from a token bank (GPU)

Every command reads configs/v73.yaml (``--config``); paths in it are expanded from
the AI_EVE_* environment variables when a command needs them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .models.v73_config import expand, load_config

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'configs' / 'v73.yaml'


def log(*parts):
    print(time.strftime('%H:%M:%S'), *parts, flush=True)


def work_dir(cfg):
    return expand(cfg.work_dir)


def clip_rows(path):
    """key, path, y, group, source of a tab-separated clip list (missing columns empty)."""
    from .models.v73_lists import read_list

    return read_list(path)


def default_list(cfg, path=None):
    return Path(path) if path else work_dir(cfg) / 'train.tsv'


# ---- training --------------------------------------------------------------------------

def run_lists(cfg, out=None):
    from .models import v73_lists as L

    rows = L.make_rows(cfg)
    out = default_list(cfg, out)
    L.write_list(rows, out)
    ai = sum(int(r[2]) for r in rows)
    log(f'{len(rows)} clips (AI {ai}, live {len(rows) - ai}), {len({r[3] for r in rows})} groups -> {out}')
    return rows


def run_features(cfg, rows, stages, device='cuda', workers=16):
    from .models import v73_features as F

    F.run(rows, cfg, stages, device, workers)


def block_tables(blocks, inputs, latent):
    from .models import v73_inputs as I

    tables = {}
    for name in blocks:
        if name == 'blur':
            tables[name] = I.BlurTable(inputs)
        elif name == 'rhythm':
            tables[name] = I.RhythmTable(inputs)
        elif name == 'lat_mtv':
            tables[name] = latent
        else:
            raise SystemExit(f'no inputs for block {name} in this configuration')
    return tables


def run_train(cfg, rows, out=None, workers=16):
    """Fit on the usable rows, freeze into ``out`` (default <work_dir>/model); return the sha256."""
    from .models import v73
    from .models import v73_inputs as I

    probe = I.ProbeFeatures(cfg.inputs)
    latent = I.LatentTable(cfg.inputs.latents, cfg.gate)
    props = I.load_props(rows, cfg.inputs, work_dir(cfg) / 'props.json', workers=workers)
    keep = v73.usable(rows, probe, latent, props)
    log(f'clips with probe + latents {len(keep)} of {len(rows)}; families {len(latent.families)}')
    table = v73.assemble(keep, probe, block_tables(cfg.model.blocks, cfg.inputs, latent), props,
                         cfg.model.resolutions)
    model, oof = v73.build(table, cfg.model, {'mtv': latent.families}, version=cfg.version)
    out = Path(out) if out else work_dir(cfg) / 'model'
    sha = v73.freeze(model, table, oof, out)
    print((out / 'SUMMARY.txt').read_text(encoding='utf-8'))
    return sha


def run_score(cfg, model_path, rows, out, expected_sha=None):
    """Scores, verdicts and the clips that could not be scored -> JSON at ``out``."""
    from .models import v73
    from .models import v73_inputs as I

    model, sha = v73.load_frozen(Path(model_path), expected_sha)
    probe = I.ProbeFeatures(cfg.inputs)
    latent = I.LatentTable(cfg.inputs.latents, cfg.gate)
    if [int(i) for i in latent.families] != list(model['families'].get('mtv', [])):
        raise SystemExit('the gated families of this configuration differ from the frozen model')
    ready = [r for r in rows if probe.has(r[0])]
    missing = [r[0] for r in rows if not probe.has(r[0])]
    tables = block_tables(model['blocks'], cfg.inputs, latent)
    scores = np.zeros(0)
    if ready:
        probe_x = np.stack([probe.get(r[0]) for r in ready])
        values = {n: np.array([t.get(r[0]) for r in ready], float) for n, t in tables.items()}
        scores = v73.score(model, probe_x, values)
    labels = v73.verdict(scores, model['T1'], model['T5'])
    result = dict(model_sha256=sha, T1=model['T1'], T5=model['T5'], without_probe_features=missing,
                  scores={r[0]: dict(score=float(s), verdict=v, latents=r[0] in latent)
                          for r, s, v in zip(ready, scores, labels)})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding='utf-8')
    counts = {v: labels.count(v) for v in ('AI (1 %)', 'AI (5 %)', 'not flagged')}
    log(f'scored {len(ready)} of {len(rows)} clips ({len(missing)} without probe features): {counts} -> {out}')
    return result


# ---- commands --------------------------------------------------------------------------

def cmd_lists(cfg, args):
    run_lists(cfg, args.out)


def cmd_features(cfg, args):
    rows = clip_rows(default_list(cfg, args.list))[args.part::args.nparts]
    run_features(cfg, rows, args.stages, args.device, args.workers)


def cmd_props(cfg, args):
    from .models.v73_inputs import load_props

    rows = clip_rows(default_list(cfg, args.list))
    props = load_props(rows, cfg.inputs, work_dir(cfg) / 'props.json', workers=args.workers)
    log(f'properties of {sum(r[0] in props for r in rows)} of {len(rows)} clips')


def cmd_train(cfg, args):
    sha = run_train(cfg, clip_rows(default_list(cfg, args.list)), args.out, args.workers)
    log(f'model sha256 {sha}')


def cmd_score(cfg, args):
    rows = clip_rows(args.list)
    if not args.no_features:
        run_features(cfg, rows, args.stages, args.device, args.workers)
    out = args.out or work_dir(cfg) / f'scores_{Path(args.list).stem}.json'
    run_score(cfg, args.model, rows, out, args.sha)


def _bank_codes(cfg, args):
    from .latents import stages, tokens
    from .latents.sae import load_sae
    from .models.v73_lists import load_sources

    model, mu, sd = load_sae(Path(args.sae), cfg.sae.k, args.device)
    if args.listing:
        with open(args.listing, encoding='utf-8') as handle:
            files = tokens.bank_files(args.bank, listing=json.load(handle))
    else:
        src = load_sources(cfg)
        files = tokens.bank_files(args.bank, tokens.approved_keys(src.items, src.votes,
                                                                  cfg.training_list.rejecting_labels))
    codes = stages.encode_bank(files, model, mu, sd, cfg.token_bank.block, args.device)
    log('bank clips', {k: int((codes.kinds == k).sum()) for k in sorted(set(codes.kinds.tolist()))},
        'tokens', len(codes.x))
    return codes


def cmd_sae(cfg, args):
    from .latents.stages import train_sae_stage

    train_sae_stage(args.bank, cfg.token_bank.block, cfg.sae, Path(args.out), args.device, log=log)


def cmd_find(cfg, args):
    from .latents.stages import find_stage

    result = find_stage(_bank_codes(cfg, args), cfg.families, cfg.sae.n_latents, Path(args.out))
    log(f"active latents {result['n_active']}, families {len(result['families'])} -> {args.out}")


def cmd_clipfeat(cfg, args):
    from .latents.families import family_gate
    from .latents.stages import clipfeat_stage, load_families

    record = clipfeat_stage(_bank_codes(cfg, args), load_families(args.families),
                            cfg.families.motion_bins, Path(args.out))
    kept = family_gate(record['mgen_shift'], record['mgen_up'], record['mgen_q'], record['mvae_q'],
                       record['fire_copy'], cfg.gate)
    log(f"clip features {record['feat'].shape}; families kept by the gate {np.where(kept)[0].tolist()}")


# ---- parser ----------------------------------------------------------------------------

def _stages(text):
    from .models.v73_features import STAGES

    stages = tuple(s for s in text.split(',') if s)
    if set(stages) - set(STAGES):
        raise argparse.ArgumentTypeError(f'stages are {",".join(STAGES)}')
    return stages


def add_feature_options(c):
    from .models.v73_features import STAGES

    c.add_argument('--stages', type=_stages, default=STAGES, help=f'comma list of {",".join(STAGES)}')
    c.add_argument('--device', default='cuda')
    c.add_argument('--workers', type=int, default=16)


def parser():
    p = argparse.ArgumentParser(prog='ai-eve', description=__doc__.split('\n')[0])
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    groups = p.add_subparsers(dest='group', required=True)

    v = groups.add_parser('v73', help='version 7.3').add_subparsers(dest='cmd', required=True)
    c = v.add_parser('lists', help='build the training list')
    c.add_argument('--out', help='default <work_dir>/train.tsv')
    c.set_defaults(run=cmd_lists)
    c = v.add_parser('features', help='compute the missing inputs of a clip list')
    c.add_argument('--list', help='default <work_dir>/train.tsv')
    c.add_argument('--part', type=int, default=0)
    c.add_argument('--nparts', type=int, default=1)
    add_feature_options(c)
    c.set_defaults(run=cmd_features)
    c = v.add_parser('props', help='clip properties of a list')
    c.add_argument('--list')
    c.add_argument('--workers', type=int, default=16)
    c.set_defaults(run=cmd_props)
    c = v.add_parser('train', help='fit and freeze the model')
    c.add_argument('--list')
    c.add_argument('--out', help='model directory (default <work_dir>/model)')
    c.add_argument('--workers', type=int, default=16)
    c.set_defaults(run=cmd_train)
    c = v.add_parser('score', help='score a clip list with a frozen model')
    add_score_options(c)
    c.set_defaults(run=cmd_score)

    t = groups.add_parser('latents', help='rebuild the latent families').add_subparsers(dest='cmd', required=True)
    c = t.add_parser('sae', help='train the TopK SAE on a token bank')
    c.add_argument('--bank', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--device', default='cuda')
    c.set_defaults(run=cmd_sae)
    for name, run in (('find', cmd_find), ('clipfeat', cmd_clipfeat)):
        c = t.add_parser(name)
        c.add_argument('--bank', required=True)
        c.add_argument('--sae', required=True)
        c.add_argument('--listing', help='JSON list of bank file names instead of a directory scan')
        c.add_argument('--out', required=True)
        c.add_argument('--device', default='cuda')
        if name == 'clipfeat':
            c.add_argument('--families', required=True)
        c.set_defaults(run=run)
    return p


def add_score_options(c):
    c.add_argument('--model', required=True)
    c.add_argument('--list', required=True, help='key <tab> path list')
    c.add_argument('--sha', help='expected sha256 prefix of the model file')
    c.add_argument('--out', help='default <work_dir>/scores_<list name>.json')
    c.add_argument('--no-features', action='store_true', help='score from existing inputs only')
    add_feature_options(c)


def main(argv=None):
    args = parser().parse_args(argv)
    args.run(load_config(args.config), args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
