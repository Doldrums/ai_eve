from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .models.v73_config import expand, load_config
from .models.v73_run import log, training_list

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'configs' / 'v73.yaml'


def lists(cfg, args):
    from .models.v73_lists import build_rows, load_sources, write_list

    rows = build_rows(load_sources(cfg.training_list), cfg.training_list)
    out = Path(args.out) if args.out else expand(cfg.work_dir) / 'train.tsv'
    write_list(rows, out)
    ai = sum(r[2] for r in rows)
    log(f'{len(rows)} clips (AI {ai}, live {len(rows) - ai}), {len({r[3] for r in rows})} groups -> {out}')


def features(cfg, args):
    from .models.v73_features import compute

    compute(training_list(cfg, args.list)[args.part::args.nparts], cfg)


def bank_files(cfg):
    from .latents.tokens import bank_files as files
    from .models.v73_lists import approved_keys, load_sources

    approved = approved_keys(load_sources(cfg.training_list), cfg.training_list.rejecting_labels)
    return files(expand(cfg.latents.bank_tokens), approved)


def bank_codes(cfg):
    from .latents.stages import encode_bank

    codes = encode_bank(bank_files(cfg), expand(cfg.latents.sae), cfg.sae.k, cfg.token_bank.block)
    log(f'{len(codes.keys)} bank clips, {len(codes.x)} tokens')
    return codes


def sae(cfg, args):
    from .latents.stages import sae_stage

    sae_stage(bank_files(cfg), cfg.token_bank.block, cfg.sae, expand(cfg.latents.sae), log)


def families(cfg, args):
    from .latents.stages import families_stage

    result = families_stage(bank_codes(cfg), cfg.families, cfg.sae.n_latents, expand(cfg.latents.families))
    log(f"{result['n_active']} active latents, {len(result['families'])} families")


def bank(cfg, args):
    from .latents.stages import bank_stage, load_families

    families_found = load_families(expand(cfg.latents.families))
    bank_stage(bank_codes(cfg), families_found, cfg.families.motion_bins, expand(cfg.latents.bank))
    log(f'features of {len(families_found)} families -> {expand(cfg.latents.bank)}')


def parser():
    p = argparse.ArgumentParser(prog='ai-eve', description='AI-EVE version 7.3')
    p.add_argument('--config', default=str(DEFAULT_CONFIG), help='training configuration')
    groups = p.add_subparsers(dest='group', required=True)

    v73 = groups.add_parser('v73', help='training list and per-clip inputs').add_subparsers(dest='cmd', required=True)
    c = v73.add_parser('lists', help='build the training list')
    c.add_argument('--out', help='list path (default: train.tsv in the work directory)')
    c.set_defaults(run=lists)
    c = v73.add_parser('features', help='compute the inputs a clip list still lacks')
    c.add_argument('--list', help='clip list (default: train.tsv in the work directory)')
    c.add_argument('--part', type=int, default=0, help='index of this shard')
    c.add_argument('--nparts', type=int, default=1, help='number of shards')
    c.set_defaults(run=features)

    latents = groups.add_parser('latents', help='MTVCrafter latent families').add_subparsers(dest='cmd', required=True)
    for name, run, text in (('sae', sae, 'train the sparse autoencoder on the bank tokens'),
                            ('families', families, 'find the latent families'),
                            ('bank', bank, 'family features and paired tests of the bank clips')):
        latents.add_parser(name, help=text).set_defaults(run=run)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    args.run(load_config(args.config), args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
