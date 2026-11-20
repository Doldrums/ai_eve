# Contributing

Use a separate environment and install the dependencies needed by your change:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[backbones,pose,dev]'
```

## Repository boundaries

- Keep maintained code files at or below 500 physical lines. Split by
  responsibility; do not compress code or use generated execution to bypass the
  limit.
- `README.md` and `CONTRIBUTING.md` are the only Markdown files in this repository.
- Keep clips, features, model weights, experiment outputs and credentials outside
  the source tree. Paths to them come from `configs/paths.yaml` or the
  `AI_EVE_*` environment variables, never from constants in code.
- The Git ignore policy denies files by default. Add an allowlist entry only for
  a maintained source, configuration or test format.
- Figures for the README live on the `assets` branch, not on `main`.

## Implementation

Code carries no comments. A docstring is one sentence and appears only where the name
does not say enough. Configuration files carry no comments either.

Keep configuration validation, side effects and pure transformations separate.
Feature extractors are pure functions of decoded frames plus a loaded model;
reading videos, caching features and writing results are thin layers around them.

Research claims must refer to recorded measurements. A number in the README names
the test set it comes from and whether that set was frozen before scoring.
Frozen tests are scored once; a model changed after seeing a test result is
reported as post hoc.

Tests use authored, bounded fixtures. A unit test must not require a GPU, a model
download, a video from the dataset or an unpublished local file.

## Verification

```sh
.venv/bin/python scripts/check_repository.py
.venv/bin/python -m pytest tests/unit -q
.venv/bin/python -m build
git diff --check
```

Use concise Conventional Commit messages, for example
`fix: neutral fill for missing blur` or `feat: v7 scoring on a clip list`.
