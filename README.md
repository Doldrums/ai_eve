# AI-EVE

**Trend or Slop? AI-Generated Video Forensics from Latents to Pixels.** Code for the AI-EVE detector of generated dance clips.

AI-EVE answers one question about a clip from the feed: *is it presumably AI-generated?* It reads the raw file in several branches:
a frozen appearance probe, laws of image formation measured in pixels, and families of latents found inside open animation models.
A logistic fusion turns them into one score, and two thresholds frozen in advance turn the score into a verdict.

[![AI-EVE reads one clip in five branches for the verdict and one branch for the trend](../../raw/assets/11_aieve_framework.png)](#how-ai-eve-works)

[Results](#results) · [How AI-EVE works](#how-ai-eve-works) · [Quick start](#quick-start) ·
[Training version 7.3](#training-version-73) · [Layout](#layout) · [Contributing](CONTRIBUTING.md)

## Results

Each test set is a set of clips from accounts that no version saw in training. The thresholds come from training only:
T1 lets through 1 % of live clips and T5 lets through 5 %. The rule for every test is written down and hashed before any clip is scored.

| Version | Test set | AUC | AI above T1 | Live above T1 / T5 | Frozen in advance |
| --- | --- | --- | --- | --- | --- |
| 7.3 | batch 14: 97 AI clips of 13 accounts, 1,181 live clips of 113 accounts | in progress | | | no |
| 7.3 | batch 11 | in progress | | | no |

Batches 11 and 14 stay test sets. Their numbers for version 7.3 are checks after the test, not frozen tests. AIGVDBench is held out of all training as the next frozen test.

## How AI-EVE works

[![Families of latents ordered by motion, light and time in five animation models](../../raw/assets/09_latent_manifolds.png)](#latent-families)

**Latent families.** We feed clips through open animation models (MTVCrafter, Wan-Animate-2, SteadyDancer, SCAIL-2, MimicMotion)
and keep 384 tokens of one block at the last denoising step. A TopK sparse autoencoder per model splits the tokens into latents,
and spectral clustering of the latents gives families. A family enters the detector only if it passes a paired test from source to generated copy:
its activity rises in at least 70 % of the pairs, by at least 0.5, with a Benjamini–Hochberg q below 0.05, and the VAE alone does not explain it.
Version 7.3 uses the seven families of MTVCrafter that pass this test, averaged over ten global motion deciles so that a clip's amount of motion does not stand in for the family.

[![A copy is sharper than its source in 60 to 89 % of the pairs](../../raw/assets/10_pixel_laws.png)](#pixel-laws)

**Laws of image formation.** Measured on the person, from DWPose joints: how the edge width of the body changes between high- and low-motion frames
(`ew_hi`, `blur_hilo_ew`, `blur_slope_ew`). A camera blurs a moving limb; a generator often does not.

**Appearance probe.** DINOv3-L blocks 12 and 16 and V-JEPA 2 ViT-L layers 12, 18 and 24, with one linear probe on top.

**Fusion and thresholds.** A logistic regression on the probe score and the branch values.
Missing values are filled with the median of live clips. Inside each cell of source × resolution × person size × duration, both classes get equal total weight,
so neither the dataset of origin nor the file format can carry the label. T1 and T5 are the 90th percentile, over an account bootstrap,
of the 99th and 95th percentiles of out-of-fold live scores.

## Quick start

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[backbones,pose]'
cp configs/paths.yaml configs/paths.local.yaml   # set the weights, data and cache directories
```

Weights are not in the source tree. They live in a separate directory, `ai_eve_weights/`, with a `SHA256SUMS` file;
point `AI_EVE_WEIGHTS` at it or set `weights:` in `configs/paths.yaml`.

## Training version 7.3

```sh
# 1. training list: our clips, the trend corpus and six external datasets, test accounts excluded
ai-eve v73 lists --out $AI_EVE_WORK/v73/train.tsv
# 2. inputs per clip: DINOv3, V-JEPA 2, DWPose + blur, MTVCrafter token bank -> latent families
ai-eve v73 features --list $AI_EVE_WORK/v73/train.tsv
# 3. fit, freeze (pickle + sha256) and score
python scripts/train_v73.py --config configs/v73.yaml
python scripts/score_v73.py --model $AI_EVE_MODELS/model_v73.pkl --list clips.tsv
```

## Layout

```
src/ai_eve/data/        clip lists, video reading
src/ai_eve/features/    DINOv3, V-JEPA 2, DWPose, blur
src/ai_eve/latents/     token banks of animation models, TopK SAE, families, paired tests
src/ai_eve/models/      version 7.3: training list, fusion, thresholds, scoring
scripts/                train_v73.py, score_v73.py, check_repository.py
configs/                paths and training settings
tests/unit/             tests on small authored fixtures, no GPU and no downloads
```

## Citation

```bibtex
@inproceedings{kharlamova2027trendorslop,
  title  = {Trend or Slop? {AI}-Generated Video Forensics from Latents to Pixels},
  author = {Kharlamova, Arina},
  year   = {2027}
}
```
