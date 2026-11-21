# AI-EVE

**Trend or Slop? AI-Generated Video Forensics from Latents to Pixels.** Code for the AI-EVE detector of generated dance clips.

[![We study AI-generated video where the motion is known](../../raw/assets/01_teaser.png)](#how-ai-eve-works)

AI-EVE answers one question about a clip from the feed: *is it presumably AI-generated?* It reads the raw file in several branches:
a frozen appearance probe, laws of image formation measured in pixels, and families of latents found inside open animation models.
A logistic fusion turns them into one score, and two thresholds frozen in advance turn the score into a verdict.

[How AI-EVE works](#how-ai-eve-works) · [Data](#data) · [Quick start](#quick-start) · [Reproduce](#reproduce) ·
[Training version 7.3](#training-version-73) · [Layout](#layout) · [Contributing](CONTRIBUTING.md)

## How AI-EVE works

[![AI-EVE reads one clip in five branches for the verdict and in one branch for the trend](../../raw/assets/02_framework.png)](#how-ai-eve-works)

[![Families of latents ordered by motion, light and time in five animation models](../../raw/assets/03_latents.png)](#how-ai-eve-works)

**Latent families.** We feed clips through open animation models (MTVCrafter, Wan-Animate-2, SteadyDancer, SCAIL-2, MimicMotion)
and keep 384 tokens of one block at the last denoising step. A TopK sparse autoencoder per model splits the tokens into latents,
and spectral clustering of the latents gives families. A family enters the detector only if it passes a paired test from source to generated copy:
its activity rises in at least 70 % of the pairs, by at least 0.5, with a Benjamini–Hochberg q below 0.05, and the VAE alone does not explain it.
Version 7.3 uses the seven families of MTVCrafter that pass this test, averaged over ten global motion deciles so that a clip's amount of motion does not stand in for the family.

[![A copy is sharper than its source in 60 to 89 % of the pairs](../../raw/assets/04_pixel_laws.png)](#how-ai-eve-works)

**Laws of image formation.** Measured on the person, from DWPose joints: how the edge width of the body changes between high- and low-motion frames
(`ew_hi`, `blur_hilo_ew`, `blur_slope_ew`). A camera blurs a moving limb; a generator often does not.

**Appearance probe.** DINOv3-L blocks 12 and 16 and V-JEPA 2 ViT-L layers 12, 18 and 24, with one linear probe on top.

**Fusion and thresholds.** A logistic regression on the probe score and the branch values.
Missing values are filled with the median of live clips. Inside each cell of source × resolution × person size × duration, both classes get equal total weight,
so neither the dataset of origin nor the file format can carry the label. T1 and T5 are the 90th percentile, over an account bootstrap,
of the 99th and 95th percentiles of out-of-fold live scores.

## Data

[![How FEED is collected and extended](../../raw/assets/05_feed_collection.png)](#data)

FEED pairs a verifiable setup with clips from the feed. A new trend is added from its sound page, new platform clips from an account,
and new copies from an animation model applied to the same sources.

[![FEED is the only dataset that pairs a verifiable setup with clips from the feed](../../raw/assets/06_related_map.png)](#data)

## Quick start

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[backbones,pose]'
export AI_EVE_DATA=/path/to/data AI_EVE_WORK=/path/to/work AI_EVE_MODELS=/path/to/models AI_EVE_WEIGHTS=/path/to/weights
export AI_EVE_DWPOSE=/path/to/dwpose AI_EVE_WAN_VAE=/path/to/wan_vae
```

Clips, features and weights stay outside the source tree; the configurations build every path from these variables.

## Reproduce

```sh
python scripts/reproduce_v7_bench11.py --list /path/to/batch11.tsv
```

```
- AUC 0.999 [0.998, 1.000]
- AI clips above T1: 69 of 72 = 96 %; above T5: 70 = 97 %
- live above T1: 0 of 97 = 0.0 %; above T5: 1 = 1.0 %
```

## Training version 7.3

```sh
ai-eve v73 lists --out $AI_EVE_WORK/v73/train.tsv
ai-eve v73 features --list $AI_EVE_WORK/v73/train.tsv
python scripts/train_v73.py --config configs/v73.yaml
python scripts/score_v73.py --model $AI_EVE_MODELS/model_v73.pkl --list clips.tsv
```

## Layout

```
src/ai_eve/data/        clip lists, video reading
src/ai_eve/features/    DINOv3, V-JEPA 2, DWPose, blur
src/ai_eve/latents/     token banks of animation models, TopK SAE, families, paired tests
src/ai_eve/models/      version 7.3: training list, fusion, thresholds, scoring
scripts/                reproduce_v7_bench11.py, train_v73.py, score_v73.py, check_repository.py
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
