# CvT-13 image classification pipeline

DIMER pipeline for **CvT-13** (`microsoft/cvt-13`), a Vision Transformer with convolutional token embeddings and convolutional projections, trained on ImageNet-1k. The pipeline loads the checkpoint only from a digest-verified local snapshot, returns top-k softmax scores over the ImageNet-1k classes, and adds a bounded fine-tuning workflow that replaces the head for a new set of classes, compares it with majority-class and zero-shot baselines, and exports a SafeTensors adapter.

> **The upstream snapshot is pinned** to Hub commit `84e365a5f6a5ca987486abb25f3d8e5265cdc44d` (pinned 2026-09-25). The manifest records every file's byte size and SHA-256, and each LFS digest matched the Hub's record. A Kaggle T4 default-path run on 2026-09-26 completed only after a manual restart (not a one-pass `Run all`); the 2026-10-04 review-fix revision `3a1f3da` ran in one pass with no restart on a fresh Colab Tesla T4 (Colab CLI, 16/16 code cells, 0 errors), and so did the tier C blob `af867bef` (`fb16a40`) and blob `f7c4c28e` (`4f64b3c`) on 2026-10-25, and the blob `113725bd` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (`2deb2e7`) on 2026-10-29 together with a scripted DAT20 refusal, the blob `43455c59` (`2ac2eee`; the current blob on 2026-11-03, history now) on 2026-11-02, also with a scripted DAT20 refusal, the blob `63887a76` (`024fba2`, lock-header text only; the current blob on main) on 2026-11-07, also with a scripted DAT20 refusal, and, on branch `deps/transformers-5.20.2` (transformers 5.20.2), the current blob `7a5d26c1` (`2e08808`) on 2026-12-09, default path only (its epoch 3–5 losses and probe scores differ slightly from the 4.57.6 run, accepted as run-to-run variance); REL12 (hosted BYOD) and REL2 (browser `Run all`) pending (see [Release status](#release-status)).

## Upstream alignment

- Model: `microsoft/cvt-13`
- Revision: `84e365a5f6a5ca987486abb25f3d8e5265cdc44d`
- Upstream weight license: Apache-2.0 (the Hub card; the upstream `microsoft/CvT` code is MIT)
- Upstream task: single-label classification over the 1000 ImageNet-1k classes
- Repository adaptation: bounded gradient fine-tuning of a new head, with the whole network trained by default or the backbone frozen and its BatchNorm statistics held
- Executed artifact: `model.safetensors`; `pytorch_model.bin` and `tf_model.h5` are recorded for provenance, never staged
- Preprocessing: the snapshot's `ConvNextFeatureExtractor` settings (bicubic resize to 256 px, centre crop 224, ImageNet mean/std), re-implemented with torchvision and tested against the Transformers processor
- Tutorial sample: `Cleanlab/cifar-10-subset` at commit `bb5a7aabf1d14d2d1e3e49d0d8f917bda3622f75` (MIT), `frog` and `truck` folders

## Quick start

```python
from PIL import Image
from cvt_classification_pipeline import (
    SAMPLE_CLASSES, CvtPipeline, assign_duplicate_groups, fetch_sample_archive, majority_class,
    read_class_archive, split_dataset,
)

pipe = CvtPipeline.from_pretrained(allow_download=True)   # stages + verifies weights/cvt-13
print(pipe.predict(Image.open("photo.jpg"), top_k=5)["predictions"][0]["top_k"])

info = fetch_sample_archive("data", allow_download=True)             # pinned archive, SHA-256 checked
records = read_class_archive(info["path"], classes=SAMPLE_CLASSES)
records, _summary = assign_duplicate_groups(records)                # copies of one photograph share a group
train, held_out = split_dataset(records, train_fraction=0.7, group_key="group")
adapter = CvtPipeline.from_pretrained(class_names=SAMPLE_CLASSES)
adapter.finetune(train)                                               # 5 epochs, whole network
print(adapter.evaluate(held_out, majority=majority_class(train)))     # accuracy, balanced accuracy, baseline
adapter.save_artifact("outputs/cvt_adapter.safetensors")
```

Install into a Python 3.12 environment that already holds the pinned dependencies with `pip install -e . --no-deps`, and run `pytest` for the offline test suite. No weights or dataset are needed: `tests/test_small_model.py` builds a narrow `CvtForImageClassification` with random weights on 32 px inputs, and the data tests build their own small archives.

## Pinning the snapshot

The snapshot is pinned (see [Upstream alignment](#upstream-alignment)). To move to a newer upstream commit, from the repository root with network access to huggingface.co:

1. Run `python tools/pin_snapshot.py` (or `--revision <commit>`). It resolves `main` to a commit, downloads the four manifest files at that commit into `weights/cvt-13/`, checks each LFS file against the Hub's SHA-256, records the LFS SHA-256 of `pytorch_model.bin` and `tf_model.h5` without downloading them, and writes the commit and digests into the manifest and `MODEL_REVISION`.
2. Commit, then run `python tools/build_notebook.py` and commit the regenerated notebook.
3. Update the commit and digests cited in `README.md`, `MODEL_CARD.md`, `STATUS.md`, `docs/WEIGHTS.md`, `tutorials/README.md` and `docs/release-verification.md`.
4. Run `python tools/validate_release_assets.py` and `pytest`. A new pin invalidates any recorded execution, so the status returns to Candidate until the new commit is run.

## Weights layout

```
weights/cvt-13/
  dimer-base-manifest.json   # modelId, revision, per-file bytes + SHA-256 (4 files + 2 reference files)
  preprocessor_config.json   # committed; ConvNextFeatureExtractor, size 224, crop_pct 0.875
  config.json                # staged; CvtForImageClassification, depths 1-2-10, widths 64-192-384
  model.safetensors          # git-ignored, 80,166,694 bytes; the executed artifact
  README.md                  # staged with the weights
```

## Input ceilings and decision rule

`MIN_IMAGE_SIDE = 8`, `MAX_IMAGE_SIDE = 4096`, `MAX_BATCH = 64`, `NUM_IMAGENET_CLASSES = 1000`, `DEFAULT_TOP_K = 5`. The reported label is the softmax argmax; there is no threshold and no reject option. Adaptation datasets hold up to 5,000 records over 2 to 1,000 classes, with at least 2 images per class. See `MODEL_CARD.md` for what the score means and who owns an abstention rule.

## Tutorials

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/cvt-classification-pipeline/blob/main/tutorials/cvt_classification_colab.ipynb)

`tutorials/cvt_classification_colab.ipynb` is declared `E2E` / `GUIDED` under DIMER Notebook Specification 2.5 and is **standalone** (§4); since 2026-10-04 the tutorial builds its own isolated `uv` Python 3.12.12 environment from the hash-locked `tutorials/requirements-colab.lock.txt` and runs every later cell there, so nothing is installed into the kernel and `Run all` needs no restart (**Linux x86_64 runtimes only**): `tools/build_notebook.py` generates it, and it carries the package modules, the model identity, the manifest and the runtime pins, so it runs without this repository. Its default `Run all` path downloads and verifies the pinned CIFAR-10 subset, groups its 200 duplicate and darkened pairs so that no photograph lands on both sides of the split, measures the majority-class and zero-shot ImageNet baselines, probes a blank and a noise image, fine-tunes, evaluates the held-out split with counts and 95% Wilson intervals (zero-shot is already at ceiling on frog versus truck, and the notebook says so), classifies an unseen split, and exports and reloads the adapter. BYOD image and dataset branches are off by default. See `tutorials/README.md` and `docs/release-verification.md`.

## Release status

**Candidate (2026-12-10, REL14).** On branch `deps/transformers-5.20.2` (transformers 5.20.2, not on main) the current blob `7a5d26c1` (commit `2e08808`) passed its default path on a hosted Colab Tesla T4 on 2026-12-09 (16 code cells, exit 0, 0 errors; Colab CLI `colab exec -f`, not a browser `Run all`). Its zero-shot 58/60 and fine-tuned 60/60 equal the 2026-11-07 transformers 4.57.6 run of `63887a76`; its epoch 3–5 fine-tune losses (0.2957, 0.1753, 0.1746 vs 0.2954, 0.1784, 0.1723) and its adapted-head probe scores differ slightly, which the owner accepted as run-to-run variance (evidence in `docs/release-verification.md`, the 2026-12-09 section). Its scripted DAT20 refusal was not re-run under 5.20.2. REL12 (a hosted BYOD run with an accepted input; release step 7, the BYOD dataset branch, has not been exercised) and REL2 (a browser `Run all`) stay open for this blob.

History (REL14): the blob `63887a76` (`main` at `024fba2`, after the pillow 13 lock-header update; the current blob on main and, on this branch, history since `7a5d26c1`) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-07; 16 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-07; `USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH=/etc/hostname`: exactly one `Refused:` line at cell `cvt_classification-33`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `43455c59` and `113725bd`, are history for it (REL14). It differs from `43455c59` only in lock-header text (`git diff 2ac2eee 024fba2 -- tutorials/cvt_classification_colab.ipynb`): the header of `requirements-colab.lock.txt` and its copy in the install cell now name pillow 13.0.0 instead of 11.3.0, so the install cell's `LOCK_SHA256` changed, and the generator revision stamps moved from `f7942e1cf8f7` to `4aed5c26cb86`; no locked pin changed. REL12 (a hosted BYOD run with an accepted input; release step 7, the BYOD dataset branch, has not been exercised) and REL2 (a browser `Run all`) stay open for this blob.

History (REL14): the blob `43455c59` (`main` at `2ac2eee`, after the 2026-11 lock upgrades; it was the current blob on 2026-11-03) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-02; 16 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-02; `USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH=/etc/hostname`: exactly one `Refused:` line at cell `cvt_classification-33`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `113725bd`, were history for it (REL14). REL12 (a hosted BYOD run with an accepted input; release step 7, the BYOD dataset branch, has not been exercised) and REL2 (a browser `Run all`) stayed open for that blob.

**History (REL14).** The snapshot is pinned (`84e365a`). The default-path execution recorded on 2026-09-26 (Kaggle T4, exact notebook blob `5d9e491cd649`, commit `5e0f03b`, both BYOD branches off) needed a manual restart after the install cell, so it is not a one-pass `Run all` and not promotion evidence. On its seeded split of 60 held-out CIFAR-10 thumbnails, accuracy was 0.9833 for the zero-shot ImageNet mapping and 1.000 for the fine-tuned head (majority baseline 0.500, untrained head 0.250), a one-image difference; unseen accuracy 0.9833; one runtime. That split was not duplicate-aware: 25 of 60 held-out and 19 of 60 unseen images had a pixel-identical copy in train. The 2026-10-04 review-fix revision (uv isolated environment, duplicate-aware split, guided layer) ran in one pass with no restart on a fresh Colab Tesla T4 through the Colab CLI on 2026-10-04 (blob `11fda4dd231a9652`, 16/16 code cells, 0 errors; zero-shot 58/60, fine-tuned 60/60 on the new split, overlapping 95% Wilson intervals, the same counts as the local CPU check); blob `f7c4c28e` (commit `4f64b3c`) did the same on 2026-10-25 (Colab CLI, 16/16 code cells, 127.8 s; zero-shot 58/60, fine-tuned 60/60), and the historical-wording blob `895d5b30` (commit `580e91e`) did the same on 2026-10-25 (Colab CLI, 16/16 code cells, 112.4 s; zero-shot 58/60, fine-tuned 60/60); the blob `113725bd` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (commit `2deb2e7`) did the same on 2026-10-29 (Colab CLI, 16/16 code cells, 339.0 s; zero-shot 58/60, fine-tuned 60/60). REL12 BYOD exercise and a browser `Run all` (REL2) pending before promotion: release step 7 has not been run. Static checks, unit tests and the small-model test do not constitute notebook execution evidence; `docs/release-verification.md` defines the release gate.

The blob `113725bd` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (code commit `b794183`) shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results and `outputs/` files and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); its default path (16/16 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH='/etc/hostname'`: exactly one `Refused:` line at cell `cvt_classification-33`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 on 2026-10-29 (Colab CLI sequential execution, not a browser `Run all`; see `docs/release-verification.md`, "Recorded executions"). The remaining gates then were REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser `Run all`). The hosted runs of earlier blobs, including `895d5b304c36`, are history for it (REL14).

## Documentation

- `MODEL_CARD.md`: MODEL_CARD_SPEC 1.2 card, provenance, input/output contract.
- `docs/WEIGHTS.md`: weight and sample-data provenance, pinning and hosting notes.
- `STATUS.md`: release status.

## Licensing

This repository's code is Apache-2.0 (see `LICENSE`). The converted weights are Apache-2.0 according to the Hub card, the upstream code is MIT, and the tutorial's sample archive is MIT; see `docs/WEIGHTS.md` and `MODEL_CARD.md`.

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
