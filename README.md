# PRISM v2: Visible–Infrared Person Re-Identification on SYSU-MM01

PRISM v2 is a cross-modality person re-identification model.
- **Task:** match a person seen by an **infrared (IR)** camera at night with images of the same person from **visible (RGB)** cameras.
- **Backbone:** CLIP ViT-B/16.
- **Additions on top of the backbone:**
  - modality-specific patch stems;
  - frequency-band "PRSE" experts;
  - body-stripe descriptors;
  - CLIP-ReID-style identity text anchors;
  - a spectral curriculum that re-lights images across modalities;
  - a gated cross-modal relational teacher.

This repository contains everything needed to reproduce the **final reported model**: the training pipeline, the evaluation protocol, and the scripts that produced the CMC curve, rank-list figure and inference-cost numbers.

---

## 1. Final results (SYSU-MM01)

All numbers use the following setup:
- the **last training epoch**; no epoch was chosen on the test set;
- the standard SYSU-MM01 protocol: IR query → RGB gallery, single-shot gallery, **mean of 10 random gallery trials**;
- the rule that cam3 queries ignore cam2 gallery images.

The **plain** row is the headline result. Flip test-time augmentation and k-reciprocal re-ranking are post-processing steps, so they are reported as separate rows.

### Final model: 50 epochs (30 planned + 20 continued)

| Setting | Search | Rank-1 | Rank-5 | Rank-10 | Rank-20 | mAP | mINP |
|---|---|---|---|---|---|---|---|
| **Plain (headline)** | All-search | **67.55** | 90.97 | 96.00 | 98.64 | **64.76** | 50.98 |
| **Plain (headline)** | Indoor-search | **74.31** | 93.99 | 97.63 | 99.26 | **78.94** | 75.41 |
| + Flip | All-search | 68.08 | 91.33 | 96.19 | 98.76 | 65.35 | 51.74 |
| + Flip | Indoor-search | 74.57 | 94.23 | 97.74 | 99.29 | 79.30 | 75.85 |
| + Flip + re-ranking | All-search | **82.71** | 96.13 | 97.98 | 99.26 | **80.14** | 70.30 |
| + Flip + re-ranking | Indoor-search | **87.34** | 96.35 | 98.32 | 99.37 | **89.39** | 87.48 |

Re-ranking is k-reciprocal re-ranking (Zhong et al., CVPR 2017) with the standard values k1 = 20, k2 = 6 and λ = 0.3. These values were not tuned.

### Pre-planned 30-epoch schedule (for reference)

The 30-epoch schedule was fixed before training. The extension to 50 epochs was decided **after** seeing the epoch-30 test results, so both rows are reported, and the 50-epoch model should be described as "30 + 20 continued epochs".

| Setting | All R1 | All mAP | Indoor R1 | Indoor mAP |
|---|---|---|---|---|
| Plain, epoch 30 | 66.24 | 63.43 | 73.04 | 77.79 |
| Plain, epoch 50 | 67.55 | 64.76 | 74.31 | 78.94 |
| + Flip + re-ranking, epoch 30 | 82.22 | 79.46 | 87.84 | 89.60 |
| + Flip + re-ranking, epoch 50 | 82.71 | 80.14 | 87.34 | 89.39 |

### How the model evolved (plain, 10 trials, final epoch of each run)

| Model | All R1 | All mAP | Indoor R1 | Indoor mAP |
|---|---|---|---|---|
| Baseline: two-stem ResNet-50, ID + triplet (20 epochs) | 41.16 | 35.81 | 42.68 | 49.47 |
| PRISM on ResNet-50 (gated teacher + hetero-centre loss) | 47.49 | 41.20 | 49.90 | 56.64 |
| PRISM on CLIP ViT-B/16 (60 epochs, over-fitted after ~15) | 59.25 | 59.83 | 65.25 | 72.33 |
| **PRISM v2 (this repo, 50 epochs)** | **67.55** | **64.76** | **74.31** | **78.94** |

Only the PRISM v2 code is included here. The earlier rows give context for the design choices.

Machine-readable results:
- [`results/final_results_epoch50.json`](results/final_results_epoch50.json)
- [`results/prism_v2_cmc_epoch50.json`](results/prism_v2_cmc_epoch50.json): the full rank-1 to rank-20 CMC for all three settings.

---

## 2. Figures

### CMC curve, rank 1–20 (flip + re-ranking, epoch 50)

![CMC curve](results/figures/prism_v2_cmc_flip_rerank_epoch50.png)

| Rank | 1 | 2 | 3 | 4 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|---|---|
| All-search | 82.70 | 91.74 | 94.06 | 95.34 | 96.13 | 97.98 | 98.78 | 99.26 |
| Indoor-search | 87.34 | 93.16 | 94.76 | 95.66 | 96.35 | 98.32 | 99.02 | 99.37 |

### Top-10 retrieval for 5 random queries (flip + re-ranking, epoch 50)

![Rank list](results/figures/prism_v2_rank_list_flip_rerank_epoch50.jpg)

How to read the figure:
- **Queries:** 3 IR queries (IR → RGB gallery) and 2 RGB queries (RGB → IR gallery), with random seed 7391.
- **Gallery:** all test images of the other modality.
- **Borders:** a green border means the result is the same identity as the query; red means a different identity.
- **Distance:** `d` is the re-ranked distance; lower means closer.

---

## 3. Method

```
                  ┌────────────── training only ───────────────┐
RGB / IR image ─► modality-specific patch embedding (RGB stem | IR stem)
   288×144        + CLS + interpolated position embedding (18×9 grid)
                  ▼
           CLIP ViT-B/16 blocks 1–4 ─► PRSE ─► blocks 5–8 ─► PRSE ─► blocks 9–12  (stochastic depth 0.1)
                  ▼
     ┌────────────┴─────────────┬───────────────────────────┐
  global CLS ─► BNNeck      4 horizontal stripes ─► BNNeck   part tokens ─► PID teacher (RGB×IR pairs)
     │            │               │                              │
     │            └─ ID head      └─ ID head ×4                  └─ relational distillation (gated)
     └─► CLIP visual projection ─► i2t loss against fixed identity text anchors

Test descriptor = [global BN, stripe BNs / 4]  →  3840-d, L2-normalised, cosine distance
```

### Components

| Component | What it does | Where |
|---|---|---|
| **CLIP ViT-B/16 backbone** | Pretrained `openai/clip-vit-base-patch16` image encoder. Position embeddings are interpolated to the 18×9 patch grid of 288×144 inputs. | `p3b_model.py` |
| **Modality-specific patch stems** | Separate patch-embedding convolutions for RGB and IR, both initialised from CLIP. The transformer is shared. | `PRISMv2.embed` |
| **PRSE (part-routed spectral experts)** | A residual block on the patch-token map after blocks 4 and 8. It splits a q·k product into 4 learnable radial frequency bands (rFFT2 → band masks → irFFT2). Soft part prototypes route the band gates per body part, and the block starts as an identity mapping. | `p3a_modules.py` |
| **Multi-granularity descriptor** | Global CLS plus 4 horizontal stripes, each with its own BNNeck and ID classifier. Stripes are weighted 1/4 in the test descriptor (TransReID convention). | `PRISMv2.forward` |
| **Identity text anchors** (CLIP-ReID style) | *Stage 1:* learn one prompt, "A photo of a X X X X person.", per training identity with the frozen CLIP text encoder on frozen image features (RGB and IR). *Stage 2:* pull both RGB and IR features to the same modality-free text anchor (i2t loss). | `p3b_model.py` (`IDPrompt`), `p6_text_stage1.py` |
| **BSC: bidirectional spectral curriculum** | Swaps low-frequency Fourier amplitude between modalities, keeping phase (structure). This produces an "RGB lit like IR" view and an "IR lit like RGB" view. The bridging strength grows over the first 15 epochs, and a symmetric-KL loss makes the original and bridged views predict the same identity. | `p3a_modules.py` |
| **Gated PID teacher** | A 2-block bidirectional cross-attention teacher scores all RGB×IR pairs in a batch from part tokens. Its ranking is distilled into the student's cosine similarities with listwise KL, **only when the teacher's top-1 accuracy in that batch is ≥ 0.5**. This gate prevents a constant-output teacher from flattening the student. | `p3a_modules.py`, `p4_losses_eval.py` |
| **Hetero-centre triplet** | Per identity, the RGB centre and IR centre must be closer to each other than to any other identity's centre. It is applied in the L2-normalised retrieval space. | `p4_losses_eval.py` |

### Training objective

The total loss is the weighted sum of the terms below:

| Loss | Weight | Description |
|---|---|---|
| ID (CE, label smoothing 0.1) | 1.0 | Global BNNeck classifier |
| Part ID | 1.0 | Mean CE over the 4 stripe classifiers |
| Batch-hard triplet (margin 0.3) | 1.0 | On the global feature |
| Hetero-centre triplet (margin 0.3) | 1.0 | On the normalised 3840-d descriptor |
| i2t | 1.0 | Image → fixed identity text anchors (CLIP logit scale) |
| BSC consistency | 0.5 | Symmetric KL between original and bridged views |
| Diversity | 0.1 | Part-map overlap plus prototype heterogeneity |
| Teacher pair BCE | 0.5 | Trains the PID teacher |
| PID distillation | 0.5 | From epoch 3; gated by teacher accuracy ≥ 0.5 |

### Training setup

| Setting | Value |
|---|---|
| Input size | 288 × 144 |
| Batch | 8 identities × (4 RGB + 4 IR) images, plus 2 BSC bridged views → 128 images per step |
| Augmentation | Pad 10 + random crop, horizontal flip, random erasing; channel/grayscale augmentation on RGB |
| Optimiser | AdamW, weight decay 0.05 (not on norms, biases, CLS or position embeddings) |
| Learning rates | Backbone 5e-6 at the top block with layer-wise decay 0.8 per block; new modules 1e-4; heads 3.5e-4; teacher 3e-4 |
| Schedule | 3 warm-up epochs (0.1 → 1), then cosine to 0.01; 400 iterations per epoch |
| Epochs | 30 (fixed in advance), then continued to 50 (the cosine schedule is re-spanned over 50 epochs, so the LR restarts at 0.39×) |
| Text stage 1 | 40 epochs, batch 64, LR 3.5e-4, 4 context tokens, about 10 minutes |
| Regularisation | Stochastic depth 0.1, label smoothing 0.1 |
| Precision / hardware | Mixed precision (AMP) on Kaggle 2 × Tesla T4 (DataParallel), about 6.5–7.3 minutes per epoch |
| Seed | 0 |

### Evaluation protocol

| Item | Setting |
|---|---|
| Training identities | 395 (train + val) |
| Test identities | 96 |
| Queries | 3,803 IR images |
| Gallery | 1 random RGB image per identity per camera: 301 images (all-search, cams 1/2/4/5) or 112 (indoor, cams 1/2). Repeated over 10 seeded trials and averaged. |
| Camera rule | cam3 queries ignore cam2 gallery images (standard SYSU-MM01 protocol, as in AGW and CAJ) |
| Metrics | CMC rank-k, mAP and mINP |

---

## 4. Inference cost (epoch-50 model, one Tesla T4, input 3×288×144)

| Metric | Value |
|---|---|
| Parameters at inference | **86.77 M** (86.18 M active per image: only one of the two patch stems runs) |
| Training-only parameters (not used at test) | 2.11 M (classifiers, part tokens, projection) + 2.37 M (PID teacher) |
| Compute | **28.99 GFLOPs** = 14.49 GMACs per image. Transformer blocks 28.67, patch embedding 0.19, PRSE 0.13, PRSE FFTs about 0.002. With flip: 57.97 GFLOPs. |
| Latency, batch 1 | 12.26 ms in fp32 (81.6 img/s); 13.64 ms in fp16; 24.74 ms in fp32 with flip |
| Throughput | Batch 64 fp32: 112 img/s. Batch 128 fp16: **444 img/s**. Batch 128 fp16 with flip: 214 img/s. |
| Peak GPU memory | 362 MB (batch 1, fp32); 1.27 GB (batch 128, fp16) |
| Model size | 331 MB fp32 / 166 MB fp16 |
| Descriptor | 3840-d: 15 KB fp32 / 7.5 KB fp16 per image |
| Feature extraction, whole test set (10,578 images) | 27.0 s plain, 59.0 s with flip |
| Matching (3,803 queries vs 301 gallery images) | 82 ms plain; re-ranking 4.8 s on CPU (1.26 ms per query) |

FLOPs were counted with `torch.utils.flop_counter.FlopCounterMode` (FLOPs = 2 × MACs). The FFTs inside PRSE are not counted by PyTorch's counter, so they are added analytically (2.5·N·log₂N per channel map).

---

## 5. Repository layout

```
prism2/
  p1_setup.py            configuration (CFG), seeds, device
  p2_data.py             SYSU-MM01 discovery, standard split, uint8 image cache, identity-balanced RGB/IR sampler
  p3a_modules.py         BSC spectral curriculum, PRSE, part tokens, PID teacher
  p3b_model.py           PRISMv2 encoder (CLIP ViT-B/16), IDPrompt (identity text prompts), CLIP loader
  p4_losses_eval.py      losses, feature extraction, SYSU-MM01 evaluation, k-reciprocal re-ranking
  p5_build.py            model / teacher / prompt construction, layer-wise-LR AdamW, LR schedule
  p6_text_stage1.py      text stage 1: learn the identity text anchors
  p7_train_epoch.py      one stage-2 training epoch + smoke test
  p8_train.py            full training loop, resumable checkpoint, PRISM_EPOCHS extension
  p9_final_eval.py       final 10-trial evaluation: plain, +flip, +flip+re-ranking
  run_all.py             runs p1 → p9 in one process
  cmc_curve.py           CMC rank 1-20 for plain / +flip / +flip+rerank  → prism_v2_cmc_<tag>.json
  cmc_plot_rerank.py     CMC figure for flip + re-ranking (from the JSON)
  viz_ranklist_rerank.py top-10 rank-list figure for 5 random queries (flip + re-ranking)
  inference_metrics.py   params, FLOPs, latency, throughput, memory, retrieval cost
results/
  final_results_epoch50.json
  prism_v2_cmc_epoch50.json
  figures/prism_v2_cmc_flip_rerank_epoch50.png
  figures/prism_v2_rank_list_flip_rerank_epoch50.jpg
```

The `p*` files are parts of **one program** and share a namespace; each part uses names defined by earlier parts. Run them through `run_all.py` or as consecutive notebook cells, not as separate scripts.

---

## 6. Reproducing the results

The code was written for and run on **Kaggle** (GPU T4 × 2). Paths default to `/kaggle/input` for the dataset and `/kaggle/working/prism` for outputs; change `CFG['work_dir']` in `p1_setup.py` and the `D = ...` line in the analysis scripts to run elsewhere.

### Requirements

- Python 3.10+
- PyTorch 2.x with CUDA, plus torchvision
- `transformers`, which downloads `openai/clip-vit-base-patch16` on the first run
- `numpy`, `pillow`, `psutil`, `matplotlib`

```bash
pip install torch torchvision transformers numpy pillow psutil matplotlib
```

### Dataset

1. Get **SYSU-MM01** from its authors; it requires a signed agreement.
2. Attach it to the notebook as a Kaggle dataset.
3. `p2_data.py` searches `/kaggle/input` for the folder that contains `exp/train_id.txt` and the `cam1`…`cam6` image folders. It uses the official train+val / test split.
4. On the first run, images are decoded once into memory-mapped `.npy` caches. This takes about 3 minutes.

### Training (two steps, as for the reported model)

```bash
# put the code where the scripts expect it
cp -r prism2 /kaggle/working/prism2
cd /kaggle/working/prism2

# step 1: text stage 1 + 30 epochs with the fixed schedule + final evaluation  (~4 h on 2x T4)
nohup python -u run_all.py > log.txt 2>&1 &

# step 2: continue the same run to 50 epochs (resumes from prism_v2_last.pth; cosine LR re-spanned over 50 epochs)
PRISM_EPOCHS=50 nohup python -u run_all.py > log.txt 2>&1 &
```

Notes on the runs:
- **Interrupted runs:** training is resumable. Re-running `run_all.py` resumes from `/kaggle/working/prism/prism_v2_last.pth`, which is saved after every epoch, and reuses the saved text anchors.
- **Kaggle sessions:** interactive sessions stop after about 40 minutes without activity. Use *Save Version* or keep the notebook active, and **never start two copies at once**: they share GPU 0 and both run out of memory.
- **Monitoring:** a 1-trial evaluation runs every 5 epochs for monitoring only. The reported numbers always come from the final epoch (`p9_final_eval.py`).

Outputs in `/kaggle/working/prism/`:
- `prism_v2_final_encoder.pth`: encoder weights;
- `prism_v2_last.pth`: full checkpoint;
- `prism_v2_text.pth`: identity text anchors;
- `prism_v2_history.json` and `prism_v2_final_results.json`.

### Analysis scripts (after training)

```bash
cd /kaggle/working/prism2
python cmc_curve.py                              # CMC rank 1-20, three settings -> prism_v2_cmc_epoch50.json
python cmc_plot_rerank.py                        # CMC figure, flip + re-ranking
VIZ_SEED=7391 VIZ_TAG=epoch50 python viz_ranklist_rerank.py   # rank-list figure
python inference_metrics.py                      # params / FLOPs / latency -> prism_v2_inference_metrics_epoch50.json
```

### Pretrained weights

The trained encoder (`prism_v2_final_encoder.pth`, 331 MB) is larger than GitHub's 100 MB file limit, so it is not stored in this repository. Load it with:

```python
enc = PRISMv2(NUM_CLASSES, CFG, *load_clip(CFG['clip_name'])[:2]).cuda()
enc.load_state_dict(torch.load('prism_v2_final_encoder.pth'))
enc.eval()
feat = enc(images, modality)   # modality: 0 = RGB, 1 = IR  ->  (B, 3840) descriptor
```

---

## 7. Reporting notes

- **Headline:** plain features, final epoch, 10 trials.
- **Separate rows:** flip and k-reciprocal re-ranking are reported separately. Re-ranking uses the whole query set (transductive), so it is not comparable with methods that report single-query retrieval.
- **No test-set selection:** no hyperparameter or epoch was chosen on the test set. The 1-trial monitoring evaluations during training were not used to pick a checkpoint.
- **Epoch count:** the 20-epoch continuation was decided after the 30-epoch result. Report it as "50 epochs (30 + 20 continued)".

## 8. Acknowledgements

This work builds on:
- CLIP (Radford et al., 2021);
- CLIP-ReID (Li et al., AAAI 2023) for the two-stage identity prompts;
- TransReID (He et al., ICCV 2021) for the stripe descriptor convention;
- k-reciprocal re-ranking (Zhong et al., CVPR 2017);
- the AGW / CAJ SYSU-MM01 evaluation protocol (Ye et al.);
- the hetero-centre triplet loss (Liu et al., TMM 2020);
- the SYSU-MM01 dataset (Wu et al., ICCV 2017).
