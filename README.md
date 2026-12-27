# NG-AAF: Noise-Gated Artifact-Aware Forensic Localization for Radiograph Exchange in the Internet of Medical Things

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-xujienet%2FNG--AAF--Radiograph--Forensics-181717?logo=github)](https://github.com/xujienet/NG-AAF-Radiograph-Forensics)
[![DOI](https://img.shields.io/badge/Zenodo-DOI%20Upon%20Publication-lightgrey.svg)](https://zenodo.org/)

Official reproducible codebase (`https://github.com/xujienet/NG-AAF-Radiograph-Forensics`) for the IEEE Internet of Things Journal manuscript:

> **Passive Forensic Localization of Semantically Targeted Radiograph Tampering in the Internet of Medical Things**  
> Zhibin Lan, Linghui Zhou, Hanhao Dai, Xian Wang, Yunlong Yu\*, and Jie Xu\*

*(Archival Zenodo DOI to be minted upon final publication.)*

---

## Overview

Radiographs exchanged across Internet of Medical Things (IoMT) gateways, PACS archives, and viewing workstations face two domain-specific challenges for passive tamper localization:

1. **Legitimate High-Frequency Imaging Artifacts**: Burnt-in text markers, metal implants, and orthopedic casts exhibit strong high-frequency residual signatures that overlap with localized edits and drive false alarms in conventional binary detectors.
2. **Channel Degradations & Unseen Manipulations**: Medical radiographs undergo bit-depth conversion, DICOM VOI LUT windowing, JPEG / JPEG 2000 compression, resampling, and additive quantum/electronic noise, while realistic adversaries may apply non-rectangular gradient-domain blending or generative inpainting.

This repository provides:
- **NG-AAF (`src/model_v2.py`)**: Noise-Gated Artifact-Aware Forensics combining a **Noise-Gated Multi-Scale Residual Module (NG-RM)** ($3\times 3$ Immerkaer-style MAD noise estimator, learnable soft-threshold shrinkage, and noise-conditioned spatial-channel gates) with a **Decoupled Artifact-Aware Auxiliary Supervision & Suppression Head (D-AASH)** and artifact false-positive suppression regularizer ($\mathcal{L}_{\text{ASup}}$), plus 100% backward compatibility with legacy AAF models and capacity-controlled ConvNeXt-Bayar / ConvNeXt-SRM controls.
- **Hard Cross-Generator Benchmarks (`src/hard_tamper_gen.py`)**: Recomputable, donor-isolated 16-bit generators covering **Gen-A** (rectangular feathered alpha compositing), **Gen-B** (non-rectangular Fourier organic masks + 16-bit floating-point Type-II DCT-initialized Red-Black SOR Dirichlet Poisson blending), **Gen-C** (learned LaMa and Stable Diffusion Inpainting lesion removal), and **Gen-D** (compress-then-edit, OpenJPEG JPEG 2000, DICOM PS3.3 VOI LUT windowing, and anti-forensic noise/blur/filtering pipelines).
- **Fair Baseline Suite (`src/baselines_v2.py`, `src/train_v2.py`)**: Unified adapters and long-schedule convergence training for MVSS-Net, PSCC-Net (256px and 512px on 80 GB GPUs), IML-ViT (with verified MAE ViT-B/16 transfer), and TruFor (zero-shot and in-domain fine-tuning).
- **Full-Population Streaming Evaluation & Hardware Benchmarking (`src/eval_full_r1.py`, `src/benchmark_hw.py`, `analysis/`)**: Streaming 512-bin dual-tail log-spaced matched-recall FPR evaluation across all 5,930 held-out test radiographs (913 patients), patient-clustered 95% bootstrap confidence intervals, study-level alarm workload analysis, cast/metal stratification, and CPU/GPU gateway latency benchmarking.
- **External Cross-Anatomy Validation (`src/external_dataset.py`)**: Patient-disjoint, donor-audited evaluation on adult chest radiographs (NIH ChestX-ray14 and optional RSNA Pneumonia 16-bit DICOM).

---

## Repository Structure

```text
.
├── src/
│   ├── paths_config.py          # Hardware/AMP auto-selection (H100/A100/L4/T4/CPU), atomic JSON I/O
│   ├── model_v2.py              # NG-AAF (NG-RM + D-AASH), legacy AAF, ConvNeXt-Bayar/SRM controls
│   ├── data_io.py               # Dual-backend (Parquet + Memmap) 16-bit loader & sliding-window inference
│   ├── hard_tamper_gen.py       # Gen-B (16-bit Poisson), Gen-C (LaMa/SD), Gen-D (JP2/DICOM/anti-forensic)
│   ├── baselines_v2.py          # MVSS-Net, PSCC-Net, IML-ViT, TruFor (zero-shot & fine-tuned) adapters
│   ├── train_v2.py              # Noise-aware training, 2x2 ablations, preprocessing & long-schedule trainer
│   ├── eval_full_r1.py          # 512-bin matched-recall, patient CI, study alarm workload, NPZ export
│   ├── benchmark_hw.py          # CUDA Event / CPU latency, peak VRAM, and study throughput benchmark
│   ├── external_dataset.py      # External chest X-ray corpus preparation, donor audit & zero-shot eval
│   ├── run_all_colab_h100.py    # End-to-end staged H100/A100 Colab orchestrator with heartbeat & resume
│   └── sync_results_to_local.py # Result integrity checker (zero NaN/Inf) & summary aggregator
├── data/
│   └── provenance_test.json     # Held-out test donor-isolation provenance record (2,965 composites)
├── notebooks/
│   ├── Colab_H100_OneClick_Master.ipynb
│   ├── 00_setup_and_gpu_benchmark.ipynb
│   ├── 01_hard_benchmarks_and_full_test_eval.ipynb
│   ├── 02_train_aaf_v2_and_ablations.ipynb
│   ├── 03_baselines_long_train_and_trufor.ipynb
│   ├── 04_external_dataset_validation.ipynb
│   └── build_notebooks.py
├── analysis/
│   ├── common_loader.py                    # Shared metadata & 512-bin NPZ reader
│   ├── task1_patient_bootstrap.py          # Patient-level 95% bootstrap CIs & paired Wilcoxon tests
│   ├── task2_by_family.py                  # Copy-move vs. splicing stratified evaluation
│   ├── task3_per_study_alarm.py            # Image/study-level alarm rates & clinical review workload
│   ├── task4_cast_stratified.py            # Orthopedic cast & metal confounder stratification
│   ├── task5_factorial_ablation.py         # Complete 2x2 factorial ablation & two-way ANOVA
│   ├── task6_cpu_benchmark.py              # Gateway-class CPU latency, RSS memory & MACs benchmark
│   └── task6b_matched_recall_full_test.py  # Exact full-test matched-recall FPR from 512-bin histograms
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Installation

```bash
conda create -n ngaaf python=3.10 -y
conda activate ngaaf
pip install -r requirements.txt
```

Verify core architectures and noise-gated telemetry on CPU (runs in seconds without external data):

```bash
PYTHONPATH=src python src/model_v2.py
PYTHONPATH=src python src/train_v2.py --config ng_aaf --out-dir /tmp/smoke_ck --crop 128 --batch 2 --epochs 1 --smoke-steps 2 --workers 0 --device cpu --no-pretrained
PYTHONPATH=src python src/eval_full_r1.py --synthetic-smoke --device cpu --out /tmp/smoke_eval.json
```

---

## Datasets & Reproducibility

1. **Primary Corpus (16-bit Pediatric Wrist Radiographs — GRAZPEDWRI-DX / ClearWrist)**  
   Publicly available under CC BY 4.0 via HuggingFace:
   ```bash
   pip install huggingface_hub hf_transfer
   HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download \
     Layered-Labs/clearwrist-pediatric-wrist-xray \
     --repo-type dataset --local-dir ./data/clearwrist
   ```
   Patient-disjoint splits (4,264 train / 914 validation / 913 test patients) are enforced across all 43 Parquet shards.

2. **External Cross-Anatomy Corpus (Adult Chest Radiographs with Patient IDs)**  
   - **NIH ChestX-ray14 (zero-credential streaming)**: automatically fetched by `src/external_dataset.py --action prepare --source hf_nih`.
   - **RSNA Pneumonia Detection Challenge (16-bit DICOM, optional)**: supported via `--source kaggle_rsna --local-dir <dcm_dir> --local-csv stage_2_train_labels.csv`.

3. **Third-Party Baseline Repositories**  
   Clone the official implementations of [MVSS-Net](https://github.com/dong03/MVSS-Net), [PSCC-Net](https://github.com/proteus1991/PSCC-Net), [IML-ViT](https://github.com/SunnyHaze/IML-ViT), and [TruFor](https://github.com/grip-unina/TruFor) under `./baselines/` and point `--baselines-root ./baselines` (or `export IOTJ_R1_BASELINES_ROOT=./baselines`).

---

## Reproducing Key Experiments

### 1. Build Unseen Cross-Generator Benchmarks (Gen-B / Gen-C / Gen-D)
```bash
# Gen-B: Free-form organic masks + 16-bit DCT-initialized Dirichlet Poisson blending (donor-audited)
PYTHONPATH=src python src/hard_tamper_gen.py \
  --data-root ./data/clearwrist/data --out-dir ./benchmarks/gen_b_test \
  --generator gen_b --split test --limit 600 --poisson-engine poisson_fft --seed 42

# Gen-C: Learned LaMa inpainting lesion removal
PYTHONPATH=src python src/hard_tamper_gen.py \
  --data-root ./data/clearwrist/data --out-dir ./benchmarks/gen_c_lama_test \
  --generator gen_c --gen-c-backend lama --split test --limit 300 --seed 43

# Gen-D: Compress-then-edit (JPEG 85 -> Gen-B Poisson)
PYTHONPATH=src python src/hard_tamper_gen.py \
  --data-root ./data/clearwrist/data --out-dir ./benchmarks/gen_d_cte_test \
  --generator gen_d_cte --pre-compress jpeg85 --split test --limit 300 --seed 44
```

### 2. Train NG-AAF & 2x2 Ablations (Geometry-Debiased + Noise-Aware Recipe)
```bash
for CFG in ng_aaf ng_no_artifact ng_no_residual ng_binary_plain convnext_bayar convnext_srm; do
  for SEED in 0 1 2; do
    PYTHONPATH=src python src/train_v2.py \
      --config "$CFG" --backbone convnext_tiny \
      --data-root ./data/clearwrist/data --out-dir ./ckpts_r1 \
      --crop 512 --batch 16 --epochs 8 --steps-per-epoch 400 \
      --lr 3e-4 --sched onecycle --aug-mode r1_robust \
      --train-gen freeform_alpha --seed "$SEED" --resume
  done
done
```

### 3. Full Held-Out Test Evaluation (512-Bin Matched-Recall, Patient CI & Study Workload)
```bash
PYTHONPATH=src python src/eval_full_r1.py \
  --ckpt ./ckpts_r1/ng_aaf_convnext_tiny_r1_robust_ep8_s0.pt \
  --data-root ./data/clearwrist/data --eval-dir ./benchmarks/gen_b_test \
  --split test --ops none,scale80,blur7,noise20,noise50,jp2_r10,dicom_bone,pacs1,pacs2 \
  --limit 0 --n-boot 1000 \
  --out ./results_r1/gen_b__ng_aaf_s0.json \
  --export-npz ./results_r1/gen_b__ng_aaf_s0.npz
```

### 4. Hardware Latency & Peak Memory Benchmark
```bash
PYTHONPATH=src python src/benchmark_hw.py \
  --configs ng_aaf,aaf,binary_plain,convnext_bayar,mvssnet,imlvit,psccnet,trufor_ft \
  --baselines-root ./baselines --precisions fp32,auto \
  --out ./results_r1/hw_benchmark.json
```

### 5. Google Colab One-Click Execution (H100 / A100 / L4 / T4)
For a single-entry automated workflow on Colab Pro+ (H100 80 GB / A100), open `notebooks/Colab_H100_OneClick_Master.ipynb`, which wraps `src/run_all_colab_h100.py` across `--stage setup`, `--stage pilot_s0`, and `--stage full_r1`. It runs directly from Google Drive (`MyDrive/IoTJ_R1_Workspace`) or an uploaded bootstrap archive, fetches ClearWrist shards from HuggingFace (`hf_transfer`) and official third-party baseline repos from their upstream repositories when not cached locally, adapts AMP precision automatically (`bf16` + TF32 on H100/A100/L4, `fp16 + GradScaler` on T4), unlocks full-resolution **512px PSCC-Net** when $\ge 60\text{ GB}$ VRAM is detected, supports resume after disconnects, and atomically mirrors results to Google Drive. Individual stage notebooks (`00` through `04`) are also provided under `notebooks/`.

### 6. Statistical & Stratified Analysis Scripts (`analysis/`)
Set `XRAY_EVAL_DIR` to your directory containing `sweep/*.npz`, `runs/`, `tamper_test/provenance.json`, and `data/clearwrist/data/`, then run:
```bash
export XRAY_EVAL_DIR=./eval_assets
export XRAY_ANALYSIS_OUT=./analysis_out
python analysis/task1_patient_bootstrap.py
python analysis/task2_by_family.py
python analysis/task3_per_study_alarm.py
python analysis/task4_cast_stratified.py
python analysis/task5_factorial_ablation.py
python analysis/task6b_matched_recall_full_test.py
```

---

## Citation

If you find this benchmark, donor-isolation protocol, or NG-AAF architecture helpful, please cite:

```bibtex
@article{lan2026ngaaf,
  author  = {Lan, Zhibin and Zhou, Linghui and Dai, Hanhao and Wang, Xian and Yu, Yunlong and Xu, Jie},
  title   = {Passive Forensic Localization of Semantically Targeted Radiograph Tampering in the Internet of Medical Things},
  journal = {IEEE Internet of Things Journal},
  year    = {2026},
  note    = {Code and provenance records available at https://github.com/xujienet/NG-AAF-Radiograph-Forensics}
}
```

## License

Released under the [MIT License](LICENSE). Third-party baseline implementations retain their respective licenses.
