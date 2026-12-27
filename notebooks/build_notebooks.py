#!/usr/bin/env python3
"""Generate the 5 stage-wise, resumable Google Colab notebooks (strict nbformat v4.5).

Notebooks generated:
  00_setup_and_gpu_benchmark.ipynb
  01_hard_benchmarks_and_full_test_eval.ipynb
  02_train_aaf_v2_and_ablations.ipynb
  03_baselines_long_train_and_trufor.ipynb
  04_external_dataset_validation.ipynb
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT_DIR = Path(__file__).resolve().parent


def _colab_metadata(gpu: bool = True) -> dict:
    meta = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
        "colab": {
            "provenance": [],
            "gpuType": "H100",
        },
    }
    if gpu:
        meta["accelerator"] = "GPU"
    return meta


COMMON_ENV_CELL = """\
# ==============================================================================
# 基础环境与路径配置（支持 Google Colab 与自定义路径，零硬编码）
# ==============================================================================
import os, sys, json
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    DRIVE_ROOT = Path("/content/drive/MyDrive/IoTJ_R1_Workspace")
    LOCAL_WORK = Path("/content/iotj_r1_local")
else:
    DRIVE_ROOT = Path(os.environ.get("IOTJ_R1_WORKSPACE", "./IoTJ_R1_Workspace")).resolve()
    LOCAL_WORK = Path(os.environ.get("IOTJ_R1_LOCAL", "./iotj_r1_local")).resolve()

SRC_DIR = DRIVE_ROOT / "colab_pack" / "src"
BASELINES_ROOT = DRIVE_ROOT / "baselines"
LEGACY_CKPTS = DRIVE_ROOT / "legacy_ckpts"
RESULTS_R1 = DRIVE_ROOT / "results_r1"
CKPTS_R1 = DRIVE_ROOT / "ckpts_r1"

# 原始 ClearWrist 数据路径：优先使用本地高速盘缓存 -> 其次 Drive 上传 -> 否则自动从 HF 拉取
LOCAL_PARQUET_DIR = LOCAL_WORK / "clearwrist" / "data"
DRIVE_PARQUET_DIR = DRIVE_ROOT / "clearwrist" / "data"
LOCAL_MEMMAP_DIR = LOCAL_WORK / "memmap_xray"

for d in (LOCAL_WORK, RESULTS_R1, CKPTS_R1):
    d.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ["IOTJ_R1_BASELINES_ROOT"] = str(BASELINES_ROOT)

# 自动探测 GPU 硬件档位（支持 Colab Pro+ H100 80GB / A100 / L4 / T4 / CPU）
import torch
from paths_config import auto_hw_profile
_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
HW_PROF = auto_hw_profile(_dev)

# 快速验证 vs 完整论文 3-seed 模式开关
# - FAST_MODE = True : 单 seed（seed=0）、小样本量，15-30 分钟验证整套链路！
# - FAST_MODE = False: 完整论文 3 seeds（0,1,2）与全测试集 5,930 图，产出最终投稿数字！
FAST_MODE = True  # <-- 正式跑终稿实验时改为 False（H100 80GB 跑完整套 3-seed 仅约 2-3 小时！）

SEEDS = [0] if FAST_MODE else [0, 1, 2]
print(f"DRIVE_ROOT     = {DRIVE_ROOT}")
print(f"SRC_DIR exists = {SRC_DIR.is_dir()}")
print(f"BASELINES      = {BASELINES_ROOT} (exists={BASELINES_ROOT.is_dir()})")
print(f"HW_PROFILE     = {HW_PROF}")
print(f"FAST_MODE      = {FAST_MODE} | SEEDS = {SEEDS}")
"""


def build_nb_00() -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(
            "# 00 — 环境配置、数据高速拉取与 GPU 硬件基准实测\n\n"
            "本笔记本为 IEEE IoT-J NG-AAF 可复现实验套件的**第 0 阶段**：\n"
            "1. 挂载 Google Drive，检查上传目录结构；\n"
            "2. 一键安装核心依赖（`timm`, `pyarrow`, `safetensors`, `yacs`, `einops`, `simple-lama-inpainting`, `diffusers`, `pydicom`, `datasets`）；\n"
            "3. 从 HuggingFace 高速拉取 16-bit 原始骨科数据集 `Layered-Labs/clearwrist-pediatric-wrist-xray` 到 Colab 本地高速 SSD（如已在 Drive 上传则自动复用，跳过下载）；\n"
            "4. **实测 GPU 硬件延迟、峰值显存与病例吞吐量**（覆盖单窗、中位 6 窗、最大 16 窗，FP32 vs FP16/BF16），完整刻画 IoMT 网关与归档服务器级推理部署开销。"
        ),
        new_code_cell(COMMON_ENV_CELL),
        new_code_cell(
            "# 安装依赖（幂等安装，含 hf_transfer 开启 HuggingFace 千兆多线程极速拉取；不覆盖系统 CUDA PyTorch）\n"
            "!pip -q install -U timm pyarrow safetensors yacs einops fvcore iopath scipy pillow huggingface_hub hf_transfer datasets pydicom diffusers transformers accelerate\n"
            "!pip -q install --no-deps simple-lama-inpainting\n"
            "os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'\n"
            "import torch, timm, cv2, pyarrow\n"
            "from PIL import features\n"
            "print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())\n"
            "if torch.cuda.is_available():\n"
            "    print('GPU:', torch.cuda.get_device_name(0), '| VRAM:', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1), 'GB | BF16:', torch.cuda.is_bf16_supported())\n"
            "print('Pillow JPEG2000:', features.check('jpg_2000'))\n"
        ),
        new_markdown_cell(
            "## 1. 数据准备（自动检测 Drive 或从 HuggingFace 高速下载 ClearWrist）\n"
            "- 在 `FAST_MODE=True` 下，仅拉取 `test-01000..01005`（6 个测试分片，约 3.1 GB）+ 2 个训练/验证分片用于快速跑通；\n"
            "- 在 `FAST_MODE=False` 下，拉取全量 43 个 parquet 分片（约 22 GB，Colab 机房约 3–5 分钟）。"
        ),
        new_code_cell(
            "from huggingface_hub import snapshot_download\n"
            "import glob\n\n"
            "if DRIVE_PARQUET_DIR.is_dir() and len(list(DRIVE_PARQUET_DIR.glob('*.parquet'))) >= 6:\n"
            "    DATA_ROOT = str(DRIVE_PARQUET_DIR)\n"
            "    print('检测到 Drive 已上传 ClearWrist parquet，直接使用:', DATA_ROOT)\n"
            "else:\n"
            "    LOCAL_PARQUET_DIR.mkdir(parents=True, exist_ok=True)\n"
            "    allow_patterns = (\n"
            "        ['data/test-*.parquet', 'data/validation-01000.parquet', 'data/train-01000.parquet', 'data/train-01001.parquet']\n"
            "        if FAST_MODE else ['data/*.parquet']\n"
            "    )\n"
            "    print('正在从 HuggingFace 拉取 Layered-Labs/clearwrist-pediatric-wrist-xray ...')\n"
            "    snapshot_download(\n"
            "        repo_id='Layered-Labs/clearwrist-pediatric-wrist-xray',\n"
            "        repo_type='dataset',\n"
            "        local_dir=str(LOCAL_WORK / 'clearwrist'),\n"
            "        allow_patterns=allow_patterns,\n"
            "    )\n"
            "    DATA_ROOT = str(LOCAL_PARQUET_DIR)\n"
            "    print('HuggingFace 拉取完成:', len(list(Path(DATA_ROOT).glob('*.parquet'))), '个分片')\n"
        ),
        new_markdown_cell(
            "## 2. 路径与核心模块体检（含 NG-AAF 架构冒烟）"
        ),
        new_code_cell(
            "import subprocess, sys\n"
            "subprocess.run([sys.executable, str(SRC_DIR / 'model_v2.py')], check=True)\n"
            "print('Legacy checkpoints found:', len(list(LEGACY_CKPTS.glob('*.pt'))))\n"
        ),
        new_markdown_cell(
            "## 3. GPU 网关 / 归档服务器级硬件基准实测\n"
            "测量 `ng_aaf`, `aaf`, `binary_plain`, `convnext_bayar`, `mvssnet`, `imlvit`, `psccnet`, `trufor_ft` 在 FP32 与 FP16/BF16 下的单窗延迟、中位片（6 窗）吞吐量（studies/s）、最大片（16 窗）延迟与峰值显存（MB），自动落盘到 Google Drive `results_r1/hw_benchmark_gpu.json`。"
        ),
        new_code_cell(
            "hw_out = str(RESULTS_R1 / 'hw_benchmark_gpu.json')\n"
            "repeats = 15 if FAST_MODE else 60\n"
            "bench_cfgs = 'ng_aaf,aaf,binary_plain,convnext_bayar,mvssnet,imlvit,psccnet,trufor_ft'\n"
            "if HW_PROF['pscc_512_ok']:\n"
            "    # H100/A100 80GB 解锁 512px 全分辨率 PSCC-Net 硬件实测！\n"
            "    bench_cfgs += ',psccnet_512'\n"
            "cmd = [\n"
            "    sys.executable, str(SRC_DIR / 'benchmark_hw.py'),\n"
            "    '--configs', bench_cfgs,\n"
            "    '--baselines-root', str(BASELINES_ROOT),\n"
            "    '--precisions', 'fp32,auto',\n"
            "    '--window-batch', str(HW_PROF['window_batch']),\n"
            "    '--warmup', '10',\n"
            "    '--repeats', str(repeats),\n"
            "    '--out', hw_out,\n"
            "]\n"
            "subprocess.run(cmd, check=True)\n"
            "print('✅ 硬件基准已保存至:', hw_out)\n"
        ),
    ]
    return new_notebook(cells=cells, metadata=_colab_metadata(gpu=True))


def build_nb_01() -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(
            "# 01 — 困难跨生成器基准（Gen-B / Gen-C / Gen-D）与全测试集 Matched-Recall 评估\n\n"
            "本笔记本构建困难跨生成器基准与现实医疗退化评测套件，并在完整测试集上计算流式 Matched-Recall：\n"
            "1. 构建 **Gen-B**：非矩形自由形态有机羽化掩码 + 16-bit 精确泊松梯度域无缝融合（Copy-Move & 异患者 Splicing，带供体隔离审计）；\n"
            "2. 构建 **Gen-C**：学习型跨生成器病灶抹除（`LaMa Inpainting` + `Stable Diffusion Inpainting`）；\n"
            "3. 构建 **Gen-D (Compress-then-Edit)**：先 JPEG 85 / JPEG 2000 压缩再实施 Gen-B 无缝编辑；\n"
            "4. 在 **完整 5,930 张测试集（913 患者）** 与新困难基准上运行流式 Matched-Recall（80/90/95%）、患者级 95% Bootstrap CI、Copy-Move vs Splicing 拆分、Cast 分层与现实医疗算子（JPEG 2000、DICOM WW/WL、5% 噪声、edit-then-noise/blur）扫频！"
        ),
        new_code_cell(COMMON_ENV_CELL),
        new_code_cell(
            "# 确定数据源（优先本地已拉取的 parquet 或 Drive）\n"
            "DATA_ROOT = str(LOCAL_PARQUET_DIR if LOCAL_PARQUET_DIR.is_dir() and any(LOCAL_PARQUET_DIR.glob('test-*.parquet')) else DRIVE_PARQUET_DIR)\n"
            "if not Path(DATA_ROOT).is_dir() or not any(Path(DATA_ROOT).glob('test-*.parquet')):\n"
            "    from huggingface_hub import snapshot_download\n"
            "    LOCAL_PARQUET_DIR.mkdir(parents=True, exist_ok=True)\n"
            "    snapshot_download('Layered-Labs/clearwrist-pediatric-wrist-xray', repo_type='dataset',\n"
            "                      local_dir=str(LOCAL_WORK / 'clearwrist'), allow_patterns=['data/test-*.parquet'])\n"
            "    DATA_ROOT = str(LOCAL_PARQUET_DIR)\n"
            "print('DATA_ROOT =', DATA_ROOT)\n\n"
            "BENCH_ROOT = DRIVE_ROOT / 'hard_benchmarks'\n"
            "BENCH_ROOT.mkdir(parents=True, exist_ok=True)\n"
        ),
        new_markdown_cell(
            "## 1. 生成困难跨生成器测试集（自动断点续跑 + 供体边界审计）"
        ),
        new_code_cell(
            "import subprocess, sys\n\n"
            "GEN_B_DIR = str(BENCH_ROOT / 'gen_b_poisson_test')\n"
            "GEN_C_LAMA_DIR = str(BENCH_ROOT / 'gen_c_lama_test')\n"
            "GEN_C_SD_DIR = str(BENCH_ROOT / 'gen_c_sd_test')\n"
            "GEN_D_CTE_DIR = str(BENCH_ROOT / 'gen_d_cte_jpeg85_test')\n\n"
            "lim_b = 100 if FAST_MODE else 600\n"
            "lim_lama = 60 if FAST_MODE else 300\n"
            "lim_sd = 30 if FAST_MODE else 150\n"
            "lim_cte = 60 if FAST_MODE else 300\n\n"
            "# Gen-B: 非矩形自由形态 + 16-bit 泊松梯度域无缝融合\n"
            "subprocess.run([\n"
            "    sys.executable, str(SRC_DIR / 'hard_tamper_gen.py'),\n"
            "    '--data-root', DATA_ROOT, '--out-dir', GEN_B_DIR,\n"
            "    '--generator', 'gen_b', '--split', 'test', '--limit', str(lim_b),\n"
            "    '--poisson-engine', 'poisson_fft', '--seed', '42'\n"
            "], check=True)\n\n"
            "# Gen-C (LaMa): 学习型大掩码修复病灶抹除\n"
            "subprocess.run([\n"
            "    sys.executable, str(SRC_DIR / 'hard_tamper_gen.py'),\n"
            "    '--data-root', DATA_ROOT, '--out-dir', GEN_C_LAMA_DIR,\n"
            "    '--generator', 'gen_c', '--gen-c-backend', 'lama', '--split', 'test', '--limit', str(lim_lama),\n"
            "    '--seed', '43'\n"
            "], check=True)\n\n"
            "# Gen-D (Compress-then-Edit): 先 JPEG85 压缩再 Gen-B 泊松编辑\n"
            "subprocess.run([\n"
            "    sys.executable, str(SRC_DIR / 'hard_tamper_gen.py'),\n"
            "    '--data-root', DATA_ROOT, '--out-dir', GEN_D_CTE_DIR,\n"
            "    '--generator', 'gen_d_cte', '--pre-compress', 'jpeg85', '--split', 'test', '--limit', str(lim_cte),\n"
            "    '--seed', '44'\n"
            "], check=True)\n"
        ),
        new_markdown_cell(
            "### （可选）生成 Gen-C Stable Diffusion Inpainting 跨生成器子集\n"
            "SD-Inpainting 需下载 ~4GB 扩散权重，T4 约 2–3s/图，L4/A100 约 0.6s/图，支持自动断点续跑。"
        ),
        new_code_cell(
            "RUN_SD_INPAINT = True  # 如显存紧张或跳过扩散生成可设为 False\n"
            "if RUN_SD_INPAINT:\n"
            "    subprocess.run([\n"
            "        sys.executable, str(SRC_DIR / 'hard_tamper_gen.py'),\n"
            "        '--data-root', DATA_ROOT, '--out-dir', GEN_C_SD_DIR,\n"
            "        '--generator', 'gen_c', '--gen-c-backend', 'sd_inpaint', '--split', 'test', '--limit', str(lim_sd),\n"
            "        '--seed', '45'\n"
            "    ], check=True)\n"
        ),
        new_markdown_cell(
            "## 2. 在完整测试集与困难基准上评测所有可用检查点（含旧权重 & 新 NG-AAF 权重）\n"
            "- 每个算子完成后立即原子落盘 JSON 到 Drive，断线重连自动跳过已完成算子！\n"
            "- 自动包含：流式 Matched-Recall (80/90/95%)、患者级 95% CI、病例级误报率与工作量、Copy-Move vs Splicing 拆分、Cast 分层、JPEG 2000、DICOM WW/WL、5% 噪声与抗取证算子。"
        ),
        new_code_cell(
            "# 评测基准列表：\n"
            "# 注意：本地 sweep/*.npz 已含旧 6 个 512px 模型在 Gen-A 原 18 算子上的全测试集 512-bin 直方图，\n"
            "# 因此对旧模型在 Gen-A 上只需补测新增医学/抗取证算子（JP2 / DICOM / et_pgnoise / et_median3）；\n"
            "# 对所有新训练模型（NG-AAF / TruFor / 长训基线 / 512px PSCC-Net）则全套跑完并导出 100% 同口径 --export-npz！\n"
            "NEW_ONLY_OPS = 'jp2_r10,jp2_r20,dicom_bone,dicom_narrow,et_pgnoise,et_median3,dicom_pacs_jp2'\n"
            "FULL_R1_OPS = 'none,scale80,blur7,jpeg50,noise20,noise50,pacs1,pacs2,' + NEW_ONLY_OPS\n"
            "eval_targets = [\n"
            "    ('gen_b', GEN_B_DIR, 'none,noise20,noise50,jp2_r10,dicom_bone,et_blur15,dicom_pacs_jp2'),\n"
            "    ('gen_c_lama', GEN_C_LAMA_DIR, 'none,noise50,jp2_r10,dicom_bone'),\n"
            "    ('gen_d_cte', GEN_D_CTE_DIR, 'none,jpeg85,noise50'),\n"
            "]\n"
            "if (Path(GEN_C_SD_DIR) / 'provenance.json').is_file():\n"
            "    eval_targets.append(('gen_c_sd', GEN_C_SD_DIR, 'none,noise50,jp2_r10'))\n\n"
            "GEN_A_TEST = DRIVE_ROOT / 'tamper_test'\n"
            "if (GEN_A_TEST / 'provenance.json').is_file():\n"
            "    eval_targets.insert(0, ('gen_a_full', str(GEN_A_TEST), FULL_R1_OPS))\n\n"
            "# 自动收集待测检查点（旧权重 + 已训练的新权重）\n"
            "ckpt_files = []\n"
            "for s in SEEDS:\n"
            "    for pat in ['aaf_convnext_tiny_d60', 'binary_plain_convnext_tiny_d60',\n"
            "                'no_artifact_convnext_tiny_d60', 'no_residual_convnext_tiny_d60',\n"
            "                'mvssnet_convnext_tiny_d60', 'imlvit_convnext_tiny_d60']:\n"
            "        p = LEGACY_CKPTS / f'{pat}_s{s}.pt'\n"
            "        if p.is_file():\n"
            "            ckpt_files.append((f'legacy_{pat}_s{s}', str(p), 512, 384, True))\n"
            "for p in sorted(CKPTS_R1.glob('*.pt')):\n"
            "    if p.name.endswith('_last.pt'):\n"
            "        continue\n"
            "    w = 256 if '_c256' in p.name else 512\n"
            "    ckpt_files.append((p.stem, str(p), w, int(w * 3 // 4), False))\n\n"
            "print(f'待评估基准数: {len(eval_targets)} | 检查点数: {len(ckpt_files)} | window_batch={HW_PROF[\"window_batch\"]}')\n"
            "eval_limit = 80 if FAST_MODE else 0  # 0 = FULL dataset!\n\n"
            "for bname, bdir, ops in eval_targets:\n"
            "    for tag, ckpt_p, win, stride, is_legacy in ckpt_files:\n"
            "        eff_ops = NEW_ONLY_OPS if (bname == 'gen_a_full' and is_legacy) else ops\n"
            "        out_j = str(RESULTS_R1 / 'evals' / f'{bname}__{tag}.json')\n"
            "        out_npz = str(RESULTS_R1 / 'npz' / f'{bname}__{tag}.npz') if (bname == 'gen_a_full' and not is_legacy) else ''\n"
            "        print(f'>>> 评估 [{bname}] x [{tag}] (ops={eff_ops}) -> {out_j}')\n"
            "        cmd = [\n"
            "            sys.executable, str(SRC_DIR / 'eval_full_r1.py'),\n"
            "            '--ckpt', ckpt_p, '--data-root', DATA_ROOT, '--eval-dir', bdir,\n"
            "            '--baselines-root', str(BASELINES_ROOT),\n"
            "            '--split', 'test', '--ops', eff_ops, '--limit', str(eval_limit),\n"
            "            '--win', str(win), '--stride', str(stride),\n"
            "            '--window-batch', str(HW_PROF['window_batch']),\n"
            "            '--n-boot', '200' if FAST_MODE else '1000',\n"
            "            '--out', out_j,\n"
            "        ]\n"
            "        if out_npz:\n"
            "            cmd += ['--export-npz', out_npz]\n"
            "        subprocess.run(cmd, check=True)\n"
        ),
    ]
    return new_notebook(cells=cells, metadata=_colab_metadata(gpu=True))


def build_nb_02() -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(
            "# 02 — 升级方法 NG-AAF (AAF-v2) 训练、2×2 消融与预处理敏感性实验\n\n"
            "本笔记本执行 NG-AAF 核心 2×2 消融、同骨干公平对照与预处理敏感性实验：\n"
            "1. **NG-AAF 核心 2×2 析因消融**（在 `r1_robust` 噪声感知多退化增强下，严格仅用在线 Gen-A copy-move 训练以保持 Gen-B/Gen-C 零样本跨生成器纯洁性）：\n"
            "   - `ng_aaf`（完整版：噪声自适应门控多尺度残差 NG-RM + 解耦辅助伪影抑制头 D-AASH）\n"
            "   - `ng_no_artifact`（仅 NG-RM，无 D-AASH）\n"
            "   - `ng_no_residual`（仅 D-AASH，无 NG-RM）\n"
            "   - `ng_binary_plain`（纯 ConvNeXt-Tiny 二分类对照）\n"
            "2. **同骨干公平对照（容量与骨干受控对照）**：`convnext_bayar` 与 `convnext_srm`（相同 ConvNeXt-Tiny + FPN，仅替换残差提取器）；\n"
            "3. **预处理敏感性消融**：\n"
            "   - 归一化方式：`anscombe` vs `zscore`（无 Anscombe）vs `minmax`\n"
            "   - 高斯残差尺度：$\\sigma \\in \\{0.8, 1.5, 2.5\\}$ vs 双尺度 `(0.8, 1.5)`\n"
            "   - 伪影标注范围：`text+metal` vs `text+metal+cast`（评估石膏伪影纳入监督对误报率与定位精度的影响）\n"
            "4. **全自动断点续跑**：每 Epoch 写入 `_last.pt` 与 `.json` 到 Google Drive，断线零浪费！"
        ),
        new_code_cell(COMMON_ENV_CELL),
        new_code_cell(
            "# 准备训练数据（推荐将已下载分片解码到 Colab 本地 SSD memmap 以跑满 GPU 利用率！）\n"
            "from data_io import build_memmap_from_parquet\n\n"
            "PQ_SRC = str(LOCAL_PARQUET_DIR if LOCAL_PARQUET_DIR.is_dir() and any(LOCAL_PARQUET_DIR.glob('train-*.parquet')) else DRIVE_PARQUET_DIR)\n"
            "if not Path(PQ_SRC).is_dir() or not any(Path(PQ_SRC).glob('train-*.parquet')):\n"
            "    from huggingface_hub import snapshot_download\n"
            "    LOCAL_PARQUET_DIR.mkdir(parents=True, exist_ok=True)\n"
            "    patterns = ['data/train-01000.parquet', 'data/train-01001.parquet', 'data/validation-01000.parquet', 'data/test-*.parquet'] if FAST_MODE else ['data/*.parquet']\n"
            "    snapshot_download('Layered-Labs/clearwrist-pediatric-wrist-xray', repo_type='dataset',\n"
            "                      local_dir=str(LOCAL_WORK / 'clearwrist'), allow_patterns=patterns)\n"
            "    PQ_SRC = str(LOCAL_PARQUET_DIR)\n\n"
            "# 如果磁盘空间 >= 60GB，解码成 memmap 可提速训练 5x；否则直接走 Parquet LRU 直读！\n"
            "import shutil\n"
            "free_gb = shutil.disk_usage(str(LOCAL_WORK)).free / (1024**3)\n"
            "print(f'本地磁盘可用空间: {free_gb:.1f} GB')\n"
            "if free_gb >= (12 if FAST_MODE else 55):\n"
            "    DATA_ROOT = build_memmap_from_parquet(PQ_SRC, str(LOCAL_MEMMAP_DIR), splits=('train', 'validation', 'test'))\n"
            "else:\n"
            "    DATA_ROOT = PQ_SRC\n"
            "print('训练 DATA_ROOT =', DATA_ROOT)\n"
        ),
        new_markdown_cell("## 1. 训练 NG-AAF 2×2 消融矩阵 & 同骨干对照（支持断点续跑）"),
        new_code_cell(
            "import subprocess, sys, torch\n\n"
            "EPOCHS = 2 if FAST_MODE else 8\n"
            "STEPS = 80 if FAST_MODE else 400\n"
            "BATCH, ACCUM = HW_PROF['train_batch'], HW_PROF['train_accum']\n"
            "WORKERS = 6 if HW_PROF['vram_gb'] >= 60 else 2\n"
            "# 几何去偏训练协议（freeform_alpha）：用自由形态有机掩码+传统alpha混合切断矩形捷径，\n"
            "# 同时保证 Gen-B(16-bit 泊松梯度域融合) 与 Gen-C(LaMa/SD 生成式修复) 100% 严格训练未见！\n"
            "TRAIN_GEN = 'freeform_alpha'\n"
            "print(f'HW={HW_PROF[\"tier\"]} ({HW_PROF[\"vram_gb\"]}GB) -> batch={BATCH}, accum={ACCUM}, workers={WORKERS}, train_gen={TRAIN_GEN}')\n\n"
            "CORE_CONFIGS = [\n"
            "    'ng_aaf',\n"
            "    'ng_no_artifact',\n"
            "    'ng_no_residual',\n"
            "    'ng_binary_plain',\n"
            "    'convnext_bayar',\n"
            "    'convnext_srm',\n"
            "]\n\n"
            "for cfg in CORE_CONFIGS:\n"
            "    for s in SEEDS:\n"
            "        cmd = [\n"
            "            sys.executable, str(SRC_DIR / 'train_v2.py'),\n"
            "            '--config', cfg, '--backbone', 'convnext_tiny',\n"
            "            '--data-root', DATA_ROOT, '--out-dir', str(CKPTS_R1),\n"
            "            '--crop', '512', '--batch', str(BATCH), '--accum', str(ACCUM),\n"
            "            '--epochs', str(EPOCHS), '--steps-per-epoch', str(STEPS),\n"
            "            '--lr', '3e-4', '--sched', 'onecycle', '--aug-mode', 'r1_robust',\n"
            "            '--train-gen', TRAIN_GEN, '--seed', str(s), '--workers', str(WORKERS), '--resume',\n"
            "        ]\n"
            "        print(f'=== 训练 {cfg} (train_gen={TRAIN_GEN}, seed={s}) ===')\n"
            "        subprocess.run(cmd, check=True)\n\n"
            "# 额外跑一组严格 Gen-A 矩形对照（仅 ng_aaf seed=0），量化矩形捷径 vs 几何去偏对跨生成器泛化的净增益！\n"
            "subprocess.run([\n"
            "    sys.executable, str(SRC_DIR / 'train_v2.py'),\n"
            "    '--config', 'ng_aaf', '--backbone', 'convnext_tiny',\n"
            "    '--data-root', DATA_ROOT, '--out-dir', str(CKPTS_R1 / 'preproc_ablations'),\n"
            "    '--tag', f'ng_aaf_genA_only_ep{EPOCHS}_s0',\n"
            "    '--crop', '512', '--batch', str(BATCH), '--accum', str(ACCUM),\n"
            "    '--epochs', str(EPOCHS), '--steps-per-epoch', str(STEPS),\n"
            "    '--lr', '3e-4', '--sched', 'onecycle', '--aug-mode', 'r1_robust',\n"
            "    '--train-gen', 'gen_a', '--seed', '0', '--workers', str(WORKERS), '--resume',\n"
            "], check=True)\n"
        ),
        new_markdown_cell(
            "## 2. 预处理敏感性消融（归一化、多尺度高斯 $\\sigma$ 与石膏伪影范围）\n"
            "- 归一化消融：`zscore`（去 Anscombe）与 `minmax`\n"
            "- 高斯残差尺度消融：`hp_sigmas = 0.8`, `1.5`, `2.5`（对比默认双尺度 `0.8,1.5`）\n"
            "- 含石膏 `cast` 伪影监督对照：`--include-cast`"
        ),
        new_code_cell(
            "PREPROC_ABLATIONS = [\n"
            "    ('norm_zscore',  ['--norm-mode', 'zscore',   '--hp-sigmas', '0.8,1.5']),\n"
            "    ('norm_minmax',  ['--norm-mode', 'minmax',   '--hp-sigmas', '0.8,1.5']),\n"
            "    ('sigma_0.8',    ['--norm-mode', 'anscombe', '--hp-sigmas', '0.8']),\n"
            "    ('sigma_1.5',    ['--norm-mode', 'anscombe', '--hp-sigmas', '1.5']),\n"
            "    ('sigma_2.5',    ['--norm-mode', 'anscombe', '--hp-sigmas', '2.5']),\n"
            "    ('with_cast',    ['--norm-mode', 'anscombe', '--hp-sigmas', '0.8,1.5', '--include-cast']),\n"
            "]\n\n"
            "# 预处理敏感性消融默认跑 seed=0（Full 模式可按需扩展到 3 seeds）\n"
            "for ab_name, extra_args in PREPROC_ABLATIONS:\n"
            "    cmd = [\n"
            "        sys.executable, str(SRC_DIR / 'train_v2.py'),\n"
            "        '--config', 'ng_aaf', '--backbone', 'convnext_tiny',\n"
            "        '--data-root', DATA_ROOT, '--out-dir', str(CKPTS_R1 / 'preproc_ablations'),\n"
            "        '--tag', f'ng_aaf_ab_{ab_name}_s0',\n"
            "        '--crop', '512', '--batch', str(BATCH), '--accum', str(ACCUM),\n"
            "        '--epochs', str(EPOCHS), '--steps-per-epoch', str(STEPS),\n"
            "        '--lr', '3e-4', '--sched', 'onecycle', '--aug-mode', 'r1_robust',\n"
            "        '--seed', '0', '--workers', '2', '--resume',\n"
            "    ] + extra_args\n"
            "    print(f'=== 预处理消融: {ab_name} ===')\n"
            "    subprocess.run(cmd, check=True)\n"
        ),
        new_markdown_cell(
            "## 3. 立刻在测试集验证 NG-AAF 抗噪（5% 噪声）与跨生成器（Gen-B）提升！"
        ),
        new_code_cell(
            "GEN_B_DIR = str(DRIVE_ROOT / 'hard_benchmarks' / 'gen_b_poisson_test')\n"
            "if Path(GEN_B_DIR, 'provenance.json').is_file():\n"
            "    for cfg in ['ng_aaf', 'ng_no_artifact', 'ng_no_residual', 'ng_binary_plain', 'convnext_bayar']:\n"
            "        ep_tag = '' if EPOCHS == 6 else f'_ep{EPOCHS}'\n"
            "        ckpt = CKPTS_R1 / f'{cfg}_convnext_tiny_r1_robust{ep_tag}_s0.pt'\n"
            "        if ckpt.is_file():\n"
            "            out_j = str(RESULTS_R1 / 'evals' / f'gen_b__{ckpt.stem}.json')\n"
            "            subprocess.run([\n"
            "                sys.executable, str(SRC_DIR / 'eval_full_r1.py'),\n"
            "                '--ckpt', str(ckpt), '--data-root', DATA_ROOT, '--eval-dir', GEN_B_DIR,\n"
            "                '--ops', 'none,noise20,noise50,jp2_r10,dicom_bone',\n"
            "                '--limit', '80' if FAST_MODE else '0',\n"
            "                '--out', out_j,\n"
            "            ], check=True)\n"
            "else:\n"
            "    print('提示：请先运行 Notebook 01 生成 Gen-B 基准后再评测。')\n"
        ),
    ]
    return new_notebook(cells=cells, metadata=_colab_metadata(gpu=True))


def build_nb_03() -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(
            "# 03 — 基线长训收敛性验证（MVSS-Net / IML-ViT / PSCC-Net）与 TruFor 对比\n\n"
            "本笔记本评估已发表取证基线的长训收敛性与 TruFor 零样本/域内微调对比：\n"
            "1. **长训收敛实验（18 epochs / 7,200 steps，原版 3 倍预算 + 各自优化调度）**：\n"
            "   - `mvssnet`（ResNet-50, lr=1e-4, cosine 调度, 18 epochs）\n"
            "   - `imlvit`（MAE ViT-Base, lr=1e-4, cosine 调度 + warmup, 18 epochs）\n"
            "   - `psccnet`（HRNet-W18 @ 256px, lr=2e-4, cosine 调度, 18 epochs）\n"
            "   - 记录逐 epoch 验证集 IoU 收敛轨迹，实证检验是否因原 2,400 steps 欠训练而落后；\n"
            "2. **强基线 TruFor（Guillaro et al., CVPR 2023）**：\n"
            "   - **TruFor Zero-Shot (`trufor_zs`)**：自动下载官方 `TruFor_weights.zip` 在测试集与 Gen-B/Gen-C 零样本评估；\n"
            "   - **TruFor In-Domain Fine-Tune (`trufor_ft`)**：使用本地已附带的 `mit_b2.pth` + `noiseprint++.th` 在同一 `r1_robust` 配方下微调并全维度对比！"
        ),
        new_code_cell(COMMON_ENV_CELL),
        new_code_cell(
            "import subprocess, sys, torch\n"
            "from data_io import build_memmap_from_parquet\n\n"
            "DATA_ROOT = str(LOCAL_MEMMAP_DIR if (LOCAL_MEMMAP_DIR / 'global_index.pkl').is_file() else (\n"
            "    LOCAL_PARQUET_DIR if LOCAL_PARQUET_DIR.is_dir() and any(LOCAL_PARQUET_DIR.glob('train-*.parquet')) else DRIVE_PARQUET_DIR\n"
            "))\n"
            "print('DATA_ROOT =', DATA_ROOT)\n"
            "vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1024**3) if torch.cuda.is_available() else 8\n"
            "print(f'GPU VRAM = {vram_gb:.1f} GB')\n"
        ),
        new_markdown_cell("## 1. TruFor 官方预训练权重零样本评测 (`trufor_zs`)"),
        new_code_cell(
            "BENCH_ROOT = DRIVE_ROOT / 'hard_benchmarks'\n"
            "for bname, bdir in [\n"
            "    ('gen_a_full', str(DRIVE_ROOT / 'tamper_test')),\n"
            "    ('gen_b', str(BENCH_ROOT / 'gen_b_poisson_test')),\n"
            "    ('gen_c_lama', str(BENCH_ROOT / 'gen_c_lama_test')),\n"
            "]:\n"
            "    if not Path(bdir, 'provenance.json').is_file():\n"
            "        print(f'跳过不存在的基准: {bname} ({bdir})')\n"
            "        continue\n"
            "    out_j = str(RESULTS_R1 / 'evals' / f'{bname}__trufor_zeroshot.json')\n"
            "    subprocess.run([\n"
            "        sys.executable, str(SRC_DIR / 'eval_full_r1.py'),\n"
            "        '--config', 'trufor_zs', '--data-root', DATA_ROOT, '--eval-dir', bdir,\n"
            "        '--baselines-root', str(BASELINES_ROOT),\n"
            "        '--ops', 'none,noise50,jp2_r10,dicom_bone',\n"
            "        '--limit', '60' if FAST_MODE else '0',\n"
            "        '--window-batch', '4', '--out', out_j,\n"
            "    ], check=True)\n"
        ),
        new_markdown_cell(
            "## 2. TruFor 域内微调 (`trufor_ft`) 与 MVSS-Net / IML-ViT / PSCC-Net 长训收敛验证\n"
            "- Full 模式默认 `18 epochs × 400 steps = 7,200 updates`（原版的 3 倍），逐 epoch 保存收敛曲线到 Drive；\n"
            "- Fast 模式跑 `3 epochs × 60 steps` 快速验证显存、数据流和前向/反向正确性。"
        ),
        new_code_cell(
            "LONG_EPOCHS = 3 if FAST_MODE else 18\n"
            "LONG_STEPS = 60 if FAST_MODE else 400\n"
            "LONG_DIR = str(CKPTS_R1 / 'baselines_long')\n"
            "WORKERS = 6 if HW_PROF['vram_gb'] >= 60 else 2\n\n"
            "# (config, crop, lr, sched, micro_batch, accum, tag_suffix)\n"
            "is_big = HW_PROF['vram_gb'] >= 60\n"
            "BASELINE_SPECS = [\n"
            "    ('trufor_ft', 512, '1.5e-4', 'cosine', 16 if is_big else (8 if vram_gb >= 20 else 4), 1 if is_big else (2 if vram_gb >= 20 else 4), ''),\n"
            "    ('mvssnet',   512, '1e-4',   'cosine', 16 if vram_gb >= 20 else 8, 1 if vram_gb >= 20 else 2, ''),\n"
            "    ('imlvit',    512, '1e-4',   'cosine', 16 if is_big else (8 if vram_gb >= 20 else 4), 1 if is_big else (2 if vram_gb >= 20 else 4), ''),\n"
            "    ('psccnet',   256, '2e-4',   'cosine', 16 if is_big else 8, 1 if is_big else 2, '_c256'),\n"
            "]\n"
            "if HW_PROF['pscc_512_ok']:\n"
            "    # H100/A100 80GB 专属解锁：512px 全分辨率 PSCC-Net 同分辨率公平对比！\n"
            "    BASELINE_SPECS.append(('psccnet', 512, '2e-4', 'cosine', 8, 2, '_c512'))\n"
            "    print('🚀 检测到 80GB 大显存，已解锁 PSCC-Net 512px 全分辨率长训对比！')\n\n"
            "for cfg, crop, lr, sched, bs, acc, suf in BASELINE_SPECS:\n"
            "    for s in SEEDS:\n"
            "        cmd = [\n"
            "            sys.executable, str(SRC_DIR / 'train_v2.py'),\n"
            "            '--config', cfg, '--data-root', DATA_ROOT,\n"
            "            '--baselines-root', str(BASELINES_ROOT),\n"
            "            '--out-dir', LONG_DIR,\n"
            "            '--tag', f'{cfg}{suf}_long_ep{LONG_EPOCHS}_r1_s{s}',\n"
            "            '--crop', str(crop), '--batch', str(bs), '--accum', str(acc),\n"
            "            '--epochs', str(LONG_EPOCHS), '--steps-per-epoch', str(LONG_STEPS),\n"
            "            '--lr', lr, '--sched', sched, '--aug-mode', 'r1_robust',\n"
            "            '--train-gen', 'freeform_alpha',\n"
            "            '--seed', str(s), '--workers', str(WORKERS), '--resume',\n"
            "        ]\n"
            "        print(f'=== 长训基线: {cfg}{suf} (crop={crop}, ep={LONG_EPOCHS}, lr={lr}, seed={s}) ===')\n"
            "        subprocess.run(cmd, check=True)\n"
        ),
        new_markdown_cell("## 3. 评测长训基线与 TruFor-FT（检验长训后差距是否收敛）"),
        new_code_cell(
            "GEN_B_DIR = str(BENCH_ROOT / 'gen_b_poisson_test')\n"
            "for ckpt in sorted(Path(LONG_DIR).glob('*.pt')):\n"
            "    if ckpt.name.endswith('_last.pt'):\n"
            "        continue\n"
            "    win = 256 if ('psccnet' in ckpt.name and '_c512' not in ckpt.name) else 512\n"
            "    for bname, bdir in [\n"
            "        ('gen_a_full', str(DRIVE_ROOT / 'tamper_test')),\n"
            "        ('gen_b', GEN_B_DIR),\n"
            "        ('gen_c_lama', str(BENCH_ROOT / 'gen_c_lama_test')),\n"
            "    ]:\n"
            "        if not Path(bdir, 'provenance.json').is_file():\n"
            "            continue\n"
            "        out_j = str(RESULTS_R1 / 'evals' / f'{bname}__{ckpt.stem}.json')\n"
            "        cmd = [\n"
            "            sys.executable, str(SRC_DIR / 'eval_full_r1.py'),\n"
            "            '--ckpt', str(ckpt), '--data-root', DATA_ROOT, '--eval-dir', bdir,\n"
            "            '--baselines-root', str(BASELINES_ROOT),\n"
            "            '--ops', 'none,scale80,blur7,noise50,jp2_r10,dicom_bone',\n"
            "            '--win', str(win), '--stride', str(int(win * 3 // 4)),\n"
            "            '--limit', '60' if FAST_MODE else '0',\n"
            "            '--window-batch', str(HW_PROF['window_batch']), '--out', out_j,\n"
            "        ]\n"
            "        if bname == 'gen_a_full':\n"
            "            cmd += ['--export-npz', str(RESULTS_R1 / 'npz' / f'{bname}__{ckpt.stem}.npz')]\n"
            "        subprocess.run(cmd, check=True)\n"
        ),
    ]
    return new_notebook(cells=cells, metadata=_colab_metadata(gpu=True))


def build_nb_04() -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(
            "# 04 — 第二公开带 Patient ID 的非腕部 X 光数据集外部验证\n\n"
            "本笔记本在第二公开带真实 Patient ID 的成人胸片数据集上执行跨解剖部位外部验证：\n"
            "1. **默认免密方案（`hf_nih`）**：直接从 HuggingFace 公开镜像流式拉取带真实 `patient_id` 的**成人胸片（NIH ChestX-ray14）**子集，无需人工审批或 Kaggle 凭据；\n"
            "2. **可选 16-bit DICOM 方案（`kaggle_rsna`）**：如已配置 `kaggle.json`，可一键拉取 **RSNA Pneumonia Detection Challenge** 原生 16-bit DICOM 胸片与肺炎病灶标注框；\n"
            "3. 严格执行**患者隔离划分与供体审计**（强制 0 同患者供体、0 跨划分供体，输出 `external_audit.json`）；\n"
            "4. 在成人胸片 Gen-A 与 Gen-B（自由形态泊松无缝编辑）上评测全部腕部训练模型（`NG-AAF`, 旧版 `AAF`, `binary_plain`, `MVSS-Net`, `IML-ViT`, `TruFor`）的**跨解剖部位零样本泛化**（含患者级 95% Bootstrap CI 与病例级误报率）！"
        ),
        new_code_cell(COMMON_ENV_CELL),
        new_code_cell(
            "import subprocess, sys\n\n"
            "# 数据源选择：'hf_nih'（推荐，免密公开直下成人胸片）或 'kaggle_rsna'（需 kaggle.json）\n"
            "EXT_SOURCE = 'hf_nih'\n"
            "EXT_WORK = str(DRIVE_ROOT / 'external_chest_xray')\n"
            "MAX_EXT_IMAGES = 60 if FAST_MODE else 400\n\n"
            "# 如需使用 RSNA 原生 16-bit DICOM，将 EXT_SOURCE 改为 'kaggle_rsna' 并提前上传 kaggle.json：\n"
            "LOCAL_RSNA_DCM = ''\n"
            "LOCAL_RSNA_CSV = ''\n"
            "if EXT_SOURCE == 'kaggle_rsna':\n"
            "    !pip -q install kaggle\n"
            "    # 请确保 ~/.kaggle/kaggle.json 已存在\n"
            "    !kaggle competitions download -c rsna-pneumonia-detection-challenge -p /content/rsna_raw\n"
            "    !unzip -q -o /content/rsna_raw/rsna-pneumonia-detection-challenge.zip -d /content/rsna_raw\n"
            "    LOCAL_RSNA_DCM = '/content/rsna_raw/stage_2_train_images'\n"
            "    LOCAL_RSNA_CSV = '/content/rsna_raw/stage_2_train_labels.csv'\n\n"
            "# 同时构造外部胸片 Gen-A 与 Gen-B 困难测试集并执行供体隔离审计\n"
            "for gen in ('gen_a', 'gen_b'):\n"
            "    cmd = [\n"
            "        sys.executable, str(SRC_DIR / 'external_dataset.py'),\n"
            "        '--action', 'prepare', '--source', EXT_SOURCE,\n"
            "        '--work-dir', EXT_WORK, '--generator', gen,\n"
            "        '--max-images', str(MAX_EXT_IMAGES),\n"
            "    ]\n"
            "    if LOCAL_RSNA_DCM:\n"
            "        cmd += ['--local-dir', LOCAL_RSNA_DCM, '--local-csv', LOCAL_RSNA_CSV]\n"
            "    subprocess.run(cmd, check=True)\n"
        ),
        new_markdown_cell("## 1. 跨解剖部位（儿科腕部 -> 成人胸片）零样本评估"),
        new_code_cell(
            "ext_models = []\n"
            "# 自动收集新训练的 NG-AAF / 消融 / 长训基线 + 旧权重 + TruFor Zero-Shot\n"
            "for p in sorted(CKPTS_R1.rglob('*.pt')):\n"
            "    if p.name.endswith('_last.pt') or 'preproc_ablations' in str(p):\n"
            "        continue\n"
            "    if '_s0.pt' in p.name or (not FAST_MODE):\n"
            "        ext_models.append((p.stem, str(p), ''))\n"
            "for pat in ['aaf_convnext_tiny_d60_s0', 'binary_plain_convnext_tiny_d60_s0',\n"
            "            'mvssnet_convnext_tiny_d60_s0', 'imlvit_convnext_tiny_d60_s0']:\n"
            "    p = LEGACY_CKPTS / f'{pat}.pt'\n"
            "    if p.is_file():\n"
            "        ext_models.append((f'legacy_{pat}', str(p), ''))\n"
            "ext_models.append(('trufor_zeroshot', '', 'trufor_zs'))\n\n"
            "print(f'待执行外部胸片评估的模型数: {len(ext_models)}')\n"
            "for gen in ('gen_a', 'gen_b'):\n"
            "    for tag, ckpt_p, cfg_ov in ext_models:\n"
            "        win = 256 if 'psccnet' in tag else 512\n"
            "        out_j = str(RESULTS_R1 / 'external' / f'ext_{gen}__{tag}.json')\n"
            "        cmd = [\n"
            "            sys.executable, str(SRC_DIR / 'external_dataset.py'),\n"
            "            '--action', 'evaluate', '--work-dir', EXT_WORK, '--generator', gen,\n"
            "            '--baselines-root', str(BASELINES_ROOT),\n"
            "            '--ops', 'none,noise50,jp2_r10,dicom_bone',\n"
            "            '--win', str(win), '--stride', str(int(win * 3 // 4)),\n"
            "            '--n-boot', '200' if FAST_MODE else '1000',\n"
            "            '--out', out_j,\n"
            "        ]\n"
            "        if ckpt_p:\n"
            "            cmd += ['--ckpt', ckpt_p]\n"
            "        if cfg_ov:\n"
            "            cmd += ['--config', cfg_ov]\n"
            "        print(f'>>> 外部验证 [{gen}] x [{tag}]')\n"
            "        subprocess.run(cmd, check=True)\n"
        ),
        new_markdown_cell(
            "## 2. 一键在 Colab 端先执行结果完整性自检与汇总预览\n"
            "生成 `R1_EXPERIMENTS_SUMMARY.md` 与 `r1_master_facts.json` 到 `Drive/IoTJ_R1_Workspace/results_r1/`，下载整个 `results_r1/` 文件夹即可用于本地汇总分析与制表。"
        ),
        new_code_cell(
            "subprocess.run([\n"
            "    sys.executable, str(SRC_DIR / 'sync_results_to_local.py'),\n"
            "    '--results-dir', str(RESULTS_R1),\n"
            "    '--out-dir', str(RESULTS_R1),\n"
            "], check=True)\n"
            "print(Path(RESULTS_R1 / 'R1_EXPERIMENTS_SUMMARY.md').read_text(encoding='utf-8')[:4000])\n"
        ),
    ]
    return new_notebook(cells=cells, metadata=_colab_metadata(gpu=True))


def main() -> None:
    builders = {
        "00_setup_and_gpu_benchmark.ipynb": build_nb_00,
        "01_hard_benchmarks_and_full_test_eval.ipynb": build_nb_01,
        "02_train_aaf_v2_and_ablations.ipynb": build_nb_02,
        "03_baselines_long_train_and_trufor.ipynb": build_nb_03,
        "04_external_dataset_validation.ipynb": build_nb_04,
    }
    for fname, fn in builders.items():
        nb = fn()
        nbformat.validate(nb)
        out_p = OUT_DIR / fname
        with open(out_p, "w", encoding="utf-8") as fh:
            nbformat.write(nb, fh)
        # Double-check strict JSON loadability
        with open(out_p, "r", encoding="utf-8") as fh:
            parsed = json.load(fh)
        assert parsed["nbformat"] == 4
        print(f"[OK] {fname} ({len(parsed['cells'])} cells, nbformat v{parsed['nbformat']}.{parsed['nbformat_minor']})")


if __name__ == "__main__":
    main()
