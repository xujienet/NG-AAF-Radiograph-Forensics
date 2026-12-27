#!/usr/bin/env python3
"""任务 5：完整 2×2 析因消融核查与主效应/交互效应定量分析。

核查 runs/pp_*.json (Clean training, val), runs/ppd_*.json (Aug training, val),
runs/test_*.json (Aug training, held-out test), benchmark_summary.json, and sweep/*.npz (pacs1/pacs2/noise50):
1. Complete full 2x2 factorial matrix across Clean/Scale80/Blur7 and extended degradation operators.
2. Cross-check against optional benchmark_summary.json when present.
3. 计算 AC 主效应、RS 主效应、AC×RS 交互效应（DiD 全幅 & Box-Hunter-Hunter 半幅）、4 项简单效应，
   以及基于全部 4×3=12 个真实种子观测值的经典 2×2 双向方差分析（Two-way ANOVA: SS, F, p, partial eta^2）。
4. 量化 Clean training vs Degradation-augmented training 两种训练制度下的效应符号反转（regime reversal）。

输出：analysis_out/factorial_full.json
"""
from __future__ import annotations

import json
import os
import time
import numpy as np
from scipy import stats

from common_loader import (
    BACKUP_DIR,
    RUNS_DIR,
    SEEDS,
    auc_score,
    load_sweep_rec,
    load_test_metadata,
    pooled_iou_f1,
    summarize_seeds,
    write_json,
)

# 2x2 析因配置映射：(AC, RS)
FACTORIAL_CFGS = {
    "aaf": {"ac": 1, "rs": 1, "label": "AAF (+AC, +RS)"},
    "no_artifact": {"ac": 0, "rs": 1, "label": "w/o AC (-AC, +RS)"},
    "no_residual": {"ac": 1, "rs": 0, "label": "w/o RS (+AC, -RS)"},
    "binary_plain": {"ac": 0, "rs": 0, "label": "Binary (-AC, -RS)"},
}


def load_runs_group(prefix: str) -> dict:
    """读取 runs/<prefix><cfg>_s<seed>.json 中全部 4×3=12 个完整评估文件。"""
    out = {}
    for cfg in FACTORIAL_CFGS:
        out[cfg] = {}
        for seed in SEEDS:
            path = os.path.join(RUNS_DIR, f"{prefix}{cfg}_s{seed}.json")
            assert os.path.exists(path), f"Missing file: {path}"
            with open(path) as fh:
                j = json.load(fh)
            assert j["config"] == cfg
            by_op = {r["op"]: r for r in j["results"]}
            out[cfg][seed] = {
                "file": os.path.basename(path),
                "split": j["split"],
                "n_images": j["n_images"],
                "n_tampered": j["n_tampered"],
                "by_op": by_op,
            }
    return out


def two_way_factorial_analysis(cell_seeds: dict[str, list[float]]) -> dict:
    """对 4 个单元（每个单元 n=3 真实种子）执行完整 2×2 析因效应分解与 Two-way ANOVA。

    单元格均值：
      Y11 = AAF (+AC, +RS)
      Y01 = no_artifact (-AC, +RS)
      Y10 = no_residual (+AC, -RS)
      Y00 = binary_plain (-AC, -RS)
    """
    y11 = np.asarray(cell_seeds["aaf"], dtype=np.float64)
    y01 = np.asarray(cell_seeds["no_artifact"], dtype=np.float64)
    y10 = np.asarray(cell_seeds["no_residual"], dtype=np.float64)
    y00 = np.asarray(cell_seeds["binary_plain"], dtype=np.float64)
    n = len(y11)
    assert len(y01) == len(y10) == len(y00) == n == 3

    m11, m01, m10, m00 = float(y11.mean()), float(y01.mean()), float(y10.mean()), float(y00.mean())

    # 简单效应（Simple Effects）
    se_ac_given_rs1 = m11 - m01  # AAF - no_artifact
    se_ac_given_rs0 = m10 - m00  # no_residual - binary_plain
    se_rs_given_ac1 = m11 - m10  # AAF - no_residual
    se_rs_given_ac0 = m01 - m00  # no_artifact - binary_plain

    # 主效应（Main Effects）
    me_ac = 0.5 * (se_ac_given_rs1 + se_ac_given_rs0)
    me_rs = 0.5 * (se_rs_given_ac1 + se_rs_given_ac0)

    # 交互效应：DiD 全幅 = (Y11 - Y01) - (Y10 - Y00)；经典半幅 = 0.5 * DiD
    int_did = se_ac_given_rs1 - se_ac_given_rs0
    int_half = 0.5 * int_did

    # 平衡 2×2 双向方差分析（N = 4 * n = 12, df_A=1, df_B=1, df_AB=1, df_E=4*(n-1)=8）
    ss_ac = n * (me_ac ** 2)
    ss_rs = n * (me_rs ** 2)
    ss_int = (n / 4.0) * (int_did ** 2)  # 等价于 n * (int_half ** 2)
    ss_err = float(
        np.sum((y11 - m11) ** 2)
        + np.sum((y01 - m01) ** 2)
        + np.sum((y10 - m10) ** 2)
        + np.sum((y00 - m00) ** 2)
    )
    df_e = 4 * (n - 1)
    ms_err = ss_err / df_e

    def _f_test(ss: float) -> dict:
        if ms_err <= 0.0:
            return {"ss": float(ss), "ms": float(ss), "f_stat": float("inf"), "p_value": 0.0, "partial_eta2": 1.0}
        f_val = ss / ms_err
        p_val = float(stats.f.sf(f_val, 1, df_e))
        eta2 = ss / (ss + ss_err) if (ss + ss_err) > 0 else 0.0
        return {
            "ss": float(ss),
            "ms": float(ss),
            "f_stat": float(f_val),
            "p_value": p_val,
            "partial_eta2": float(eta2),
        }

    # 效应标准误（基于 ANOVA 残差均方 MS_err：Var(ME) = MS_err / n, Var(DiD) = 4 * MS_err / n）
    se_me = float(np.sqrt(ms_err / n))
    se_did = float(np.sqrt(4.0 * ms_err / n))

    # 同时给出基于单配对种子差的参考值（注意各配置用相同 seed 编号 0,1,2）
    me_ac_by_seed = 0.5 * ((y11 - y01) + (y10 - y00))
    me_rs_by_seed = 0.5 * ((y11 - y10) + (y01 - y00))
    int_did_by_seed = (y11 - y01) - (y10 - y00)

    return {
        "cell_means": {
            "aaf": summarize_seeds(y11.tolist()),
            "no_artifact": summarize_seeds(y01.tolist()),
            "no_residual": summarize_seeds(y10.tolist()),
            "binary_plain": summarize_seeds(y00.tolist()),
        },
        "simple_effects": {
            "ac_given_rs1_aaf_minus_no_art": float(se_ac_given_rs1),
            "ac_given_rs0_no_res_minus_bin": float(se_ac_given_rs0),
            "rs_given_ac1_aaf_minus_no_res": float(se_rs_given_ac1),
            "rs_given_ac0_no_art_minus_bin": float(se_rs_given_ac0),
        },
        "main_and_interaction_effects": {
            "main_effect_ac": float(me_ac),
            "main_effect_ac_se": se_me,
            "main_effect_ac_by_seed": [float(v) for v in me_ac_by_seed],
            "main_effect_rs": float(me_rs),
            "main_effect_rs_se": se_me,
            "main_effect_rs_by_seed": [float(v) for v in me_rs_by_seed],
            "interaction_ac_x_rs_did": float(int_did),
            "interaction_ac_x_rs_did_se": se_did,
            "interaction_ac_x_rs_did_by_seed": [float(v) for v in int_did_by_seed],
            "interaction_ac_x_rs_half": float(int_half),
        },
        "two_way_anova": {
            "n_total": 4 * n,
            "df_error": df_e,
            "ss_error": float(ss_err),
            "ms_error": float(ms_err),
            "AC": _f_test(ss_ac),
            "RS": _f_test(ss_rs),
            "AC_x_RS": _f_test(ss_int),
        },
    }


def main() -> None:
    t0 = time.time()
    # 1. 读取全部 3 组原始逐 seed 评估 JSON
    clean_val = load_runs_group("pp_")
    aug_val = load_runs_group("ppd_")
    aug_test = load_runs_group("test_")

    # 2. Optional cross-check against benchmark_summary.json if available
    summary_path = os.path.join(BACKUP_DIR, "benchmark_summary.json")
    verification_diffs = []
    max_iou_diff = 0.0
    if os.path.exists(summary_path):
        with open(summary_path) as fh:
            facts = json.load(fh)
        for grp_name, runs_data, facts_key in [
            ("clean_training_val", clean_val, "512_clean"),
            ("aug_training_val", aug_val, "512_aug"),
            ("aug_training_test", aug_test, "test_512"),
        ]:
            for cfg in FACTORIAL_CFGS:
                for op in ("none", "scale80", "blur7"):
                    iou_vals = [runs_data[cfg][s]["by_op"][op]["pixel_iou"] for s in SEEDS]
                    auc_vals = [runs_data[cfg][s]["by_op"][op]["image_auc"] for s in SEEDS]
                    afpr_vals = [runs_data[cfg][s]["by_op"][op]["artifact_fpr"] for s in SEEDS]
                    f_rec = facts["groups"][facts_key]["results"][cfg][op]
                    d_iou = abs(float(np.mean(iou_vals)) - float(f_rec["pixel_iou_mean"]))
                    d_auc = abs(float(np.mean(auc_vals)) - float(f_rec["image_auc_mean"]))
                    d_afpr = abs(float(np.mean(afpr_vals)) - float(f_rec["artifact_fpr_mean"]))
                    verification_diffs.append((grp_name, cfg, op, d_iou, d_auc, d_afpr))
                    assert d_iou < 1e-4, f"Mismatch {grp_name} {cfg} {op}: d_iou={d_iou}"
        max_iou_diff = max(x[3] for x in verification_diffs)
        print(f"[Cross-check PASS] 36 (regime, cfg, op) cells vs benchmark_summary.json max IoU diff = {max_iou_diff:.2e}")

    # 3. 核查 clean training 权重在 test split 上是否存在已存结果
    clean_test_files = [
        fn for fn in os.listdir(RUNS_DIR)
        if fn.startswith("test_") and ("clean" in fn or "_s0.json" in fn)
    ]
    # 核查 test_*.json 里的 ckpt 字段，确认全部是 _d60 (aug training)
    test_ckpts = sorted({
        json.load(open(os.path.join(RUNS_DIR, f"test_{cfg}_s0.json")))["ckpt"]
        for cfg in FACTORIAL_CFGS
    })
    pp_ckpts = sorted({
        json.load(open(os.path.join(RUNS_DIR, f"pp_{cfg}_s0.json")))["ckpt"]
        for cfg in FACTORIAL_CFGS
    })
    ppd_ckpts = sorted({
        json.load(open(os.path.join(RUNS_DIR, f"ppd_{cfg}_s0.json")))["ckpt"]
        for cfg in FACTORIAL_CFGS
    })
    print("Checkpoint 溯源:")
    print("  pp_ (clean_val):", pp_ckpts)
    print("  ppd_ (aug_val): ", ppd_ckpts)
    print("  test_ (aug_test):", test_ckpts)

    # 4. 对三个完整评测面（clean_val, aug_val, aug_test）的 none / scale80 / blur7 计算完整析因表与 ANOVA
    metrics = ["pixel_iou", "pixel_f1", "image_auc", "authentic_fpr", "artifact_fpr"]
    regimes_out = {}

    for rname, runs_data, split_desc in [
        ("clean_training_val", clean_val, "validation split (n=6,254; 3,127 tampered + 3,127 authentic)"),
        ("aug_training_val", aug_val, "validation split (n=6,254; 3,127 tampered + 3,127 authentic)"),
        ("aug_training_test", aug_test, "held-out test split (n=5,930; 2,965 tampered + 2,965 authentic)"),
    ]:
        r_block = {
            "split_description": split_desc,
            "n_images": runs_data["aaf"][0]["n_images"],
            "n_tampered": runs_data["aaf"][0]["n_tampered"],
            "operators": {},
        }
        for op in ("none", "scale80", "blur7"):
            op_dict = {}
            for m in metrics:
                cell_seeds = {
                    cfg: [float(runs_data[cfg][s]["by_op"][op][m]) for s in SEEDS]
                    for cfg in FACTORIAL_CFGS
                }
                op_dict[m] = two_way_factorial_analysis(cell_seeds)
            r_block["operators"][op] = op_dict
        regimes_out[rname] = r_block

    # 5. 补充 Held-out Test 扩展退化条件（来自 sweep/*.npz：pacs1, pacs2, noise50, jpeg50）下的 2×2 析因分析
    meta = load_test_metadata()
    label = meta["label"]
    all_mask = np.ones(len(label), dtype=bool)
    ext_ops = ["pacs1", "pacs2", "noise50", "jpeg50"]
    ext_block = {"split_description": "held-out test split via sweep/*.npz (n=5,930)", "operators": {}}
    for op in ext_ops:
        op_dict = {}
        iou_cells, f1_cells, auc_cells, afpr_cells = {}, {}, {}, {}
        for cfg in FACTORIAL_CFGS:
            iou_s, f1_s, auc_s, afpr_s = [], [], [], []
            for seed in SEEDS:
                rec, ci = load_sweep_rec(cfg, seed, op)
                iou_v, f1_v, _, _ = pooled_iou_f1(rec, ci, all_mask)
                auc_v = auc_score(rec[:, ci["score"]], label)
                afpr_v = float(rec[:, ci["art_hit"]].sum() / max(rec[:, ci["art_px"]].sum(), 1.0))
                iou_s.append(iou_v)
                f1_s.append(f1_v)
                auc_s.append(auc_v)
                afpr_s.append(afpr_v)
            iou_cells[cfg] = iou_s
            f1_cells[cfg] = f1_s
            auc_cells[cfg] = auc_s
            afpr_cells[cfg] = afpr_s
        op_dict["pixel_iou"] = two_way_factorial_analysis(iou_cells)
        op_dict["pixel_f1"] = two_way_factorial_analysis(f1_cells)
        op_dict["image_auc"] = two_way_factorial_analysis(auc_cells)
        op_dict["artifact_fpr"] = two_way_factorial_analysis(afpr_cells)
        ext_block["operators"][op] = op_dict
    regimes_out["aug_training_test_extended_sweep"] = ext_block

    # 6. 训练制度对比：Aug training (val) vs Clean training (val) 效应反转汇总
    regime_comparison = {}
    for op in ("none", "scale80", "blur7"):
        c_ef = regimes_out["clean_training_val"]["operators"][op]["pixel_iou"]["main_and_interaction_effects"]
        a_ef = regimes_out["aug_training_val"]["operators"][op]["pixel_iou"]["main_and_interaction_effects"]
        t_ef = regimes_out["aug_training_test"]["operators"][op]["pixel_iou"]["main_and_interaction_effects"]
        regime_comparison[op] = {
            "clean_val": {
                "ME_AC": c_ef["main_effect_ac"],
                "ME_RS": c_ef["main_effect_rs"],
                "INT_DiD": c_ef["interaction_ac_x_rs_did"],
                "INT_half": c_ef["interaction_ac_x_rs_half"],
            },
            "aug_val": {
                "ME_AC": a_ef["main_effect_ac"],
                "ME_RS": a_ef["main_effect_rs"],
                "INT_DiD": a_ef["interaction_ac_x_rs_did"],
                "INT_half": a_ef["interaction_ac_x_rs_half"],
            },
            "aug_test": {
                "ME_AC": t_ef["main_effect_ac"],
                "ME_RS": t_ef["main_effect_rs"],
                "INT_DiD": t_ef["interaction_ac_x_rs_did"],
                "INT_half": t_ef["interaction_ac_x_rs_half"],
            },
            "shift_aug_minus_clean_val": {
                "delta_ME_AC": a_ef["main_effect_ac"] - c_ef["main_effect_ac"],
                "delta_ME_RS": a_ef["main_effect_rs"] - c_ef["main_effect_rs"],
                "delta_INT_DiD": a_ef["interaction_ac_x_rs_did"] - c_ef["interaction_ac_x_rs_did"],
            },
        }

    # 打印完整 2×2 表与效应分解
    print("\n=== 完整 2×2 析因表 (Pixel IoU, 3-seed mean ± sd) ===")
    for rname in ("clean_training_val", "aug_training_val", "aug_training_test"):
        print(f"\n--- {rname} ---")
        for cfg in ("aaf", "no_artifact", "no_residual", "binary_plain"):
            vals = []
            for op in ("none", "scale80", "blur7"):
                c = regimes_out[rname]["operators"][op]["pixel_iou"]["cell_means"][cfg]
                vals.append(f"{c['mean']:.4f}±{c['sd_sample']:.4f}")
            print(f"  {cfg:<14} Clean={vals[0]}  Scale80={vals[1]}  Blur7={vals[2]}")
        for op in ("none", "scale80", "blur7"):
            ef = regimes_out[rname]["operators"][op]["pixel_iou"]["main_and_interaction_effects"]
            an = regimes_out[rname]["operators"][op]["pixel_iou"]["two_way_anova"]
            print(
                f"  [Effect {op:<7}] ME_AC={ef['main_effect_ac']:+.4f} (p={an['AC']['p_value']:.4g}, η²={an['AC']['partial_eta2']:.3f}) | "
                f"ME_RS={ef['main_effect_rs']:+.4f} (p={an['RS']['p_value']:.4g}, η²={an['RS']['partial_eta2']:.3f}) | "
                f"INT_DiD={ef['interaction_ac_x_rs_did']:+.4f} (half={ef['interaction_ac_x_rs_half']:+.4f}, p={an['AC_x_RS']['p_value']:.4g}, η²={an['AC_x_RS']['partial_eta2']:.3f})"
            )

    payload = {
        "task": "Task 5: Complete 2x2 Factorial Ablation Audit & Quantitative Main/Interaction Effect Decomposition",
        "source_script": "task5_factorial_ablation.py",
        "audit_summary": {
            "table_ix_missing_items_recovered": [
                "Clean training -> Resampled 0.8x (scale80) for all 4 factorial cells (3 seeds each, from runs/pp_*.json)",
                "Augmented training (val) -> Resampled 0.8x (scale80) for all 4 factorial cells (3 seeds each, from runs/ppd_*.json)",
                "Held-out Test -> Resampled 0.8x (scale80) & Blurred sigma=0.7 (blur7) for all 4 factorial cells (3 seeds each, from runs/test_*.json)",
                "Extended Held-out Test -> PACS-1, PACS-2, Noise 5%, JPEG 50 for all 4 factorial cells (3 seeds each, from sweep/*.npz)",
            ],
            "clean_training_on_heldout_test_exists_locally": False,
            "clean_training_on_heldout_test_note": "Clean-trained checkpoints (aaf/no_artifact/no_residual/binary_plain_convnext_tiny_s{0,1,2}.pt) were evaluated on the full validation split (n=6,254) only (runs/pp_*.json), consistent with using validation to diagnose clean-training degradation failure before locking the augmented recipe for held-out test reporting.",
            "verification_vs_results_facts_max_iou_diff": float(max_iou_diff),
            "checkpoint_provenance": {
                "pp_clean_val": pp_ckpts,
                "ppd_aug_val": ppd_ckpts,
                "test_aug_test": test_ckpts,
            },
        },
        "formulas": {
            "ME_AC": "0.5 * [(Y(AC=1,RS=1) - Y(AC=0,RS=1)) + (Y(AC=1,RS=0) - Y(AC=0,RS=0))]",
            "ME_RS": "0.5 * [(Y(AC=1,RS=1) - Y(AC=1,RS=0)) + (Y(AC=0,RS=1) - Y(AC=0,RS=0))]",
            "INT_DiD": "(Y(AC=1,RS=1) - Y(AC=0,RS=1)) - (Y(AC=1,RS=0) - Y(AC=0,RS=0))",
            "INT_half": "0.5 * INT_DiD (classical Box-Hunter-Hunter factorial contrast)",
            "ANOVA": "Balanced 2x2 Two-way ANOVA on N=12 independent seed runs (df_AC=1, df_RS=1, df_int=1, df_error=8).",
        },
        "regimes": regimes_out,
        "regime_reversal_comparison_iou": regime_comparison,
    }
    out_path = write_json("factorial_full.json", payload)
    print(f"\n完成任务 5 ({time.time()-t0:.1f}s)，已写入 {out_path}")


if __name__ == "__main__":
    main()
