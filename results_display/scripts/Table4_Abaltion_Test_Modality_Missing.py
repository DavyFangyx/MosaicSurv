"""
Collect Table 4（_Modality_Missing 子实验）A1/A2 单因素消融汇总。

A 组按 A1 读出头（mosaic_surv / _single_enum / _multi）和 A2 训练增强
（mosaic_surv / _noenum / _nodropout）分别组织，每个子表共享主模型
mosaic_surv 作同批次参照，共五个不同模型。本子实验采用 Table2 式的缺失模态
评测（EVAL_MODALITIES=all + MISSING_MODE=model_gen：每个模型只训一次
三模态，推理期生成缺失模态并跑 7 个子集 eval）。协议与 Table2 对齐
（L0 / cell_norm / uni_v1），主模型同批次重跑作参照。

Default input:
    results/Table4_Abaltion_Test/_Modality_Missing/{study}__L0__cell_norm__uni_v1/
        {model}/eval_subsets/{P,C,G,PC,PG,CG,PCG}/test_result.csv
        （PCG 回退 {model}/test_result.csv）

Default outputs:
    results_display/Table4_Abaltion_Test/_Modality_Missing/summary_A1_head_missing.csv
    results_display/Table4_Abaltion_Test/_Modality_Missing/summary_A2_augmentation_missing.csv
        （Table2 summary 式双层行：(subset, model) x 7 数据集 + mean）
    results_display/Table4_Abaltion_Test/_Modality_Missing/baseline_ranking_A1_head.png
    results_display/Table4_Abaltion_Test/_Modality_Missing/baseline_ranking_A2_augmentation.png

L1 并行批次：训练结果在 Table4_Abaltion_Test_L1/_Modality_Missing，展示仍镜像
L0 目录结构，写入 results_display_l1/Table4_Abaltion_Test/_Modality_Missing：
    python results_display/scripts/Table4_Abaltion_Test_Modality_Missing.py \
      --group-dir Table4_Abaltion_Test_L1/_Modality_Missing \
      --output-root results_display_l1
        （数据集行数 = len(STUDY_SPECS)（当前 7：BRCA/COAD/KIRC/KIRP/LIHC/LUAD/LUSC）
        x 8 列（7 子集 + MEAN）的排名图，与 Table2 构图一致）

兄弟实验（_Cindex_Main 子实验，A/B/C 三组完整模态 C-index）见
Table4_Abaltion_Test_Cindex_Main.py。
"""

from __future__ import annotations

import argparse
import csv
import datetime
import math
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from model_names import display_name
from archive_utils import read_fold_cindex

GROUP_DIR = "Table4_Abaltion_Test/_Modality_Missing"
DISPLAY_DIR = "Table4_Abaltion_Test/_Modality_Missing"
PCG_SELECTION_GROUP_DIR = "Table4_Abaltion_Test/_Cindex_Main_pcg_select_v2"
PCG_SELECTION_MODELS = {
    "mosaic_surv_single_enum",
    "mosaic_surv_multi",
    "mosaic_surv_twostage",
    "mosaic_surv_frozen",
}

STUDY_SPECS = [
    ("BRCA", "tcga_brca"),
    ("COAD", "tcga_coad"),
    ("KIRC", "tcga_kirc"),
    ("KIRP", "tcga_kirp"),
    ("LIHC", "tcga_lihc"),
    # 主线 7 数据集：原 5 数据集 + LUAD/LUSC（与 Table1/Table2 主线 cohort 一致）。
    ("LUAD", "tcga_luad"),
    ("LUSC", "tcga_lusc"),
]

# A1 读出头、A2 训练增强，各自与主模型组成一张单因素对照表；顺序即表格行序
# （统一命名：变体在前、主模型 MOSAIC-Surv 最后）。
A_GROUPS = {
    "A1_head": [
        "mosaic_surv_single_enum",
        "mosaic_surv_multi",
        "mosaic_surv",
    ],
    "A2_augmentation": [
        "mosaic_surv_noenum",
        "mosaic_surv_nodropout",
        "mosaic_surv",
    ],
}
ALL_MODELS = list(dict.fromkeys(
    model for models in A_GROUPS.values() for model in models
))

GROUP_TITLES = {
    "A1_head": "A1: head structure",
    "A2_augmentation": "A2: training augmentation",
}

SUBSETS = ["P", "C", "G", "PC", "PG", "CG", "PCG"]

# 表/图标签统一命名：主模型 MOSAIC-Surv、变体 MOSAIC-Surv w/ X。
def ablation_label(model: str) -> str:
    name = display_name(model)
    if name == "Mosaic-Surv (Ours)":
        return "MOSAIC-Surv"
    if name.startswith("Mosaic-Surv "):
        return "MOSAIC-Surv" + name[len("Mosaic-Surv"):]
    return name


MODEL_COLORS = {
    "MOSAIC-Surv": "#d62728",
    "MOSAIC-Surv w/ Single Head + Enumeration": "#2ca02c",
    "MOSAIC-Surv w/o Pattern Enumeration": "#ff7f0e",
    "MOSAIC-Surv w/o Train-Time Modality Dropout": "#8c564b",
    "MOSAIC-Surv w/ Multi-Head": "#9467bd",
}
MODEL_COLOR_FALLBACK = "#17becf"


def project_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


def mean_std(values: list[float]) -> tuple[float, float] | None:
    if not values:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(variance)


def load_cindex_stats(csv_path: Path) -> tuple[float, float] | None:
    try:
        values = list(read_fold_cindex(csv_path).values())
    except Exception as exc:
        print(f"[WARN] Invalid fold result {csv_path}: {exc}; writing '-'")
        return None
    return mean_std(values)


def format_mean_std(stats: tuple[float, float] | None) -> str:
    if stats is None:
        return "-"
    mean, std = stats
    return f"{mean:.4f} ± {std:.4f}"


def parse_mean_std_from_text(value: str) -> tuple[float, float] | None:
    """解析 "0.6595 ± 0.0606" 形式的单元格，返回 (mean, std)；缺失返回 None。"""
    text = str(value).strip()
    if text in {"", "-", "nan"} or "±" not in text:
        return None
    mean_s, rest = text.split("±", 1)
    rest = re.sub(r"\(\d+\)$", "", rest.strip()).strip()
    try:
        return float(mean_s.strip()), float(rest)
    except ValueError:
        return None


def subset_csv_path(model_dir: Path, subset: str) -> Path | None:
    eval_path = model_dir / "eval_subsets" / subset / "test_result.csv"
    if eval_path.is_file():
        return eval_path
    if subset == "PCG":
        top_path = model_dir / "test_result.csv"
        if top_path.is_file():
            return top_path
    return None


def collect_group(results_root: Path, group_dir: str = GROUP_DIR, raw_folds: dict | None = None) -> dict[str, dict[str, dict[str, str]]]:
    """study -> subset -> model -> 'mean ± std' 文本。"""
    results_dir = results_root / group_dir
    study_to_tables: dict[str, dict[str, dict[str, str]]] = {
        study: {subset: {ablation_label(model): "-" for model in ALL_MODELS} for subset in SUBSETS}
        for _, study in STUDY_SPECS
    }
    if not results_dir.is_dir():
        print(f"[WARN] Missing results directory: {results_dir} (training not started?); writing '-'")
        return study_to_tables

    for _, study in STUDY_SPECS:
        run_dirs = sorted(path for path in results_dir.glob(f"{study}__*") if path.is_dir())
        if len(run_dirs) != 1:
            if not run_dirs:
                print(f"[WARN] Missing run dir for {study}; writing '-'")
            else:
                print(f"[WARN] Multiple run dirs for {study}: {[path.name for path in run_dirs]}; writing '-' for this study")
            continue
        run_dir = run_dirs[0]
        for model in ALL_MODELS:
            if group_dir == GROUP_DIR and model in PCG_SELECTION_MODELS:
                model_dir = (
                    results_root / PCG_SELECTION_GROUP_DIR
                    / f"{study}__cell_norm__uni_v1" / model
                )
            else:
                model_dir = run_dir / model
            if not model_dir.is_dir():
                print(f"[WARN] Missing model directory: {model_dir}; writing '-'")
                continue
            for subset in SUBSETS:
                csv_path = subset_csv_path(model_dir, subset)
                if csv_path is None:
                    print(f"[WARN] Missing {study} {model} {subset}; writing '-'")
                    continue
                stats = load_cindex_stats(csv_path)
                study_to_tables[study][subset][ablation_label(model)] = format_mean_std(stats)
                if raw_folds is not None and stats is not None:
                    raw_folds.setdefault(study, {}).setdefault(ablation_label(model), {})[subset] = read_fold_cindex(csv_path)
    return study_to_tables


def write_summary_table(
    study_to_tables: dict[str, dict[str, dict[str, str]]], output_root: Path
) -> list[Path]:
    studies = [study for _, study in STUDY_SPECS]
    out_dir = output_root / DISPLAY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths: list[Path] = []
    for group_key, group_models in A_GROUPS.items():
        model_labels = [ablation_label(model) for model in group_models]
        rows: list[list[str]] = []
        for subset in SUBSETS:
            for model in model_labels:
                row = [subset, model]
                means: list[float] = []
                for study in studies:
                    text = study_to_tables.get(study, {}).get(subset, {}).get(model, "-")
                    parsed = parse_mean_std_from_text(text)
                    if parsed is not None:
                        means.append(parsed[0])
                    row.append(text)
                row.append(f"{sum(means) / len(means):.4f}" if len(means) == len(studies) else "-")
                rows.append(row)

        out_path = out_dir / f"summary_{group_key}_missing.csv"
        with out_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["subset", "model", *studies, "mean"])
            writer.writerows(rows)
        print(f"[WRITE] {out_path.relative_to(output_root)}")
        out_paths.append(out_path)
    return out_paths


def write_ranking_figure(
    study_to_tables: dict[str, dict[str, dict[str, str]]], output_root: Path, raw_folds: dict
) -> list[Path]:
    out_paths: list[Path] = []
    for group_key, group_models in A_GROUPS.items():
        out_paths.append(
            _write_group_ranking_figure(
                study_to_tables, output_root, group_key, group_models, raw_folds
            )
        )
    return out_paths


def _write_group_ranking_figure(
    study_to_tables: dict[str, dict[str, dict[str, str]]],
    output_root: Path,
    group_key: str,
    group_models: list[str],
    raw_folds: dict,
) -> Path:
    """与 Table2 构图一致——每 study 一行数据集（当前 7）
    x 8 列（7 个测试子集 + MEAN），每个面板是该单因素组的 C-index 竖条
    （固定顺序）+ 排名数字；主模型第一红框、胜过其余变体均值时蓝框。"""
    models = [ablation_label(model) for model in group_models]
    # 图内条序沿用主模型第一的红框设计（与表格行序解耦）。
    models = sorted(models, key=lambda label: label != "MOSAIC-Surv")
    figure_subsets = [*SUBSETS, "MEAN"]
    # 行数跟随 STUDY_SPECS（数据集数变化时无需再改这里）；单面板尺寸保持不变。
    fig, axes = plt.subplots(
        len(STUDY_SPECS),
        len(figure_subsets),
        figsize=(21, 2.6 * len(STUDY_SPECS)),
        sharey=True,
        constrained_layout=True,
    )
    fig.suptitle(
        GROUP_TITLES.get(group_key, group_key),
        fontsize=12,
        fontweight="bold",
    )
    for i, (_, study) in enumerate(STUDY_SPECS):
        table = study_to_tables.get(study, {})
        for j, subset in enumerate(figure_subsets):
            ax = axes[i, j]
            if subset == "MEAN":
                mean_values = {}
                for model in models:
                    folds = raw_folds.get(study, {}).get(model, {})
                    if all(s in folds for s in SUBSETS):
                        fold_means = [sum(folds[s][k] for s in SUBSETS) / len(SUBSETS) for k in range(5)]
                        mean_values[model] = mean_std(fold_means)
                panel_values = mean_values
            else:
                panel_values = {}
                for model in models:
                    parsed = parse_mean_std_from_text(
                        table.get(subset, {}).get(model, "-")
                    )
                    if parsed is not None:
                        panel_values[model] = parsed
            available = [
                (model, stats)
                for model, stats in panel_values.items()
                if stats is not None
            ]
            ranked = sorted(available, key=lambda item: (-item[1][0], item[0]))
            ranks = {model: rank for rank, (model, _) in enumerate(ranked, start=1)}

            ours_stats = panel_values.get("MOSAIC-Surv")
            variant_means = [
                stats[0]
                for model, stats in panel_values.items()
                if model != "MOSAIC-Surv"
            ]
            frame_color = None
            if ours_stats is not None and ranks.get("MOSAIC-Surv") == 1:
                frame_color = "#d62728"
            elif (
                ours_stats is not None
                and variant_means
                and ours_stats[0] > max(variant_means)
            ):
                frame_color = "#1f77b4"
            if frame_color is not None:
                for spine in ax.spines.values():
                    spine.set_color(frame_color)
                    spine.set_linewidth(2.0)

            for k, model in enumerate(models):
                stats = panel_values.get(model)
                if stats is None:
                    continue
                ax.bar(
                    k,
                    stats[0],
                    yerr=stats[1],
                    capsize=2,
                    color=MODEL_COLORS.get(model, MODEL_COLOR_FALLBACK),
                    edgecolor="black",
                    linewidth=0.3,
                )
                ax.annotate(
                    str(ranks[model]),
                    xy=(k, stats[0] + stats[1]),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    fontweight="bold",
                )
            ax.set_title(f"{study.replace('tcga_', '').upper()} / {subset}", fontsize=8)
            ax.set_xticks(range(len(models)), models, rotation=55, ha="right", fontsize=6)
            ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
            if j == 0:
                ax.set_ylabel("C-index")

    out_dir = output_root / DISPLAY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"baseline_ranking_{group_key}.png"
    fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[WRITE] {out_path.relative_to(output_root)}")
    return out_path


def _unique_target(target: Path, occupied: set[Path]) -> Path:
    """Return a non-conflicting archive target, suffixes .1/.2/... on collision."""
    candidate = target
    index = 0
    while candidate.exists() or candidate in occupied:
        index += 1
        candidate = target.with_name(f"{target.name}.{index}")
    occupied.add(candidate)
    return candidate


def archive_paths(paths: list[Path], assume_yes: bool = False) -> list[Path]:
    """Archive display outputs to AnysoleWorkspace/_trash/<date>/.
    Print the full plan first; move only after --yes or an interactive y/N."""
    if not paths:
        return []
    project_root = project_root_from_script()
    trash_root = (
        project_root / "AnysoleWorkspace" / "_trash" / datetime.date.today().isoformat()
    )
    occupied: set[Path] = set()
    plan: list[tuple[Path, Path]] = []
    for path in paths:
        try:
            relative = path.relative_to(project_root)
        except ValueError:
            relative = Path(path.name)
        target = _unique_target(trash_root / relative, occupied)
        plan.append((path, target))

    print("[ARCHIVE-PLAN]")
    for source, target in plan:
        print(f"  {source} -> {target}")
    if not assume_yes:
        if not sys.stdin.isatty():
            print("[ARCHIVE-SKIP] non-interactive; pass --yes to archive")
            return []
        answer = input("Archive the paths above? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("[ARCHIVE-SKIP] cancelled")
            return []

    moved: list[Path] = []
    for source, target in plan:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        print(f"[ARCHIVE] {source} -> {target}")
        moved.append(target)
    return moved


def clean_legacy_outputs(output_root: Path, assume_yes: bool = False) -> None:
    """Archive the superseded combined A_readout summary/ranking outputs.
    Only called when --clean-legacy is passed explicitly."""
    out_dir = output_root / DISPLAY_DIR
    paths = [
        out_dir / name
        for name in ("summary_A_readout_missing.csv", "baseline_ranking.png")
        if (out_dir / name).exists()
    ]
    archive_paths(paths, assume_yes=assume_yes)


def main() -> None:
    project_root = project_root_from_script()
    parser = argparse.ArgumentParser(
        description="Collect Table 4 (_Modality_Missing) A-group missing-modality summaries"
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=project_root / "results",
        help="Root results directory",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project_root / "results_display",
        help="Root output directory",
    )
    parser.add_argument(
        "--group-dir",
        default=GROUP_DIR,
        help="Grouped results directory name (e.g. Table4_Abaltion_Test_L1/_Modality_Missing)",
    )
    parser.add_argument(
        "--clean-legacy",
        action="store_true",
        help=(
            "Archive the superseded combined A_readout summary/ranking outputs "
            "to AnysoleWorkspace/_trash/<date>/ before writing the split A1/A2 outputs"
        ),
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm the --clean-legacy archive plan without an interactive prompt",
    )
    args = parser.parse_args()

    raw_folds: dict = {}
    study_to_tables = collect_group(args.results_root, args.group_dir, raw_folds)
    if args.clean_legacy:
        clean_legacy_outputs(args.output_root, assume_yes=args.yes)
    write_summary_table(study_to_tables, args.output_root)
    write_ranking_figure(study_to_tables, args.output_root, raw_folds)
    print("Done.")


if __name__ == "__main__":
    main()
