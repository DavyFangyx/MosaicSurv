"""
Collect Table 2 missing-modality c-index summaries.

Default input:
    results/Table2_Baselines/{study}__L0__cell_norm__uni_v1/{model}/eval_subsets/{subset}/test_result.csv

Default outputs:
    results_display/Table2_Modality_Missing_Tset/{study}_model_summary.csv
    results_display/Table2_Modality_Missing_Tset/summary.csv
    results_display/Table2_Modality_Missing_Tset/baseline_ranking.png
        （行数 = STUDY_SPECS 数据集数（当前 7：BRCA/COAD/KIRC/KIRP/LIHC/LUAD/LUSC）
        × 8 列（7 测试子集 + MEAN），每格为该 (dataset, subset)
        下官方模型的 C-index 竖条 + 排名数字；主模型第一红框、胜 hgcn 蓝框）

Models default to the official whitelist (OFFICIAL_MODELS below, same set as
configs/z_exp_gen/gen_Table2_missing_modality_baselines.sh PRESETS).
--scan-all restores the old scan-everything behavior.

The summary table is transposed relative to the per-study tables: columns
are studies, and rows are the six missing-type scenarios (C, P, G, PC, CG,
PG; the full-modality PCG subset stays in the per-study tables only) with
one row per scanned model under each scenario. Written as a two-level row
index: first column scenarios, second column models. Within each
dataset-and-subset experiment, the top-3 models are marked as (1), (2),
and (3) on the cell values.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from model_names import display_name
from archive_utils import read_fold_cindex


GROUP_DIR = "Table2_Baselines"
DISPLAY_DIR = "Table2_Modality_Missing_Tset"
DEFAULT_RUN_SUFFIX = "L0__cell_norm__uni_v1"

STUDY_SPECS = [
    ("BRCA", "tcga_brca"),
    ("COAD", "tcga_coad"),
    ("KIRC", "tcga_kirc"),
    ("KIRP", "tcga_kirp"),
    ("LIHC", "tcga_lihc"),
    # 主线 7 数据集：原 5 数据集 + LUAD/LUSC（与 Table1 主线 cohort 一致）。
    ("LUAD", "tcga_luad"),
    ("LUSC", "tcga_lusc"),
]

# 官方 Table2 模型清单（见 configs/z_exp_gen/gen_Table2_missing_modality_baselines.sh
# 的 PRESETS；POE 家族除主模型外全部降级到 Table4 消融）。--scan-all 时任何其他
# 扫描到的模型目录按字母序追加在后面。
# 顺序即表格行序：六模型统一命名，基线在前、主模型 MOSAIC-Surv 最后。
OFFICIAL_MODELS = [
    "modality_concat__resampler__zero",
    "modality_concat__resampler__mean",
    "mvae_poe",
    "mopoe",
    "hgcn",
    "mosaic_surv",
]
PREFERRED_MODEL_ORDER = OFFICIAL_MODELS

# 长表（summary.csv / per-study 表）与排名图标签的六模型统一命名。
TABLE2_MODEL_LABELS = {
    "modality_concat__resampler__zero": "Concat-zero",
    "modality_concat__resampler__mean": "Concat-mean",
    "mvae_poe": "MVAE",
    "mopoe": "MoPoE",
    "hgcn": "HGCN",
    "mosaic_surv": "MOSAIC-Surv",
}

PREFERRED_MODEL_RANK = {name: index for index, name in enumerate(PREFERRED_MODEL_ORDER)}

SUBSETS = ["P", "C", "G", "PC", "PG", "CG", "PCG"]

# Summary-table big-row order (Clinical first) and coverage: only the six
# missing-type scenarios, PCG is left to the per-study tables.
SUMMARY_SUBSETS = ["C", "P", "G", "PC", "CG", "PG"]

# baseline_ranking.png 的模型配色（沿用 Cfilm hparam-eval 时代的零/均值/hgcn 配色，
# 主模型红色；mvae_poe / mopoe 为新增基线）。键为统一命名标签。
MODEL_COLORS = {
    "MOSAIC-Surv": "#d62728",
    "Concat-zero": "#1f77b4",
    "Concat-mean": "#2ca02c",
    "MVAE": "#ff7f0e",
    "MoPoE": "#9467bd",
    "HGCN": "#7f7f7f",
}
MODEL_COLOR_FALLBACK = "#17becf"

# 排名图沿用主模型第一的红框设计（图内条序与表格行序解耦）。
FIGURE_MODEL_ORDER = [
    "mosaic_surv",
    "modality_concat__resampler__zero",
    "modality_concat__resampler__mean",
    "mvae_poe",
    "mopoe",
    "hgcn",
]

# Radar figures use short, stable paper labels without changing legacy tables.
RADAR_MODEL_LABELS = {
    "mosaic_surv": "MOSAIC-Surv",
    "modality_concat__resampler__zero": "Concat-zero",
    "modality_concat__resampler__mean": "Concat-mean",
    "mvae_poe": "MVAE",
    "mopoe": "MoPoE",
    "hgcn": "HGCN",
}
RADAR_MODEL_COLORS = {
    "mosaic_surv": "#d62728",
    "modality_concat__resampler__zero": "#1f77b4",
    "modality_concat__resampler__mean": "#2ca02c",
    "mvae_poe": "#ff7f0e",
    "mopoe": "#9467bd",
    "hgcn": "#7f7f7f",
}

SUMMARY_INPUTS = ["P", "C", "G", "PC", "PG", "CG", "PCG"]
SPECIALIZED_MODELS = {
    "P": ("abmil_wsi", "ABMIL"),
    "C": ("snn_clinic_flatten", "SNN-clinic"),
    "G": ("mlp_gene_f", "MLP-gene"),
    "PC": ("survpc_f", "SurvPC"),
    "PG": ("survpath", "SurvPath"),
    "CG": ("survgc_f", "SurvGC"),
    "PCG": ("survpgc_f", "SurvPGC"),
}


def project_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


def load_cindex_stats(csv_path: Path) -> tuple[float, float] | None:
    try:
        values = list(read_fold_cindex(csv_path).values())
    except Exception as exc:
        print(f"[WARN] Invalid fold result {csv_path}: {exc}; writing '-'")
        return None

    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(variance)
    return mean, std


def format_mean_std(stats: tuple[float, float] | None) -> str:
    if stats is None:
        return "-"
    mean, std = stats
    return f"{mean:.4f} ± {std:.4f}"


def parse_mean_from_text(value: str) -> float | None:
    text = str(value).strip()
    if text in {"", "-", "nan"}:
        return None
    if "±" in text:
        text = text.split("±", 1)[0].strip()
    try:
        return float(text)
    except ValueError:
        return None


def format_mean(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def append_rank_suffix(value: str, rank: int) -> str:
    text = str(value).strip()
    if text in {"", "-"}:
        return text
    if text.endswith(")") and "(" in text:
        return text
    return f"{text}({rank})"


def model_label(dir_name: str) -> str:
    # 官方六模型用统一命名（Concat-zero/Concat-mean/MVAE/MoPoE/HGCN/MOSAIC-Surv）；
    # mosaic_surv 家族其余变体（scan-all）走集中映射的正式名；
    # 其他目录名（遗留 preset）保持旧规则。
    if dir_name in TABLE2_MODEL_LABELS:
        return TABLE2_MODEL_LABELS[dir_name]
    if dir_name.lower().startswith("mosaic_surv"):
        return display_name(dir_name)
    return dir_name.replace("__resampler__", "_").replace("__", "_")


def is_model_dir(path: Path) -> bool:
    return path.is_dir() and (
        (path / "eval_subsets").is_dir() or (path / "test_result.csv").is_file()
    )


def model_sort_key(dir_name: str) -> tuple[int, str]:
    return (PREFERRED_MODEL_RANK.get(dir_name, len(PREFERRED_MODEL_RANK)), dir_name)


def study_run_dir(results_root: Path, group_dir: str, study: str, run_suffix: str) -> Path:
    return results_root / group_dir / f"{study}__{run_suffix}"


def discover_model_dir_names(
    results_root: Path,
    *,
    group_dir: str,
    studies: list[str],
    run_suffix: str,
) -> list[str]:
    found: set[str] = set()
    for study in studies:
        run_dir = study_run_dir(results_root, group_dir, study, run_suffix)
        if not run_dir.is_dir():
            continue
        for child in run_dir.iterdir():
            if is_model_dir(child):
                found.add(child.name)
    return sorted(found, key=model_sort_key)


def row_mean(row: dict[str, str]) -> str:
    values = [parsed for subset in SUBSETS if (parsed := parse_mean_from_text(row.get(subset, "-"))) is not None]
    return format_mean(sum(values) / len(values) if len(values) == len(SUBSETS) else None)


def subset_csv_path(model_dir: Path, subset: str) -> Path | None:
    eval_path = model_dir / "eval_subsets" / subset / "test_result.csv"
    if eval_path.is_file():
        return eval_path
    if subset == "PCG":
        top_path = model_dir / "test_result.csv"
        if top_path.is_file():
            return top_path
    return None


def collect_study_table(
    results_root: Path,
    *,
    group_dir: str,
    study: str,
    run_suffix: str,
    model_dir_names: list[str],
) -> pd.DataFrame:
    run_dir = study_run_dir(results_root, group_dir, study, run_suffix)
    rows: list[dict[str, str]] = []
    raw_means_by_dir: dict[str, dict[str, float]] = {}
    raw_folds_by_dir: dict[str, dict[str, dict[int, float]]] = {}

    if not run_dir.is_dir():
        print(f"[WARN] Missing study directory: {run_dir}")
        for dir_name in model_dir_names:
            row = {"model": model_label(dir_name)}
            raw_means_by_dir[dir_name] = {}
            row.update({subset: "-" for subset in SUBSETS})
            row["mean"] = "-"
            rows.append(row)
        frame = pd.DataFrame(rows, columns=["model", *SUBSETS, "mean"])
        frame.attrs["raw_means_by_dir"] = raw_means_by_dir
        return frame

    print(f"[STUDY] {study} | {run_dir.name}")
    for model_dir_name in model_dir_names:
        model_dir = run_dir / model_dir_name
        label = model_label(model_dir_name)
        row: dict[str, str] = {"model": label}
        raw_means_by_dir[model_dir_name] = {}
        raw_folds_by_dir[model_dir_name] = {}
        if model_dir is None or not model_dir.is_dir():
            print(f"[WARN] Missing model directory: {model_dir}")
            row.update({subset: "-" for subset in SUBSETS})
            row["mean"] = "-"
            rows.append(row)
            continue

        for subset in SUBSETS:
            csv_path = subset_csv_path(model_dir, subset)
            if csv_path is None:
                print(f"[WARN] Missing {study} {label} {subset}")
                row[subset] = "-"
                continue
            stats = load_cindex_stats(csv_path)
            row[subset] = format_mean_std(stats)
            if stats is not None:
                raw_means_by_dir[model_dir_name][subset] = stats[0]
                raw_folds_by_dir[model_dir_name][subset] = read_fold_cindex(csv_path)
        row["mean"] = row_mean(row)
        rows.append(row)

    frame = pd.DataFrame(rows, columns=["model", *SUBSETS, "mean"])
    # Keep the exact fold-derived means available to figures; CSV/table text remains unchanged.
    frame.attrs["raw_means_by_dir"] = raw_means_by_dir
    frame.attrs["raw_folds_by_dir"] = raw_folds_by_dir
    return frame


def write_study_table(df: pd.DataFrame, output_root: Path, study: str) -> Path:
    out_dir = output_root / DISPLAY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{study}_model_summary.csv"
    df.to_csv(out_path, index=False)
    print(f"[WRITE] {out_path.relative_to(output_root)}")
    return out_path


def annotate_subset_top_ranks(
    subset_rows: list[list[str]],
    model_labels: list[str],
    top_k: int = 3,
) -> list[list[str]]:
    if not subset_rows:
        return subset_rows

    annotated = [list(row) for row in subset_rows]
    n_studies = len(subset_rows[0])
    for col in range(n_studies):
        ranked_values: list[tuple[float, str, int]] = []
        for row_idx, row in enumerate(subset_rows):
            mean = parse_mean_from_text(row[col])
            if mean is None:
                continue
            ranked_values.append((mean, model_labels[row_idx], row_idx))

        ranked_values.sort(key=lambda item: (-item[0], item[1]))
        for rank, (_, _, row_idx) in enumerate(ranked_values, start=1):
            if rank > top_k:
                break
            annotated[row_idx][col] = append_rank_suffix(annotated[row_idx][col], rank)
    return annotated


def build_summary_table(
    study_dfs: dict[str, pd.DataFrame],
    model_labels: list[str],
) -> pd.DataFrame:
    studies = [study for _, study in STUDY_SPECS]
    index = pd.MultiIndex.from_tuples(
        [(subset, model) for subset in SUMMARY_SUBSETS for model in model_labels],
        names=["subset", "model"],
    )
    rows: list[list[str]] = []
    study_model_rows = {
        study: {str(row["model"]): row for _, row in study_dfs[study].iterrows()}
        for study in studies
    }
    for subset in SUMMARY_SUBSETS:
        subset_rows: list[list[str]] = []
        for model in model_labels:
            row = [
                str(study_model_rows.get(study, {}).get(model, {}).get(subset, "-"))
                for study in studies
            ]
            subset_rows.append(row)
        rows.extend(annotate_subset_top_ranks(subset_rows, model_labels))
    return pd.DataFrame(rows, index=index, columns=studies)


def write_summary_table(summary_df: pd.DataFrame, output_root: Path) -> Path:
    out_dir = output_root / DISPLAY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.csv"
    summary_df.to_csv(out_path, index=True, header=True)
    print(f"[WRITE] {out_path.relative_to(output_root)}")
    return out_path


def parse_mean_std_from_text(value: str) -> tuple[float, float] | None:
    """解析 "0.6595 ± 0.0606(1)" 形式的单元格，返回 (mean, std)；缺失返回 None。"""
    text = str(value).strip()
    if text in {"", "-", "nan"} or "±" not in text:
        return None
    mean_s, rest = text.split("±", 1)
    rest = re.sub(r"\(\d+\)$", "", rest.strip()).strip()
    try:
        return float(mean_s.strip()), float(rest)
    except ValueError:
        return None


def write_ranking_figure(study_dfs: dict[str, pd.DataFrame], output_root: Path) -> Path:
    """baseline_ranking.png：沿用 Cfilm hparam-eval 时代的构图逻辑——
    每个数据集一行 × 8 列（7 个测试子集 + MEAN），每个面板是该 (dataset, subset)
    下官方模型的 C-index 竖条（固定顺序）+ 排名数字；主模型第一红框、
    胜过 hgcn 蓝框。行数跟随 STUDY_SPECS（当前 7 数据集），行高固定 2.6 英寸。
    """
    models = [model_label(name) for name in FIGURE_MODEL_ORDER]
    figure_subsets = [*SUBSETS, "MEAN"]
    n_studies = len(STUDY_SPECS)
    fig, axes = plt.subplots(
        n_studies, len(figure_subsets), figsize=(21, 2.6 * n_studies), sharey=True, constrained_layout=True
    )
    for i, (_, study) in enumerate(STUDY_SPECS):
        frame = study_dfs[study]
        study_rows = {str(row["model"]): row for _, row in frame.iterrows()}
        for j, subset in enumerate(figure_subsets):
            ax = axes[i, j]
            if subset == "MEAN":
                mean_values = {}
                folds_by_label = {
                    model_label(name): folds
                    for name, folds in frame.attrs.get("raw_folds_by_dir", {}).items()
                }
                for model in models:
                    folds = folds_by_label.get(model, {})
                    if all(s in folds for s in SUBSETS):
                        fold_means = [np.mean([folds[s][k] for s in SUBSETS]) for k in range(5)]
                        mean_values[model] = (
                            float(np.mean(fold_means)),
                            float(np.std(fold_means, ddof=0)),
                        )
                panel_values = mean_values
            else:
                panel_values = {}
                for model in models:
                    parsed = parse_mean_std_from_text(
                        study_rows.get(model, {}).get(subset, "-")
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
            hgcn_stats = panel_values.get("HGCN")
            frame_color = None
            if ours_stats is not None and ranks.get("MOSAIC-Surv") == 1:
                frame_color = "#d62728"
            elif (
                ours_stats is not None
                and hgcn_stats is not None
                and ours_stats[0] > hgcn_stats[0]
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
    out_path = out_dir / "baseline_ranking.png"
    fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[WRITE] {out_path.relative_to(output_root)}")
    return out_path


def write_baseline_ranking_radar(
    study_dfs: dict[str, pd.DataFrame], output_root: Path, *, by_cohort: bool = False
) -> Path:
    """Write the 2x4 Table 2 radar figure from exact five-fold means.

    The means are attached by ``collect_study_table`` under
    ``DataFrame.attrs['raw_means_by_dir']`` so this figure never re-reads rounded
    CSV display text.  Missing cells remain NaN and therefore produce broken
    curves rather than an imputed value.
    """
    model_ids = list(RADAR_MODEL_LABELS)
    finite_values: list[float] = []
    for _, study in STUDY_SPECS:
        raw_means = study_dfs[study].attrs.get("raw_means_by_dir", {})
        for subset in SUBSETS:
            values = [
                float(raw_means.get(model_id, {}).get(subset, np.nan))
                for model_id in model_ids
            ]
            finite_values.extend(value for value in values if np.isfinite(value))

    if finite_values:
        radial_min = math.floor(min(finite_values) * 20.0) / 20.0
        radial_max = math.ceil(max(finite_values) * 20.0) / 20.0
        if radial_max <= radial_min:
            radial_max = radial_min + 0.05
    else:
        radial_min, radial_max = 0.40, 0.80
    radial_ticks = np.arange(radial_min, radial_max + 0.025, 0.05)

    labels = SUBSETS if by_cohort else [label for label, _ in STUDY_SPECS]
    panels = STUDY_SPECS if by_cohort else [(f"Test subset {subset}", subset) for subset in SUBSETS]
    theta = np.linspace(0.0, 2.0 * np.pi, len(labels), endpoint=False)
    theta_closed = np.r_[theta, theta[0]]
    fig = plt.figure(figsize=(15.0, 8.4), facecolor="white")
    grid = fig.add_gridspec(2, 4, left=0.045, right=0.985, top=0.82, bottom=0.105, wspace=0.22, hspace=0.30)
    for index, (title, panel_key) in enumerate(panels):
        row, col = divmod(index, 4)
        ax = fig.add_subplot(grid[row, col], projection="polar")
        ax.set_facecolor("white")
        ax.set_theta_offset(np.pi / 2.0)
        ax.set_theta_direction(-1)
        ax.set_xticks(theta)
        ax.set_xticklabels(labels, fontsize=8)
        ax.tick_params(axis="x", pad=5)
        ax.set_ylim(radial_min, radial_max)
        ax.set_yticks(radial_ticks)
        ax.set_yticklabels([f"{tick:.2f}" for tick in radial_ticks], fontsize=7, color="0.35")
        ax.set_rlabel_position(22.5)
        ax.grid(color="0.78", linestyle="-", linewidth=0.7)
        ax.spines["polar"].set_color("0.35")
        ax.spines["polar"].set_linewidth(0.8)
        ax.set_title(title, fontsize=10, pad=17)
        for model_id in model_ids:
            points = (
                [(panel_key, subset) for subset in SUBSETS] if by_cohort
                else [(study, panel_key) for _, study in STUDY_SPECS]
            )
            values = [
                float(
                    study_dfs[study].attrs.get("raw_means_by_dir", {})
                    .get(model_id, {})
                    .get(subset, np.nan)
                )
                for study, subset in points
            ]
            values_closed = np.r_[values, values[0]]
            color = RADAR_MODEL_COLORS[model_id]
            is_main = model_id == "mosaic_surv"
            ax.plot(
                theta_closed,
                values_closed,
                color=color,
                linewidth=2.4 if is_main else 1.25,
                alpha=1.0 if is_main else 0.72,
                solid_capstyle="round",
                zorder=3 if is_main else 2,
                label=RADAR_MODEL_LABELS[model_id],
            )

    legend_ax = fig.add_subplot(grid[1, 3])
    legend_ax.axis("off")
    legend_handles = [
        Line2D(
            [0], [0], color=RADAR_MODEL_COLORS[model_id],
            linewidth=2.4 if model_id == "mosaic_surv" else 1.25,
            alpha=1.0 if model_id == "mosaic_surv" else 0.72,
            label=RADAR_MODEL_LABELS[model_id],
        )
        for model_id in model_ids
    ]
    legend_ax.legend(legend_handles, [handle.get_label() for handle in legend_handles], loc="center", frameon=False, fontsize=10, handlelength=2.8)
    fig.suptitle(
        "Table 2 · Missing-modality performance by cohort" if by_cohort
        else "Table 2 · Missing-modality baseline performance", fontsize=14, y=0.965
    )
    fig.text(
        0.5,
        0.035,
        ("Axes: inference inputs. Values: five-fold C-index means for the indicated cohort."
         if by_cohort else "Values are five-fold C-index means for each cohort; radar area is not a stability measure."),
        ha="center",
        fontsize=9,
        color="0.25",
    )
    out_dir = output_root / DISPLAY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / ("baseline_ranking_radar_by_cohort.png" if by_cohort else "baseline_ranking_radar.png")
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[WRITE] {out_path.relative_to(output_root)}")
    print(f"[WRITE] {out_path.with_suffix('.pdf').relative_to(output_root)}")
    return out_path


def _table1_means(results_root: Path, test_dir: str) -> dict[str, tuple[float, float]]:
    """Read raw five-fold Table1 test CSVs, then aggregate cohort means/SD."""
    layer_match = re.match(r"^(L\d+)", str(test_dir))
    layer_prefix = layer_match.group(1) if layer_match else str(test_dir)
    cohort_values: dict[str, list[float]] = {model: [] for model, _ in SPECIALIZED_MODELS.values()}
    for label, _study in STUDY_SPECS:
        run_root = results_root / "Table1_Cindex_Main" / test_dir / f"{layer_prefix}_{label}_full_model_val"
        for model_id, _formal in SPECIALIZED_MODELS.values():
            matches = list(run_root.rglob(f"{model_id}/test_result.csv")) if run_root.is_dir() else []
            if len(matches) != 1:
                continue
            try:
                fold_values = read_fold_cindex(matches[0])
                if len(fold_values) == 5:
                    cohort_values[model_id].append(float(np.mean(list(fold_values.values()))))
            except Exception:
                continue
    return {
        model: (float(np.mean(values)), float(np.std(values, ddof=0)))
        for model, values in cohort_values.items()
        if len(values) == len(STUDY_SPECS)
    }


def write_summary_by_input(
    study_dfs: dict[str, pd.DataFrame],
    output_root: Path,
    *,
    table1_test_dir: str = "L0Test",
    results_root: Path | None = None,
) -> tuple[Path, Path]:
    """Write equal-cohort means and SD across the seven cohort means (ddof=0)."""
    method_ids = list(RADAR_MODEL_LABELS)
    method_labels = [RADAR_MODEL_LABELS[name] for name in method_ids]
    table1_values = _table1_means(results_root or (output_root.parent / "results"), table1_test_dir)
    # Table1 CSV stores the raw model key for baseline rows.
    def specialized_value(input_name: str) -> tuple[float, float] | None:
        model_id, _ = SPECIALIZED_MODELS[input_name]
        return table1_values.get(model_id)

    def cohort_method_value(study: str, method_id: str, subset: str) -> float | None:
        raw = study_dfs[study].attrs.get("raw_means_by_dir", {}).get(method_id, {}).get(subset)
        return float(raw) if raw is not None and np.isfinite(raw) else None

    columns = ["输入", "专用模型", "Concat-zero", "Concat-mean", "MVAE", "MoPoE", "HGCN", "MOSAIC-Surv"]
    output_method_ids = ["modality_concat__resampler__zero", "modality_concat__resampler__mean", "mvae_poe", "mopoe", "hgcn", "mosaic_surv"]
    output_method_labels = [RADAR_MODEL_LABELS[name] for name in output_method_ids]
    means_rows: list[dict[str, str]] = []
    std_rows: list[dict[str, str]] = []
    for subset in SUMMARY_INPUTS:
        row = {"输入": subset, "专用模型": "-"}
        std_row = {"输入": subset, "专用模型": "-"}
        specialized = specialized_value(subset)
        label = SPECIALIZED_MODELS[subset][1]
        row["专用模型"] = f"{specialized[0]:.4f} ({label})" if specialized is not None else "-"
        std_row["专用模型"] = f"{specialized[0]:.4f} ± {specialized[1]:.4f} ({label})" if specialized is not None else "-"
        for method_id, method_label in zip(output_method_ids, output_method_labels):
            vals = [cohort_method_value(study, method_id, subset) for _, study in STUDY_SPECS]
            if any(value is None for value in vals):
                row[method_label] = std_row[method_label] = "-"
            else:
                arr = np.asarray(vals, dtype=float)
                row[method_label] = f"{arr.mean():.4f}"
                std_row[method_label] = f"{arr.mean():.4f} ± {arr.std(ddof=0):.4f}"
        means_rows.append(row)
        std_rows.append(std_row)
    # Six-missing mean is computed cohort-first, then equal-cohort aggregate.
    missing_inputs = SUMMARY_INPUTS[:-1]
    final_mean = {"输入": "六缺失均值", "专用模型": "-"}
    final_std = {"输入": "六缺失均值", "专用模型": "-"}
    for method_id, method_label in zip(output_method_ids, output_method_labels):
        cohort_avgs: list[float] = []
        for _, study in STUDY_SPECS:
            vals = [cohort_method_value(study, method_id, subset) for subset in missing_inputs]
            if any(value is None for value in vals):
                cohort_avgs = []
                break
            cohort_avgs.append(float(np.mean(vals)))
        if len(cohort_avgs) != len(STUDY_SPECS):
            final_mean[method_label] = "-"
            final_std[method_label] = "-"
        else:
            arr = np.asarray(cohort_avgs, dtype=float)
            final_mean[method_label] = f"{arr.mean():.4f}"
            final_std[method_label] = f"{arr.mean():.4f} ± {arr.std(ddof=0):.4f}"
    means_rows.append(final_mean)
    std_rows.append(final_std)
    out_dir = output_root / DISPLAY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    mean_path = out_dir / "summary_by_input.csv"
    std_path = out_dir / "summary_by_input_mean_std.csv"
    pd.DataFrame(means_rows, columns=columns).to_csv(mean_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(std_rows, columns=columns).to_csv(std_path, index=False, encoding="utf-8-sig")
    print(f"[WRITE] {mean_path}")
    print(f"[WRITE] {std_path}")
    return mean_path, std_path


def main() -> None:
    project_root = project_root_from_script()
    parser = argparse.ArgumentParser(description="Collect Table 2 missing-modality c-index summaries")
    parser.add_argument(
        "--results_root",
        type=Path,
        default=project_root / "results",
        help="Root results directory",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=project_root / "results_display",
        help="Root output directory",
    )
    parser.add_argument(
        "--group-dir",
        default=GROUP_DIR,
        help="Grouped results directory name",
    )
    parser.add_argument(
        "--run-suffix",
        default=DEFAULT_RUN_SUFFIX,
        help="Official Table2 run-name suffix after study, e.g. L0__cell_norm__uni_v1",
    )
    parser.add_argument(
        "--model-name",
        action="append",
        default=None,
        help="Model directory name to collect. Repeat to keep a subset; default is the official whitelist.",
    )
    parser.add_argument(
        "--scan-all",
        action="store_true",
        help="Restore old scan-all behavior (discover every model directory on disk).",
    )
    parser.add_argument(
        "--table1-test-dir",
        default=None,
        help="Table1 directory for specialized models; defaults to the clinical batch in --run-suffix",
    )
    args = parser.parse_args()
    table1_test_dir = args.table1_test_dir
    if table1_test_dir is None:
        clinic = args.run_suffix.split("__", 1)[0]
        table1_test_dir = f"{clinic}Test" if re.fullmatch(r"L\d+", clinic) else ""

    studies = [study for _, study in STUDY_SPECS]
    if args.scan_all:
        model_dir_names = discover_model_dir_names(
            args.results_root,
            group_dir=args.group_dir,
            studies=studies,
            run_suffix=args.run_suffix,
        )
    elif args.model_name:
        model_dir_names = sorted(set(args.model_name), key=model_sort_key)
    else:
        model_dir_names = list(OFFICIAL_MODELS)
    if not model_dir_names:
        print(
            f"[WARN] No model directories found under "
            f"{args.results_root / args.group_dir}"
        )
    else:
        print("[MODELS] " + ", ".join(model_dir_names))

    study_dfs: dict[str, pd.DataFrame] = {}
    for _, study in STUDY_SPECS:
        study_df = collect_study_table(
            args.results_root,
            group_dir=args.group_dir,
            study=study,
            run_suffix=args.run_suffix,
            model_dir_names=model_dir_names,
        )
        study_dfs[study] = study_df
        write_study_table(study_df, args.output_root, study)

    summary_df = build_summary_table(
        study_dfs,
        [model_label(dir_name) for dir_name in model_dir_names],
    )
    write_summary_table(summary_df, args.output_root)
    write_ranking_figure(study_dfs, args.output_root)
    write_baseline_ranking_radar(study_dfs, args.output_root)
    write_baseline_ranking_radar(study_dfs, args.output_root, by_cohort=True)
    write_summary_by_input(
        study_dfs,
        args.output_root,
        table1_test_dir=table1_test_dir,
        results_root=args.results_root,
    )

    print("Done.")


if __name__ == "__main__":
    main()
