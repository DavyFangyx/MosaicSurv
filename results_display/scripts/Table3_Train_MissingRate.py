"""
Collect Table 3 train-missing-rate c-index summaries and line plots.

Default input:
    results/Table3_MissingRate/{study}__{clinic}__{gene_tag}__{wsi}__pW_G_C/
        {model}/eval_subsets/summary_long.csv

Default outputs:
    results_display/Table3_Train_MissingRate/{P,C,G,PG,PC,CG,PCG}/
        {P,C,G,PG,PC,CG,PCG}.csv
        stability_summary.csv
        train_missing_rate.png
    results_display/Table3_Train_MissingRate/train_missing_rate.png
    results_display/Table3_Train_MissingRate/stability_summary.png
        （3x3 网格 7 个子图，每格是 Δ=HCGN−Mosaic-Surv (Ours) 的着色表，
        Δ>0 绿 / Δ<0 红，以 0 为中心）

Each CSV is one test subset. Rows are dataset+model. The figure is a 3-column
grid of the seven subsets, overlaying models by marker/linestyle and datasets by
color. Cells are 5-fold c-index mean ± std; plotted lines use means only.

旧产物处理：不直接删除。默认先列出 output 目录下所有会被覆盖的 csv/png/pdf 完整
清单并退出；确认后传 --confirm-archive，将它们移到
AnysoleWorkspace/_trash/<date>/ 再写新文件。
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MultipleLocator

from archive_utils import archive_existing_artifacts
from archive_utils import read_fold_cindex, validate_summary_long
from model_names import FORMAL_NAMES, MAIN_MODEL

plt.style.use("seaborn-v0_8-whitegrid")

GROUP_DIR = "Table3_MissingRate"
OUTPUT_DIR = "Table3_Train_MissingRate"

# 数据集配色：colorbrewer Dark2 前 7 色（色盲友好），按 STUDY_SPECS 顺序取用；
# 原 5 数据集沿用 Dark2 前 5 色，LUAD/LUSC 追加 Dark2 第 6/7 色保持同一体系。
STUDY_SPECS = [
    ("BRCA", "tcga_brca", "#1b9e77"),
    ("COAD", "tcga_coad", "#d95f02"),
    ("KIRC", "tcga_kirc", "#7570b3"),
    ("KIRP", "tcga_kirp", "#e7298a"),
    ("LIHC", "tcga_lihc", "#66a61e"),
    ("LUAD", "tcga_luad", "#a6761d"),
    ("LUSC", "tcga_lusc", "#666666"),
]
TEST_SUBSETS = ["P", "C", "G", "PG", "PC", "CG", "PCG"]
PAPER_INPUT_ORDER = ["P", "C", "G", "PC", "PG", "CG", "PCG"]
MISSING_PATTERNS = [
    "p60_0_0",
    "p0_60_0",
    "p0_0_60",
    "p30_30_0",
    "p30_0_30",
    "p0_30_30",
    "p20_20_20",
]
PATTERN_LABELS = {
    "p60_0_0": "60/0/0",
    "p0_60_0": "0/60/0",
    "p0_0_60": "0/0/60",
    "p30_30_0": "30/30/0",
    "p30_0_30": "30/0/30",
    "p0_30_30": "0/30/30",
    "p20_20_20": "20/20/20",
}
# 官方 Table3 模型清单：Mosaic-Surv、hgcn、modality_concat mean
# （见 configs/z_exp_gen/gen_Table3_missing_rate_test.sh 的 PRESETS）。
OFFICIAL_MODELS = [
    MAIN_MODEL,
    "hgcn",
    "modality_concat__resampler__mean",
]
PREFERRED_MODEL_ORDER = OFFICIAL_MODELS
MODEL_DISPLAY_NAMES = {
    MAIN_MODEL: FORMAL_NAMES[MAIN_MODEL],
    "hgcn": "HCGN",
    "modality_concat__resampler__mean": "modality_concat_mean",
}
MODEL_STYLES = {
    MAIN_MODEL: ("o", "-"),
    "hgcn": ("^", "--"),
    "modality_concat__resampler__mean": ("s", "-."),
}
RADAR_TEST_SUBSETS = ["P", "C", "G", "PC", "PG", "CG", "PCG"]
RADAR_MODEL_LABELS = {
    MAIN_MODEL: "MOSAIC-Surv",
    "modality_concat__resampler__mean": "Concat-mean",
    "hgcn": "HGCN",
}
RADAR_MODEL_COLORS = {
    MAIN_MODEL: "#d62728",
    "modality_concat__resampler__mean": "#2ca02c",
    "hgcn": "#7f7f7f",
}
EXTRA_MODEL_MARKERS = ["s", "D", "v", "P", "X"]
EXTRA_MODEL_LINESTYLES = ["-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1))]
STABILITY_METRIC_NAMES = [
    "curve_std",
    "curve_range",
    "adjacent_total_variation",
    "max_adjacent_change",
]
STABILITY_METRIC_LABELS = {
    "curve_std": "curve_std",
    "curve_range": "curve_range",
    "adjacent_total_variation": "adjacent_TV",
    "max_adjacent_change": "max_adj_change",
}
Stats = tuple[float, float]
SubsetTables = dict[str, dict[str, dict[str, dict[str, Stats]]]]


def project_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


def format_mean_std(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def mean_std(values: list[float]) -> Stats | None:
    if not values:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(variance)


def parse_run_dir(run_dir: Path) -> tuple[str, str] | None:
    parts = run_dir.name.split("__")
    if len(parts) < 2:
        return None
    study = parts[0]
    pattern = parts[-1]
    if not pattern.startswith("p"):
        return None
    return study, pattern


def display_model_name(model_name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def model_sort_key(model_name: str) -> tuple[int, str]:
    if model_name in PREFERRED_MODEL_ORDER:
        return PREFERRED_MODEL_ORDER.index(model_name), model_name
    return len(PREFERRED_MODEL_ORDER), model_name


def style_for_models(model_names: Iterable[str]) -> dict[str, tuple[str, object]]:
    styles: dict[str, tuple[str, object]] = {}
    extra_index = 0
    for model_name in model_names:
        if model_name in MODEL_STYLES:
            styles[model_name] = MODEL_STYLES[model_name]
            continue
        marker = EXTRA_MODEL_MARKERS[extra_index % len(EXTRA_MODEL_MARKERS)]
        linestyle = EXTRA_MODEL_LINESTYLES[extra_index % len(EXTRA_MODEL_LINESTYLES)]
        styles[model_name] = (marker, linestyle)
        extra_index += 1
    return styles


def is_model_dir(path: Path) -> bool:
    return path.is_dir() and (path / "eval_subsets").is_dir()


def discover_model_dirs(run_dir: Path, requested: set[str] | None) -> list[Path]:
    model_dirs: list[Path] = []
    for child in run_dir.iterdir():
        if not is_model_dir(child):
            continue
        if requested is not None and child.name not in requested:
            continue
        model_dirs.append(child)
    return sorted(model_dirs, key=lambda path: model_sort_key(path.name))


def ordered_models(tables: SubsetTables) -> list[str]:
    names: set[str] = set()
    for study_map in tables.values():
        for model_map in study_map.values():
            names.update(model_map)
    return sorted(names, key=model_sort_key)


def load_subset_stats(model_dir: Path) -> dict[str, Stats]:
    subset_to_stats: dict[str, Stats] = {}
    summary_path = model_dir / "eval_subsets" / "summary_long.csv"
    if summary_path.is_file():
        try:
            summary_values = validate_summary_long(summary_path, TEST_SUBSETS)
        except Exception as exc:
            print(f"[WARN] Invalid summary {summary_path}: {exc}; all subsets for this model are '-'")
            return {}
    else:
        summary_values = None

    for subset in TEST_SUBSETS:
        csv_path = model_dir / "eval_subsets" / subset / "test_result.csv"
        if not csv_path.is_file():
            print(f"[WARN] Missing {csv_path}; writing '-' for subset {subset}")
            continue
        try:
            values = read_fold_cindex(csv_path)
            if summary_values is not None:
                if subset not in summary_values:
                    raise ValueError("summary_long.csv has incomplete/invalid fold coverage for this subset")
                expected = summary_values[subset]
                if values != expected:
                    raise ValueError("summary_long.csv and subset CSV fold/C-index values disagree")
            stats = mean_std(list(values.values()))
        except Exception as exec_exc:
            print(f"[WARN] Invalid subset result {csv_path}: {exec_exc}; writing '-' for subset {subset}")
            continue
        if stats is None:
            continue
        subset_to_stats[subset] = stats
    return subset_to_stats


def collect_group(
    results_root: Path,
    *,
    group_dir: str,
    model_names: list[str] | None,
) -> SubsetTables:
    results_dir = results_root / group_dir
    if not results_dir.is_dir():
        print(f"[WARN] Missing results directory: {results_dir}; writing '-'")
        return {subset: {study: {} for _, study, _ in STUDY_SPECS} for subset in TEST_SUBSETS}

    requested = set(model_names) if model_names else None
    valid_studies = {study for _, study, _ in STUDY_SPECS}
    tables: SubsetTables = {
        subset: {study: {} for _, study, _ in STUDY_SPECS} for subset in TEST_SUBSETS
    }
    candidates: dict[tuple[str, str], list[Path]] = {}
    for run_dir in sorted(path for path in results_dir.iterdir() if path.is_dir()):
        parsed = parse_run_dir(run_dir)
        if parsed is None:
            continue
        study, pattern = parsed
        if study not in valid_studies or pattern not in MISSING_PATTERNS:
            continue
        candidates.setdefault((study, pattern), []).append(run_dir)

    for (study, pattern), run_dirs in sorted(candidates.items()):
        if len(run_dirs) != 1:
            print(f"[WARN] Multiple run dirs for {study}/{pattern}: {[path.name for path in run_dirs]}; writing '-' for this experiment key")
            continue
        run_dir = run_dirs[0]

        model_dirs = discover_model_dirs(run_dir, requested)
        if not model_dirs:
            if requested is None:
                print(f"[WARN] No model directories in {run_dir}")
            else:
                missing = ", ".join(sorted(requested))
                print(f"[WARN] Missing requested model directories in {run_dir}: {missing}")
            continue

        for model_dir in model_dirs:
            subset_to_stats = load_subset_stats(model_dir)
            if not subset_to_stats:
                print(f"[WARN] No subset metrics in {model_dir}")
                continue

            print(f"[LOAD] {run_dir.name}/{model_dir.name}")
            for subset, stats in subset_to_stats.items():
                tables[subset][study].setdefault(model_dir.name, {})[pattern] = stats

    return tables


def discover_all_model_names(results_root: Path, group_dir: str) -> list[str]:
    results_dir = results_root / group_dir
    names: set[str] = set()
    if results_dir.is_dir():
        for run_dir in results_dir.iterdir():
            if run_dir.is_dir() and parse_run_dir(run_dir) is not None:
                names.update(child.name for child in run_dir.iterdir() if is_model_dir(child))
    return sorted(names, key=model_sort_key)


def write_subset_table(
    subset: str,
    study_to_model_stats: dict[str, dict[str, dict[str, Stats]]],
    model_names: list[str],
    output_dir: Path,
) -> Path:
    rows: list[dict[str, str]] = []
    for _, study, _ in STUDY_SPECS:
        model_map = study_to_model_stats.get(study, {})
        for model_name in model_names:
            pattern_map = model_map.get(model_name, {})
            row = {"dataset": study, "model": display_model_name(model_name)}
            for pattern in MISSING_PATTERNS:
                stats = pattern_map.get(pattern)
                row[pattern] = format_mean_std(*stats) if stats is not None else "-"
            rows.append(row)

    out_path = output_dir / f"{subset}.csv"
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "model", *MISSING_PATTERNS])
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def stability_model_values(
    tables: SubsetTables, subset: str, model_names: list[str]
) -> dict[str, dict[str, dict[str, float]]]:
    """curve_std 为七种训练缺失配置的均值之间的总体 SD；与 stability_summary.csv 同源。"""
    dataset_labels = [label for label, _, _ in STUDY_SPECS]
    model_values: dict[str, dict[str, dict[str, float]]] = {}
    for model_name in model_names:
        dataset_values: dict[str, dict[str, float]] = {}
        for label, study, _ in STUDY_SPECS:
            pattern_map = tables[subset].get(study, {}).get(model_name, {})
            if not all(pattern in pattern_map for pattern in MISSING_PATTERNS):
                continue
            means = [pattern_map[pattern][0] for pattern in MISSING_PATTERNS]
            curve_stats = mean_std(means)
            if curve_stats is None:
                continue
            dataset_values[label] = {
                "curve_std": curve_stats[1],
                "curve_range": max(means) - min(means),
                "adjacent_total_variation": sum(
                    abs(right - left) for left, right in zip(means, means[1:])
                ),
                "max_adjacent_change": max(
                    abs(right - left) for left, right in zip(means, means[1:])
                ),
            }
        if len(dataset_values) == len(STUDY_SPECS):
            dataset_values["Mean"] = {
                name: sum(dataset[name] for dataset in dataset_values.values())
                / len(dataset_values)
                for name in STABILITY_METRIC_NAMES
            }
        model_values[model_name] = dataset_values
    return model_values


def write_stability_summary(
    tables: SubsetTables,
    subset: str,
    model_names: list[str],
    output_dir: Path,
) -> Path:
    metric_names = STABILITY_METRIC_NAMES
    dataset_labels = [label for label, _, _ in STUDY_SPECS]
    model_values = stability_model_values(tables, subset, model_names)

    column_values = {
        MODEL_DISPLAY_NAMES.get(name, name): model_values[name] for name in model_names
    }
    # 列名用集中映射出的正式名（mosaic_surv → "Mosaic-Surv (Ours)"）
    main_display = MODEL_DISPLAY_NAMES[MAIN_MODEL]
    hgcn_display = MODEL_DISPLAY_NAMES["hgcn"]
    delta_display = f"Δ={hgcn_display}-{main_display}"
    main_values = column_values.get(main_display, {})
    hgcn_values = column_values.get(hgcn_display, {})

    rows: list[dict[str, str]] = []
    for metric_name in metric_names:
        for label in [*dataset_labels, "Mean"]:
            main_value = main_values.get(label, {}).get(metric_name)
            hgcn = hgcn_values.get(label, {}).get(metric_name)
            if main_value is None and hgcn is None:
                delta = None
            else:
                delta = hgcn - main_value if main_value is not None and hgcn is not None else None
            rows.append(
                {
                    "metric": metric_name,
                    "dataset": label,
                    main_display: f"{main_value:.4f}" if main_value is not None else "-",
                    hgcn_display: f"{hgcn:.4f}" if hgcn is not None else "-",
                    delta_display: f"{delta:.4f}" if delta is not None else "-",
                }
            )

    out_path = output_dir / "stability_summary.csv"
    fieldnames = ["metric", "dataset", main_display, hgcn_display, delta_display]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def write_subset_figure(
    subset: str,
    tables: SubsetTables,
    model_names: list[str],
    path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 4.0), constrained_layout=True)
    styles = style_for_models(model_names)
    draw_subset_panel(ax, subset, tables[subset], model_names, styles, show_ylabel=True)
    dataset_handles, model_handles = split_legend_handles(tables, model_names, styles)
    fig.legend(
        handles=dataset_handles + model_handles,
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        fontsize=8,
        columnspacing=0.8,
        handletextpad=0.3,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def infer_ylim(study_to_model_stats: dict[str, dict[str, dict[str, Stats]]]) -> tuple[float, float]:
    values: list[float] = []
    for model_map in study_to_model_stats.values():
        for pattern_map in model_map.values():
            for mean, _std in pattern_map.values():
                values.append(mean)
    if not values:
        return 0.40, 0.80
    ymin = math.floor(min(values) / 0.05) * 0.05
    ymax = max(values) + 0.03
    return ymin, ymax


def draw_subset_panel(
    ax,
    subset: str,
    study_to_model_stats: dict[str, dict[str, dict[str, Stats]]],
    model_names: list[str],
    styles: dict[str, tuple[str, object]],
    *,
    show_ylabel: bool,
) -> None:
    xs = list(range(len(MISSING_PATTERNS)))
    ymin, ymax = infer_ylim(study_to_model_stats)
    for _, study, color in STUDY_SPECS:
        model_map = study_to_model_stats.get(study, {})
        for model_name in model_names:
            pattern_map = model_map.get(model_name, {})
            means: list[float] = []
            valid_xs: list[int] = []
            for idx, pattern in enumerate(MISSING_PATTERNS):
                stats = pattern_map.get(pattern)
                if stats is None:
                    continue
                valid_xs.append(idx)
                means.append(stats[0])
            if not valid_xs:
                continue
            marker, linestyle = styles[model_name]
            ax.plot(
                valid_xs,
                means,
                color=color,
                marker=marker,
                linestyle=linestyle,
                markersize=6.0,
                linewidth=1.7,
                markerfacecolor=color,
                markeredgecolor=color,
                markeredgewidth=0.5,
                zorder=3,
            )

    ax.set_xticks(xs)
    ax.set_xticklabels([PATTERN_LABELS[pattern] for pattern in MISSING_PATTERNS], fontsize=8)
    ax.margins(x=0.05)
    ax.set_xlim(-0.35, len(MISSING_PATTERNS) - 0.65)
    ax.set_ylim(ymin, ymax)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter("{x:.2f}")
    ax.set_title(f"Test subset {subset}", fontsize=11, pad=6)
    if show_ylabel:
        ax.set_ylabel("C-index", fontsize=10, labelpad=4)
    ax.grid(True, linestyle="--", linewidth=0.7, color="0.8", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8, pad=1.5, length=3.0, width=0.8, direction="out", labelbottom=True)
    ax.tick_params(axis="y", labelsize=8, pad=2, length=3.0, width=0.8, direction="out")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("0.25")


def split_legend_handles(
    tables: SubsetTables,
    model_names: list[str],
    styles: dict[str, tuple[str, object]],
) -> tuple[list[Line2D], list[Line2D]]:
    dataset_handles = []
    for label, study, color in STUDY_SPECS:
        if any(tables[subset].get(study, {}) for subset in TEST_SUBSETS):
            dataset_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    marker="o",
                    linestyle="None",
                    markersize=8,
                    markerfacecolor=color,
                    markeredgecolor=color,
                    label=label,
                )
            )
    model_handles = []
    for model_name in model_names:
        if any(
            model_name in tables[subset].get(study, {})
            for subset in TEST_SUBSETS
            for _, study, _ in STUDY_SPECS
        ):
            marker, linestyle = styles[model_name]
            model_handles.append(
                Line2D(
                    [0],
                    [0],
                    color="0.2",
                    marker=marker,
                    linestyle=linestyle,
                    markersize=7,
                    linewidth=1.7,
                    markerfacecolor="0.2",
                    markeredgecolor="0.2",
                    label=display_model_name(model_name),
                )
            )
    return dataset_handles, model_handles


def write_combined_figure(
    tables: SubsetTables,
    model_names: list[str],
    figure_dir: Path,
) -> Path:
    fig = plt.figure(figsize=(12.2, 9.0))
    gs = fig.add_gridspec(
        3,
        3,
        left=0.06,
        right=0.985,
        top=0.93,
        bottom=0.06,
        wspace=0.18,
        hspace=0.28,
    )
    styles = style_for_models(model_names)
    axes = []
    for idx, subset in enumerate(TEST_SUBSETS):
        row, col = divmod(idx, 3)
        ax = fig.add_subplot(gs[row, col])
        draw_subset_panel(
            ax,
            subset,
            tables[subset],
            model_names,
            styles,
            show_ylabel=col == 0,
        )
        axes.append(ax)

    axes[-1].set_xlabel("Train missing rate (P/G/C)", fontsize=10, labelpad=3)

    dataset_handles, model_handles = split_legend_handles(tables, model_names, styles)
    spacer = Line2D([], [], linestyle="None", marker="None", color="none", label=" ")
    handles = dataset_handles + [spacer] + model_handles
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        fontsize=10,
        columnspacing=1.2,
        handletextpad=0.35,
        handlelength=2.2,
        borderaxespad=0.0,
    )

    out_path = figure_dir / "train_missing_rate.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def stability_delta_matrix(
    tables: SubsetTables,
    subset: str,
    model_names: list[str],
    dataset_labels: list[str],
) -> np.ndarray:
    """metric x dataset 的 Δ=HCGN−Mosaic-Surv (Ours) 矩阵；缺失单元格为 NaN。"""
    model_values = stability_model_values(tables, subset, model_names)
    main_values = model_values.get(MAIN_MODEL, {})
    hgcn_values = model_values.get("hgcn", {})
    matrix = np.full((len(STABILITY_METRIC_NAMES), len(dataset_labels)), np.nan)
    for row, metric in enumerate(STABILITY_METRIC_NAMES):
        for col, label in enumerate(dataset_labels):
            main_value = main_values.get(label, {}).get(metric)
            hgcn = hgcn_values.get(label, {}).get(metric)
            if main_value is not None and hgcn is not None:
                matrix[row, col] = hgcn - main_value
    return matrix


def write_stability_figure(
    tables: SubsetTables,
    model_names: list[str],
    figure_dir: Path,
) -> Path:
    """Table3 根目录 stability_summary.png：3x3 网格 7 个子图，每个子图是
    Δ=HCGN−Mosaic-Surv (Ours) 的着色表（行=4 个稳定性指标，列=数据集（跟随
    STUDY_SPECS，当前 7）+Mean），
    Δ>0 绿色、Δ<0 红色（RdYlGn 以 0 为中心），缺失单元格灰底 "-"。
    """
    main_display = MODEL_DISPLAY_NAMES[MAIN_MODEL]
    hgcn_display = MODEL_DISPLAY_NAMES["hgcn"]
    dataset_labels = [label for label, _, _ in STUDY_SPECS] + ["Mean"]
    metric_labels = [STABILITY_METRIC_LABELS[metric] for metric in STABILITY_METRIC_NAMES]

    delta_matrices: dict[str, np.ndarray] = {}
    scale = 0.0
    for subset in TEST_SUBSETS:
        matrix = stability_delta_matrix(tables, subset, model_names, dataset_labels)
        finite = matrix[np.isfinite(matrix)]
        if finite.size:
            scale = max(scale, float(np.max(np.abs(finite))))
        delta_matrices[subset] = matrix
    if scale <= 0.0:
        print("[WARN] No stability deltas available; skip stability figure")
        return figure_dir / "stability_summary.png"
    scale = max(scale, 1e-6)

    fig = plt.figure(figsize=(13.2, 9.0))
    gs = fig.add_gridspec(
        3,
        3,
        left=0.05,
        right=0.88,
        top=0.94,
        bottom=0.05,
        wspace=0.30,
        hspace=0.32,
    )
    cmap = plt.get_cmap("RdBu_r")  # 白为基准（0），红蓝为两端（发散）
    last_im = None
    for idx, subset in enumerate(TEST_SUBSETS):
        row, col = divmod(idx, 3)
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor("#d9d9d9")
        matrix = delta_matrices[subset]
        masked = np.ma.masked_invalid(matrix)
        last_im = ax.imshow(
            masked, cmap=cmap, vmin=-scale, vmax=scale, aspect="auto", interpolation="nearest"
        )
        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                value = matrix[r, c]
                if not np.isfinite(value):
                    ax.text(c, r, "-", ha="center", va="center", fontsize=8, color="0.3")
                    continue
                # 深色底用白字，浅色底用黑字，保证数值可读
                text_color = "white" if abs(value) / scale > 0.55 else "black"
                ax.text(
                    c,
                    r,
                    f"{value:.4f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=text_color,
                )
        ax.set_xticks(range(len(dataset_labels)))
        ax.set_xticklabels(dataset_labels, fontsize=7)
        ax.set_yticks(range(len(metric_labels)))
        ax.set_yticklabels(metric_labels, fontsize=8)
        ax.set_title(f"Test subset {subset}", fontsize=11, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color("0.25")
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)

    if last_im is not None:
        cbar = fig.colorbar(
            last_im,
            ax=fig.axes,
            shrink=0.85,
            pad=0.02,
        )
        cbar.set_label(f"Δ={hgcn_display}-{main_display}", fontsize=10)
        cbar.ax.tick_params(labelsize=8)

    out_path = figure_dir / "stability_summary.png"
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_train_missing_rate_radar(
    tables: SubsetTables, figure_dir: Path, *, by_pattern: bool = False
) -> Path:
    """Write the 2x4 Table 3 radar figure from raw fold-derived means.

    Each vertex is an equal-weight mean across all seven cohorts.  A missing
    cohort leaves that vertex as NaN, so no six-cohort fallback, zero fill, or
    interpolation can enter the plot.
    """
    model_ids = [MAIN_MODEL, "modality_concat__resampler__mean", "hgcn"]

    def aggregate(subset: str, model_name: str, pattern: str) -> float:
        values: list[float] = []
        for _, study, _ in STUDY_SPECS:
            stats = tables.get(subset, {}).get(study, {}).get(model_name, {}).get(pattern)
            if stats is None or not np.isfinite(stats[0]):
                return float("nan")
            values.append(float(stats[0]))
        return sum(values) / len(values) if len(values) == len(STUDY_SPECS) else float("nan")

    values_by_panel: dict[str, dict[str, list[float]]] = {}
    finite_values: list[float] = []
    panel_keys = MISSING_PATTERNS if by_pattern else RADAR_TEST_SUBSETS
    axis_labels = RADAR_TEST_SUBSETS if by_pattern else [PATTERN_LABELS[p] for p in MISSING_PATTERNS]
    for panel_key in panel_keys:
        values_by_panel[panel_key] = {}
        for model_name in model_ids:
            values = (
                [aggregate(subset, model_name, panel_key) for subset in RADAR_TEST_SUBSETS]
                if by_pattern else [aggregate(panel_key, model_name, pattern) for pattern in MISSING_PATTERNS]
            )
            values_by_panel[panel_key][model_name] = values
            finite_values.extend(value for value in values if np.isfinite(value))

    if finite_values:
        radial_min = math.floor(min(finite_values) * 20.0) / 20.0
        radial_max = math.ceil(max(finite_values) * 20.0) / 20.0
        if radial_max <= radial_min:
            radial_max = radial_min + 0.05
    else:
        radial_min, radial_max = 0.40, 0.80
    radial_ticks = np.arange(radial_min, radial_max + 0.025, 0.05)
    theta = np.linspace(0.0, 2.0 * np.pi, len(axis_labels), endpoint=False)
    theta_closed = np.r_[theta, theta[0]]

    fig = plt.figure(figsize=(15.0, 8.4), facecolor="white")
    grid = fig.add_gridspec(2, 4, left=0.045, right=0.985, top=0.82, bottom=0.105, wspace=0.22, hspace=0.30)
    for index, panel_key in enumerate(panel_keys):
        row, col = divmod(index, 4)
        ax = fig.add_subplot(grid[row, col], projection="polar")
        ax.set_facecolor("white")
        ax.set_theta_offset(np.pi / 2.0)
        ax.set_theta_direction(-1)
        ax.set_xticks(theta)
        ax.set_xticklabels(axis_labels, fontsize=8)
        ax.tick_params(axis="x", pad=5)
        ax.set_ylim(radial_min, radial_max)
        ax.set_yticks(radial_ticks)
        ax.set_yticklabels([f"{tick:.2f}" for tick in radial_ticks], fontsize=7, color="0.35")
        ax.set_rlabel_position(22.5)
        ax.grid(color="0.78", linestyle="-", linewidth=0.7)
        ax.spines["polar"].set_color("0.35")
        ax.spines["polar"].set_linewidth(0.8)
        ax.set_title(
            f"Train missing: {PATTERN_LABELS[panel_key]}" if by_pattern else f"Test subset {panel_key}",
            fontsize=10, pad=17
        )
        for model_name in model_ids:
            values = values_by_panel[panel_key][model_name]
            values_closed = np.r_[values, values[0]]
            is_main = model_name == MAIN_MODEL
            ax.plot(
                theta_closed,
                values_closed,
                color=RADAR_MODEL_COLORS[model_name],
                linewidth=2.4 if is_main else 1.25,
                alpha=1.0 if is_main else 0.72,
                solid_capstyle="round",
                zorder=3 if is_main else 2,
                label=RADAR_MODEL_LABELS[model_name],
            )

    legend_ax = fig.add_subplot(grid[1, 3])
    legend_ax.axis("off")
    legend_handles = [
        Line2D(
            [0], [0], color=RADAR_MODEL_COLORS[model_name],
            linewidth=2.4 if model_name == MAIN_MODEL else 1.25,
            alpha=1.0 if model_name == MAIN_MODEL else 0.72,
            label=RADAR_MODEL_LABELS[model_name],
        )
        for model_name in model_ids
    ]
    legend_ax.legend(legend_handles, [handle.get_label() for handle in legend_handles], loc="center", frameon=False, fontsize=10, handlelength=2.8)
    fig.suptitle(
        "Table 3 · Inference inputs by training missing pattern" if by_pattern
        else "Table 3 · Train-missing-rate comparison", fontsize=14, y=0.965
    )
    fig.text(
        0.5,
        0.035,
        ("Panels: training missing rates (P/G/C, %). Axes: inference inputs. Values: seven-cohort mean C-index."
         if by_pattern else "Axes: training missing rates (P/G/C, %). Values: equal-weight means of seven-cohort five-fold C-index means.\n"
         "Radar area is not a stability measure."),
        ha="center",
        fontsize=9,
        color="0.25",
    )
    figure_dir.mkdir(parents=True, exist_ok=True)
    out_path = figure_dir / ("train_missing_rate_radar_by_pattern.png" if by_pattern else "train_missing_rate_radar.png")
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[WRITE] {out_path}")
    print(f"[WRITE] {out_path.with_suffix('.pdf')}")
    return out_path


def write_paper_train_missing_panels(
    tables: SubsetTables,
    figure_dir: Path,
) -> tuple[Path, Path]:
    """Write the two-panel paper summary using cohort-first aggregation."""
    methods = [MAIN_MODEL, "modality_concat__resampler__mean", "hgcn"]
    labels = {MAIN_MODEL: "MOSAIC-Surv", "modality_concat__resampler__mean": "Concat-mean", "hgcn": "HGCN"}
    colors = RADAR_MODEL_COLORS
    x = np.arange(len(MISSING_PATTERNS))
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.8, 4.9), gridspec_kw={"width_ratios": [1.45, 1.0]})

    for method in methods:
        means: list[float] = []
        stds: list[float] = []
        for pattern in MISSING_PATTERNS:
            vals = [tables["PCG"].get(study, {}).get(method, {}).get(pattern, (np.nan, np.nan))[0]
                    for _, study, _ in STUDY_SPECS]
            vals = [float(value) for value in vals if np.isfinite(value)]
            if len(vals) != len(STUDY_SPECS):
                means.append(np.nan); stds.append(np.nan)
            else:
                arr = np.asarray(vals, dtype=float)
                means.append(float(arr.mean())); stds.append(float(arr.std(ddof=0)))
        means_arr, stds_arr = np.asarray(means), np.asarray(stds)
        ax_a.plot(x, means_arr, marker="o", lw=2.0, color=colors[method], label=labels[method])
        valid = np.isfinite(means_arr) & np.isfinite(stds_arr)
        if np.any(valid):
            ax_a.fill_between(x, means_arr - stds_arr, means_arr + stds_arr,
                              where=valid, color=colors[method], alpha=0.14, linewidth=0)
    ax_a.set_title("(a) Fixed inference input: PCG", fontsize=11)
    ax_a.set_xticks(x, [PATTERN_LABELS[p] for p in MISSING_PATTERNS], rotation=30, ha="right", fontsize=8)
    ax_a.set_ylabel("C-index")
    ax_a.set_xlabel("Training missing pattern (P/G/C)")
    ax_a.grid(True, axis="y", ls="--", alpha=0.35)
    ax_a.legend(frameon=False, fontsize=9, title="shaded band = cross-cohort SD", title_fontsize=8)

    input_names = PAPER_INPUT_ORDER
    x2 = np.arange(len(input_names))
    width = 0.36
    for offset, method in enumerate((MAIN_MODEL, "hgcn")):
        vals: list[float] = []
        for subset in input_names:
            model_values = stability_model_values(tables, subset, methods)
            value = model_values.get(method, {}).get("Mean", {}).get("curve_std", np.nan)
            vals.append(float(value) if value is not None else np.nan)
        ax_b.bar(x2 + (offset - 0.5) * width, vals, width=width,
                 color=colors[method], label=labels[method])
    ax_b.set_title("(b) Stability across training patterns", fontsize=11)
    ax_b.set_xticks(x2, input_names)
    ax_b.set_ylabel("Mean SD across 7 training configurations")
    ax_b.grid(True, axis="y", ls="--", alpha=0.35)
    ax_b.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    figure_dir.mkdir(parents=True, exist_ok=True)
    png_path = figure_dir / "paper_train_missing_panels.png"
    pdf_path = png_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def write_paper_train_missing_detail(
    tables: SubsetTables,
    figure_dir: Path,
) -> tuple[Path, Path]:
    """Write cohort-resolved PCG performance and stability-delta detail plots.

    The upper block keeps cohorts separate (one panel per cohort), while the
    lower block plots the seven cohort-paired curve-SD deltas for every
    inference input.  Stability values come from ``stability_model_values``
    and therefore use the seven training-pattern means with population SD.
    """
    methods = [MAIN_MODEL, "modality_concat__resampler__mean", "hgcn"]
    method_labels = {
        MAIN_MODEL: "MOSAIC-Surv",
        "modality_concat__resampler__mean": "Concat-mean",
        "hgcn": "HGCN",
    }
    method_markers = {MAIN_MODEL: "o", "modality_concat__resampler__mean": "s", "hgcn": "^"}
    method_linestyles = {MAIN_MODEL: "-", "modality_concat__resampler__mean": "-.", "hgcn": "--"}

    # A single y range is computed from all seven PCG cohort panels so their
    # heights remain directly comparable. Missing values stay NaN and break
    # the plotted line rather than being replaced or interpolated.
    pcg_values = [
        float(stats[0])
        for _, study, _ in STUDY_SPECS
        for method in methods
        for pattern in MISSING_PATTERNS
        for stats in [tables.get("PCG", {}).get(study, {}).get(method, {}).get(pattern)]
        if stats is not None and np.isfinite(stats[0])
    ]
    if pcg_values:
        data_min, data_max = min(pcg_values), max(pcg_values)
        padding = max(0.01, 0.05 * (data_max - data_min))
        y_min = math.floor((data_min - padding) / 0.02) * 0.02
        y_max = math.ceil((data_max + padding) / 0.02) * 0.02
        if y_max <= y_min:
            y_max = y_min + 0.04
    else:
        y_min, y_max = 0.40, 0.80

    fig = plt.figure(figsize=(14.0, 8.0), facecolor="white")
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=(1.5, 1.0),
        left=0.055,
        right=0.985,
        top=0.965,
        bottom=0.13,
        hspace=0.22,
    )
    top_grid = outer[0].subgridspec(2, 4, wspace=0.28, hspace=0.42)
    x = np.arange(len(MISSING_PATTERNS), dtype=float)
    pattern_labels = [PATTERN_LABELS[pattern] for pattern in MISSING_PATTERNS]

    for panel_index, (cohort_label, study, cohort_color) in enumerate(STUDY_SPECS):
        ax = fig.add_subplot(top_grid[panel_index // 4, panel_index % 4])
        for method in methods:
            values = np.full(len(MISSING_PATTERNS), np.nan, dtype=float)
            pattern_map = tables.get("PCG", {}).get(study, {}).get(method, {})
            for pattern_index, pattern in enumerate(MISSING_PATTERNS):
                stats = pattern_map.get(pattern)
                if stats is not None and np.isfinite(stats[0]):
                    values[pattern_index] = float(stats[0])
            ax.plot(
                x,
                values,
                color=RADAR_MODEL_COLORS[method],
                marker=method_markers[method],
                linestyle=method_linestyles[method],
                linewidth=1.55,
                markersize=4.2,
                markerfacecolor=RADAR_MODEL_COLORS[method],
                markeredgecolor="white",
                markeredgewidth=0.45,
                label=method_labels[method],
                zorder=3,
            )
        ax.set_title(f"(a{panel_index + 1}) {cohort_label}", fontsize=9.5, pad=4)
        ax.set_xlim(-0.25, len(MISSING_PATTERNS) - 0.75)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(x)
        ax.set_xticklabels(pattern_labels, fontsize=6.8)
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter("{x:.2f}")
        ax.tick_params(axis="y", labelsize=7.2, length=2.5, width=0.7, pad=2)
        ax.tick_params(axis="x", labelsize=6.8, length=2.5, width=0.7, pad=1.5)
        ax.grid(True, axis="both", linestyle="--", linewidth=0.45, color="0.84", zorder=0)
        ax.set_axisbelow(True)
        if panel_index % 4 == 0:
            ax.set_ylabel("C-index", fontsize=8.5, labelpad=3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)
            spine.set_color("0.30")

    legend_ax = fig.add_subplot(top_grid[1, 3])
    legend_ax.axis("off")
    method_handles = [
        Line2D(
            [0],
            [0],
            color=RADAR_MODEL_COLORS[method],
            marker=method_markers[method],
            linestyle=method_linestyles[method],
            linewidth=1.55,
            markersize=4.8,
            label=method_labels[method],
        )
        for method in methods
    ]
    legend_ax.legend(
        handles=method_handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=False,
        fontsize=8.2,
        handlelength=2.1,
        borderaxespad=0.0,
        labelspacing=0.7,
    )
    legend_ax.text(
        0.02,
        0.28,
        "Fixed inference input: PCG\nTraining missing rates: P/G/C (%)",
        transform=legend_ax.transAxes,
        fontsize=8.0,
        color="0.25",
        va="top",
        linespacing=1.35,
    )

    # Each group contains the paired cohort deltas.  A point is only drawn
    # when both methods have complete seven-pattern curves for that cohort.
    ax_delta = fig.add_subplot(outer[1])
    offsets = np.linspace(-0.24, 0.24, len(STUDY_SPECS))
    cohort_markers = ["o", "s", "^", "D", "v", "P", "X"]
    all_deltas: list[float] = []
    for input_index, subset in enumerate(PAPER_INPUT_ORDER):
        model_values = stability_model_values(tables, subset, methods)
        subset_values: list[float] = []
        for cohort_index, (cohort_label, _study, cohort_color) in enumerate(STUDY_SPECS):
            mosaic_sd = model_values.get(MAIN_MODEL, {}).get(cohort_label, {}).get("curve_std")
            hgcn_sd = model_values.get("hgcn", {}).get(cohort_label, {}).get("curve_std")
            if mosaic_sd is None or hgcn_sd is None:
                continue
            delta = float(hgcn_sd - mosaic_sd)
            subset_values.append(delta)
            all_deltas.append(delta)
            ax_delta.scatter(
                input_index + offsets[cohort_index],
                delta,
                s=38,
                color=cohort_color,
                marker=cohort_markers[cohort_index],
                edgecolor="white",
                linewidth=0.45,
                zorder=4,
            )
        # The mean diamond is deliberately omitted unless all seven paired
        # cohort values exist; individual available points remain visible.
        if len(subset_values) == len(STUDY_SPECS):
            mean_delta = float(np.mean(subset_values))
            ax_delta.scatter(
                input_index,
                mean_delta,
                s=68,
                marker="D",
                color="black",
                edgecolor="white",
                linewidth=0.6,
                zorder=6,
            )
    if all_deltas:
        delta_min, delta_max = min(min(all_deltas), 0.0), max(max(all_deltas), 0.0)
        delta_padding = max(0.001, 0.10 * (delta_max - delta_min))
        ax_delta.set_ylim(delta_min - delta_padding, delta_max + delta_padding)
    ax_delta.axhline(0.0, color="black", linewidth=0.85, linestyle="-", zorder=2)
    ax_delta.set_xlim(-0.55, len(PAPER_INPUT_ORDER) - 0.45)
    ax_delta.set_xticks(np.arange(len(PAPER_INPUT_ORDER)))
    ax_delta.set_xticklabels(PAPER_INPUT_ORDER, fontsize=8.5)
    ax_delta.set_xlabel("Inference input", fontsize=9.5, labelpad=4)
    ax_delta.set_ylabel("Δ curve SD (C-index)", fontsize=9.5, labelpad=4)
    ax_delta.set_title("(b) Stability across training missing configurations", fontsize=10.5, pad=7)
    ax_delta.text(
        0.995,
        0.97,
        "positive Δ: MOSAIC-Surv more stable\nΔ = SD(HGCN) − SD(MOSAIC-Surv)",
        transform=ax_delta.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color="0.25",
    )
    ax_delta.grid(True, axis="y", linestyle="--", linewidth=0.5, color="0.84", zorder=0)
    ax_delta.grid(False, axis="x")
    ax_delta.set_axisbelow(True)
    cohort_handles = [
        Line2D(
            [0],
            [0],
            color=cohort_color,
            marker=cohort_markers[index],
            linestyle="None",
            markersize=5.5,
            label=cohort_label,
        )
        for index, (cohort_label, _study, cohort_color) in enumerate(STUDY_SPECS)
    ]
    cohort_handles.append(Line2D(
        [0], [0], color="black", marker="D", linestyle="None", markersize=6,
        label="Mean (7 cohorts)",
    ))
    ax_delta.legend(
        handles=cohort_handles,
        ncol=len(cohort_handles),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=False,
        fontsize=8.0,
        columnspacing=1.0,
        handletextpad=0.3,
        borderaxespad=0.0,
    )
    for spine in ax_delta.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("0.30")

    figure_dir.mkdir(parents=True, exist_ok=True)
    png_path = figure_dir / "paper_train_missing_detail.png"
    pdf_path = png_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[WRITE] {png_path}")
    print(f"[WRITE] {pdf_path}")
    return png_path, pdf_path


def write_stability_complete(
    tables: SubsetTables,
    model_names: list[str],
    figure_dir: Path,
) -> tuple[Path, Path]:
    """Write the complete 28x8 HGCN-minus-MOSAIC stability heatmap."""
    dataset_labels = [label for label, _, _ in STUDY_SPECS] + ["Mean"]
    blocks = [stability_delta_matrix(tables, subset, model_names, dataset_labels) for subset in PAPER_INPUT_ORDER]
    matrix = np.vstack(blocks)
    finite = matrix[np.isfinite(matrix)]
    scale = float(np.max(np.abs(finite))) if finite.size else 1.0
    scale = max(scale, 1e-8)
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap="RdBu_r",
                      norm=TwoSlopeNorm(vmin=-scale, vcenter=0.0, vmax=scale), aspect="auto")
    ax.grid(False, which="major")
    ax.set_xticks(np.arange(len(dataset_labels)), dataset_labels, fontsize=8)
    ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0, pad=5)
    local_metric_labels = {
        "curve_std": "SD (7 training configurations)",
        "curve_range": "Range",
        "adjacent_total_variation": "Total variation",
        "max_adjacent_change": "Max step",
    }
    row_labels = []
    for subset in PAPER_INPUT_ORDER:
        row_labels.extend([f"{subset}  {local_metric_labels[m]}" for m in STABILITY_METRIC_NAMES])
    ax.set_yticks(np.arange(len(row_labels)), row_labels, fontsize=7.8)
    ax.tick_params(axis="y", length=0)
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            value = matrix[r, c]
            text = f"{value:.4f}" if np.isfinite(value) else "-"
            color = "white" if np.isfinite(value) and abs(value) / scale > 0.55 else "black"
            ax.text(c, r, text, ha="center", va="center", fontsize=7.0, color=color)
    for y in np.arange(3.5, matrix.shape[0], 4):
        ax.axhline(y, color="white", lw=2.0)
    ax.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, matrix.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.35)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values(): spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax, orientation="horizontal", pad=0.08, fraction=0.05)
    cbar.set_label("Δ = HGCN − MOSAIC-Surv (positive: HGCN more variable)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    figure_dir.mkdir(parents=True, exist_ok=True)
    png_path = figure_dir / "stability_complete.png"
    pdf_path = png_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    project_root = project_root_from_script()
    parser = argparse.ArgumentParser(description="Collect Table 3 train-missing-rate c-index summaries")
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
        "--output-dir",
        default=OUTPUT_DIR,
        help="Grouped output directory name",
    )
    parser.add_argument(
        "--model-name",
        action="append",
        default=None,
        help=(
            "Model directory name to collect. Repeat to keep a subset; "
            "default is the official set {mosaic_surv, hgcn, modality_concat__resampler__mean}."
        ),
    )
    parser.add_argument(
        "--scan-all",
        action="store_true",
        help="Restore old scan-all behavior (discover every model directory on disk).",
    )
    parser.add_argument(
        "--confirm-archive",
        action="store_true",
        help=(
            "确认把已存在的同名 csv/png/pdf 旧产物先归档到 "
            "AnysoleWorkspace/_trash/<date>/ 再写新文件。"
            "不传时只列完整清单并退出，不覆盖任何旧文件。"
        ),
    )
    args = parser.parse_args()

    if args.scan_all:
        model_names_filter = None
    else:
        model_names_filter = args.model_name or list(OFFICIAL_MODELS)

    tables = collect_group(
        args.results_root,
        group_dir=args.group_dir,
        model_names=model_names_filter,
    )
    model_names = (
        discover_all_model_names(args.results_root, args.group_dir)
        if model_names_filter is None
        else list(model_names_filter)
    )
    model_names = sorted(set(model_names), key=model_sort_key)

    output_dir = args.output_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    # 先列完整清单；未传 --confirm-archive 时只列出并退出，不覆盖旧产物。
    archive_existing_artifacts(
        output_dir,
        confirm=args.confirm_archive,
        label="Table3_Train_MissingRate",
    )

    if not model_names:
        print("[WARN] No model metrics collected.")

    for subset in TEST_SUBSETS:
        subset_dir = output_dir / subset
        subset_dir.mkdir(parents=True, exist_ok=True)
        out_path = write_subset_table(subset, tables[subset], model_names, subset_dir)
        print(f"[WRITE] {out_path.relative_to(args.output_root)}")
        stability_path = write_stability_summary(tables, subset, model_names, subset_dir)
        print(f"[WRITE] {stability_path.relative_to(args.output_root)}")
        subset_fig_path = write_subset_figure(
            subset, tables, model_names, subset_dir / "train_missing_rate.png"
        )
        print(f"[WRITE] {subset_fig_path.relative_to(args.output_root)}")
    fig_path = write_combined_figure(tables, model_names, output_dir)
    print(f"[WRITE] {fig_path.relative_to(args.output_root)}")
    stability_fig_path = write_stability_figure(tables, model_names, output_dir)
    print(f"[WRITE] {stability_fig_path.relative_to(args.output_root)}")
    radar_path = write_train_missing_rate_radar(tables, output_dir)
    print(f"[WRITE] {radar_path.relative_to(args.output_root)}")
    reverse_radar_path = write_train_missing_rate_radar(tables, output_dir, by_pattern=True)
    print(f"[WRITE] {reverse_radar_path.relative_to(args.output_root)}")
    for path in write_paper_train_missing_panels(tables, output_dir):
        print(f"[WRITE] {path.relative_to(args.output_root)}")
    for path in write_paper_train_missing_detail(tables, output_dir):
        print(f"[WRITE] {path.relative_to(args.output_root)}")
    for path in write_stability_complete(tables, model_names, output_dir):
        print(f"[WRITE] {path.relative_to(args.output_root)}")
    print("Done.")


if __name__ == "__main__":
    main()
