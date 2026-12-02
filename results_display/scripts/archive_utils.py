"""展示层旧产物归档工具。

项目规则：不直接删除旧展示产物；统一移动到
`AnysoleWorkspace/_trash/<YYYY-MM-DD>/<原相对路径>`，同一天重复归档时
加时间戳避免覆盖。Table4 的两个展示脚本已有等价实现，这里抽出共享版本，
供 L1 展示流程中的 Table1 / Table3 / FigC 复用；同时提供展示输入的五折
C-index 完整性读取校验，调用方可将坏单元格降级为 "-"。
"""

from __future__ import annotations

import csv
import datetime
import math
import shutil
from pathlib import Path
from typing import Iterable


def project_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


def trash_root() -> Path:
    return (
        project_root_from_script()
        / "AnysoleWorkspace"
        / "_trash"
        / datetime.date.today().isoformat()
    )


def archive_path(path: Path) -> Path | None:
    """把旧产物移到 AnysoleWorkspace/_trash/<date>/，不删除。

    返回归档目标；源文件不存在时返回 None。
    """
    path = Path(path)
    if not path.exists():
        return None

    project_root = project_root_from_script()
    try:
        relative = path.relative_to(project_root)
    except ValueError:
        relative = Path(path.name)

    target = trash_root() / relative
    if target.exists():
        stamp = datetime.datetime.now().strftime("%H%M%S%f")
        if target.is_dir():
            target = target.with_name(f"{target.name}.{stamp}")
        else:
            target = target.with_name(f"{target.stem}.{stamp}{target.suffix}")

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(target))
    print(f"[ARCHIVE] {path} -> {target}")
    return target


def list_existing_artifacts(output_dir: Path) -> list[Path]:
    """列出 output_dir 下所有将被覆盖的展示产物（递归：csv/png/pdf）。"""
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return []
    paths = (
        set(output_dir.rglob("*.csv"))
        | set(output_dir.rglob("*.png"))
        | set(output_dir.rglob("*.pdf"))
    )
    return sorted(paths)


def archive_existing_artifacts(
    output_dir: Path,
    *,
    confirm: bool,
    label: str = "Table3",
) -> list[Path]:
    """先列完整清单；confirm=False 时只列清单并退出，不覆盖任何旧文件。"""
    existing = list_existing_artifacts(output_dir)
    if not existing:
        return []

    print(f"[INVENTORY] {label}: {len(existing)} existing artifact(s) under {output_dir}")
    for path in existing:
        print(f"  - {path}")

    if not confirm:
        raise SystemExit(
            f"[ERROR] {label}: refusing to overwrite existing artifacts without confirmation. "
            "Re-run with --confirm-archive to move them to AnysoleWorkspace/_trash/<date>/ first."
        )

    for path in existing:
        archive_path(path)
    return existing


EXPECTED_FOLDS = frozenset(range(5))


def table1_mosaic_model_dir(results_root: Path, study: str, test_dir: str = "L0Test") -> Path:
    """Return the explicit Table1 L0 MosaicSurv source for one cohort.

    The cohort token is part of the directory contract; do not select a
    source by glob ordering because Table1 contains one independent batch per
    cohort (and L1 must never silently fall back to this source).
    """
    if not study.startswith("tcga_"):
        raise ValueError(f"expected tcga study name, got {study!r}")
    token = study.removeprefix("tcga_").upper()
    path = (
        Path(results_root)
        / "Table1_Cindex_Main"
        / test_dir
        / f"L0_{token}_poe_model_val"
        / f"{study}__L0__cell_norm__uni_v1__mosaic_surv"
        / "mosaic_surv"
    )
    if not path.is_dir():
        raise FileNotFoundError(f"missing official Table1 MosaicSurv source: {path}")
    return path


def _fold_column(fieldnames: list[str]) -> str:
    for name in fieldnames:
        if str(name).strip().lower() == "fold":
            return name
    for name in fieldnames:
        if str(name).strip().lower() in {"", "unnamed: 0"}:
            return name
    raise ValueError("missing fold column (expected 'fold' or the first unnamed index column)")


def read_fold_cindex(csv_path: Path) -> dict[int, float]:
    """Read exactly one finite C-index value for each fold 0..4."""
    path = Path(csv_path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "test_cindex" not in reader.fieldnames:
            raise ValueError(f"{path}: missing test_cindex column")
        fold_column = _fold_column(reader.fieldnames)
        values: dict[int, float] = {}
        for row_number, row in enumerate(reader, start=2):
            raw_fold = str(row.get(fold_column, "")).strip()
            try:
                fold_float = float(raw_fold)
                if not math.isfinite(fold_float):
                    raise ValueError
                fold = int(fold_float)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{path}: row {row_number} has invalid fold ID {raw_fold!r}") from None
            if fold_float != fold or fold not in EXPECTED_FOLDS:
                raise ValueError(f"{path}: row {row_number} has fold ID {raw_fold!r}; expected 0..4")
            if fold in values:
                raise ValueError(f"{path}: duplicate fold ID {fold}")
            raw_cindex = str(row.get("test_cindex", "")).strip()
            try:
                cindex = float(raw_cindex)
            except (TypeError, ValueError):
                raise ValueError(f"{path}: fold {fold} has invalid test_cindex {raw_cindex!r}") from None
            if not math.isfinite(cindex) or not 0.0 <= cindex <= 1.0:
                raise ValueError(f"{path}: fold {fold} has invalid test_cindex {raw_cindex!r}; expected finite value in [0,1]")
            values[fold] = cindex
    if set(values) != EXPECTED_FOLDS:
        raise ValueError(f"{path}: expected exactly folds 0..4; got {sorted(values)}")
    return values


def validate_summary_long(summary_path: Path, subsets: Iterable[str]) -> dict[str, dict[int, float]]:
    """Read summary_long.csv, returning only complete valid requested subsets."""
    path = Path(summary_path)
    requested = set(subsets)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "subset" not in reader.fieldnames or "fold" not in reader.fieldnames:
            raise ValueError(f"{path}: summary_long.csv must contain subset and fold")
        if "test_cindex" not in reader.fieldnames:
            raise ValueError(f"{path}: summary_long.csv missing test_cindex column")
        values: dict[str, dict[int, float]] = {subset: {} for subset in requested}
        invalid: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            subset = str(row.get("subset", "")).strip()
            if subset not in requested:
                continue
            raw_fold = str(row.get("fold", "")).strip()
            try:
                fold_float = float(raw_fold)
                if not math.isfinite(fold_float):
                    raise ValueError
                fold = int(fold_float)
            except (TypeError, ValueError, OverflowError):
                invalid.add(subset)
                continue
            if fold_float != fold or fold not in EXPECTED_FOLDS:
                invalid.add(subset)
                continue
            if fold in values[subset]:
                invalid.add(subset)
                continue
            raw_cindex = str(row.get("test_cindex", "")).strip()
            try:
                cindex = float(raw_cindex)
            except (TypeError, ValueError):
                invalid.add(subset)
                continue
            if not math.isfinite(cindex) or not 0.0 <= cindex <= 1.0:
                invalid.add(subset)
                continue
            values[subset][fold] = cindex
    valid = {
        subset: folds
        for subset, folds in values.items()
        if subset not in invalid and set(folds) == EXPECTED_FOLDS
    }
    bad = sorted(requested - set(valid))
    if bad:
        print(f"[WARN] {path}: incomplete/invalid subset/fold coverage for {bad}; those subsets are '-'")
    return valid
