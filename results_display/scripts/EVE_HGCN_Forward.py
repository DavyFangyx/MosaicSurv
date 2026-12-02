"""
EVE1/EVE2/EVE3 的 hgcn 前向（hgcn 为第三方管线，不走 EVE_External_Forward 引擎）。
EVE3 独立输出中的 test_result.csv 记录完整病例 PCG 复现 C-index。

- EVE1：加载 TCGA-COAD hgcn 各折 checkpoint（seed_*/fold_{k+1}/*.pth），对
  CPTAC-COAD 的 hgcn pack 全部患者做无梯度前向，输出与引擎同格式的
  results/EVE1_Table1_Cindex_Main/hgcn/split_{k}_results.pkl
  + test_result.csv（per-fold C-index，sksurv tied_tol 与内部同口径）。
- EVE2：对 TCGA-COAD hgcn pack 的第 k 折训练集患者前向，输出
  results/EVE2_FigC_KM_curves/train_forward/hgcn/split_{k}_results_train.pkl
  （τ_k = 训练集风险中位数，供 EVE2 display 多数票投票）。

EVE1/EVE2 前置：CPTAC-COAD hgcn pack 已构建
（SurvPGC_Workspace/hgcn data/cptac_coad/pack/kimianet__msigdb_gsea_families__L0）。

用法（SurvPGC env，GPU）:
  python results_display/scripts/EVE_HGCN_Forward.py --eve3-all --prepare-assets --gpu 1
  python results_display/scripts/EVE_HGCN_Forward.py --eve3-all --gpu 1
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from Table1_HGCN_Forward import (
    HGCN_DROPOUT,
    HGCN_MIX,
    HGCN_N_HIDDEN,
    HGCN_OUT_CLASSES,
    HGCN_TRAIN_USE_TYPE,
    load_hgcn_modules,
)

EVE1_ROOT = Path("results/EVE1_Table1_Cindex_Main")
EVE2_TRAIN_ROOT = Path("results/EVE2_FigC_KM_curves/train_forward")
EVE3_ROOT = Path("results/EVE3_HGCN_Modality_Missing_Natural")
EVE3_ASSET_ROOT = Path("SurvPGC_Workspace/hgcn_eve3")
# Fixed before reproduction; never relax these after a failed comparison.
RISK_RTOL = 1e-5
RISK_ATOL = 1e-6


def hgcn_model_dir(source: str) -> Path:
    """Table1 L0Test 树里源 study 的 hgcn 模型目录。"""
    from dataset_deployment.registry import get_dataset_config

    token = get_dataset_config(source).display_name.split("-")[1]
    return Path("results/Table1_Cindex_Main/L0Test") / f"L0_{token}_full_model_val" \
        / f"{source}__L0__cell_norm__uni_v1" / "hgcn"
HGCN_WSI_EXPERIMENT = "kimianet"
HGCN_GENE_EXPERIMENT = "msigdb_gsea_families"
HGCN_CLINIC_SCHEME = "L0"


def load_pack(study: str, build) -> tuple[list[str], dict, dict]:
    pack_dir = build.hgcn_pack_dir(
        study,
        wsi_experiment=HGCN_WSI_EXPERIMENT,
        gene_experiment=HGCN_GENE_EXPERIMENT,
        clinic_scheme=HGCN_CLINIC_SCHEME,
        repo_root=Path(_PROJECT_ROOT),
    )
    if not pack_dir.is_dir():
        raise FileNotFoundError(f"missing hgcn pack: {pack_dir}")
    patients = [str(p) for p in joblib.load(pack_dir / "patients.pkl")]
    sur_and_time = joblib.load(pack_dir / "sur_and_time.pkl")
    all_data = joblib.load(pack_dir / "all_data.pkl")
    patients = [p for p in patients if p in all_data]
    return patients, sur_and_time, all_data


def build_model(train, all_data):
    import torch

    return train.fusion_model_mae_2(
        img_in_feats=train._infer_hgcn_in_feats(all_data, "x_img", 1024),
        rna_in_feats=train._infer_hgcn_in_feats(all_data, "x_rna", 1024),
        cli_in_feats=train._infer_hgcn_in_feats(all_data, "x_cli", 1024),
        n_hidden=HGCN_N_HIDDEN,
        out_classes=HGCN_OUT_CLASSES,
        dropout=HGCN_DROPOUT,
        train_type_num=len(HGCN_TRAIN_USE_TYPE),
    ).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def forward_risks(train, model, all_data, patient_ids) -> dict[str, float]:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    risks: dict[str, float] = {}
    with torch.no_grad():
        for pid in patient_ids:
            graph = all_data[pid].to(device)
            out_pre, _, _, _ = model(graph, HGCN_TRAIN_USE_TYPE, HGCN_TRAIN_USE_TYPE, mix=HGCN_MIX)
            risks[pid] = float(out_pre[0].detach().cpu().numpy()[0])
    return risks


def load_clinical_lookup(target: str) -> dict[str, tuple]:
    import pandas as pd

    clinical = pd.read_csv(f"datasets_csv/clinical_data/{target}_clinical.csv", index_col=0)
    default_subtype = target.replace("cptac_", "").upper()
    lookup: dict[str, tuple] = {}
    for case_id, row in clinical.iterrows():
        stage = str(row.get("stage", "N/A")) if pd.notna(row.get("stage", "N/A")) else "N/A"
        subtype = str(row.get("subtype", default_subtype)) if pd.notna(row.get("subtype", default_subtype)) else default_subtype
        lookup[str(case_id)] = (stage, subtype, target)
    return lookup


def save_pkl(out_path: Path, patient_ids, risks, times, censorships, clinical_lookup) -> None:
    from utils.file_utils import _save_pkl

    payload = {}
    for pid in patient_ids:
        payload[pid] = {
            "time": np.asarray(times[pid], dtype=np.float64),
            "risk": np.asarray(risks[pid], dtype=np.float64),
            "censorship": np.asarray(censorships[pid], dtype=np.float64),
            "clinical": [clinical_lookup.get(pid, ("N/A", "COAD", "cptac_coad"))],
            "logits": np.asarray([risks[pid]], dtype=np.float64),
        }
    _save_pkl(str(out_path), payload)


def run_cohort(source: str, target: str, folds: list[int]) -> None:
    import torch
    from sksurv.metrics import concordance_index_censored

    train, build = load_hgcn_modules()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_patients, target_sur, target_data = load_pack(target, build)
    source_patients, source_sur, source_data = load_pack(source, build)
    print(f"[HGCN] target pack {target} n={len(target_patients)} source pack {source} n={len(source_patients)}")

    clinical_lookup = load_clinical_lookup(target)
    target_times, target_events, target_cens = {}, {}, {}
    for pid in target_patients:
        target_times[pid] = float(target_sur[pid][-1])
        target_events[pid] = float(target_sur[pid][0]) > 0.5
        target_cens[pid] = 1.0 - float(target_sur[pid][0])

    model_dir = hgcn_model_dir(source)
    split_dir = Path(f"splits/5foldcv/{source}")
    eve1_out = EVE1_ROOT / target / "hgcn"
    eve2_out = EVE2_TRAIN_ROOT / source / "hgcn"
    eve1_out.mkdir(parents=True, exist_ok=True)
    eve2_out.mkdir(parents=True, exist_ok=True)
    cindex_rows = []
    for fold in folds:
        ckpt_paths = sorted(model_dir.glob(f"seed_*/fold_{fold + 1}/*.pth"))
        if not ckpt_paths:
            print(f"[HGCN] fold {fold}: missing checkpoint -> skip")
            continue
        model = build_model(train, target_data)
        model.load_state_dict(torch.load(str(ckpt_paths[0]), map_location=device))
        model.eval()

        # EVE1：目标队列全部患者
        risks = forward_risks(train, model, target_data, target_patients)
        save_pkl(eve1_out / f"split_{fold}_results.pkl", target_patients, risks,
                 target_times, target_cens, clinical_lookup)
        times_arr = np.asarray([target_times[p] for p in target_patients])
        event_arr = np.asarray([target_events[p] for p in target_patients])
        risk_arr = np.asarray([risks[p] for p in target_patients])
        cindex = float(concordance_index_censored(event_arr, times_arr, risk_arr, tied_tol=1e-08)[0])
        cindex_rows.append({
            "test_cindex": cindex, "test_cindex_ipcw": 0.0, "test_IBS": 0.0,
            "test_iauc": 0.0, "test_iauc_list": 0.0, "test_loss": 0.0, "test_BS": 0.0,
        })
        print(f"[HGCN EVE1 {target}] fold {fold}: cindex={cindex:.4f} n={len(target_patients)}")

        # EVE2：源队列第 k 折训练集
        import pandas as pd

        split_df = pd.read_csv(split_dir / f"splits_{fold}.csv")
        train_ids = [str(p) for p in split_df["train"].dropna().tolist() if str(p) in source_data]
        train_risks = forward_risks(train, model, source_data, train_ids)
        source_times, source_cens = {}, {}
        for pid in train_ids:
            source_times[pid] = float(source_sur[pid][-1])
            source_cens[pid] = 1.0 - float(source_sur[pid][0])
        save_pkl(eve2_out / f"split_{fold}_results_train.pkl", train_ids, train_risks,
                 source_times, source_cens, {})
        print(f"[HGCN EVE2 {source}] fold {fold}: train forward n={len(train_ids)}")
        del model

    if cindex_rows:
        import pandas as pd
        pd.DataFrame(cindex_rows).to_csv(eve1_out / "test_result.csv", index=False)
        print(f"[WRITE] {eve1_out / 'test_result.csv'}")


def eve3_cohort(study: str):
    import pandas as pd
    from EVE3_Table2_Modality_Missing_Natural import load_study_missing

    _, missing = load_study_missing(study)
    if missing["submitter_id"].duplicated().any():
        raise ValueError(f"{study}: duplicate natural-missing patient IDs")
    meta = pd.read_csv(f"datasets_csv/eve3_metadata/{study}.csv", index_col=0)
    meta["case_id"] = meta["case_id"].astype(str)
    labels = meta.groupby("case_id")[["survival_months", "censorship"]].nunique(dropna=False)
    if (labels != 1).any().any():
        raise ValueError(f"{study}: inconsistent patient survival labels")
    labels = meta.drop_duplicates("case_id").set_index("case_id")
    times = labels["survival_months"].to_numpy(dtype=float)
    cens = labels["censorship"].to_numpy(dtype=float)
    if not np.isfinite(times).all() or not np.isin(cens, [0, 1]).all():
        raise ValueError(f"{study}: invalid survival labels")
    available = {}
    for row in missing.itertuples():
        flags = [row.has_P, row.has_G, row.has_C]
        if any(flag not in (0, 1) for flag in flags) or not 0 < sum(flags) < 3:
            raise ValueError(f"{study}/{row.submitter_id}: invalid natural availability {flags}")
        expected_code = "".join(name for name, flag in zip("PGC", flags) if flag)
        if set(str(row.class_code)) != set(expected_code) or len(str(row.class_code)) != len(expected_code):
            raise ValueError(f"{study}/{row.submitter_id}: class_code disagrees with availability")
        available[str(row.submitter_id)] = [
            name for name, flag in zip(HGCN_TRAIN_USE_TYPE, flags) if flag
        ]
    return meta, labels, available


def eve3_source(study: str):
    from Table1_CoxBreslow_Forward import load_effective_config

    model_dir = Path("results/Table2_Baselines") / f"{study}__L0__cell_norm__uni_v1" / "hgcn"
    config = load_effective_config(model_dir)
    expected = {"STUDY": study, "WSI_EXPERIMENT": HGCN_WSI_EXPERIMENT,
                "GENE_EXPERIMENT": HGCN_GENE_EXPERIMENT, "CLINIC_EXPERIMENT": HGCN_CLINIC_SCHEME}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{model_dir}: {key}={config.get(key)!r}, expected {value!r}")
    seed_dir = model_dir / f"seed_{int(config['SEED'])}"
    for fold in range(5):
        paths = list((seed_dir / f"fold_{fold + 1}").glob("*.pth"))
        if len(paths) != 1:
            raise ValueError(f"{seed_dir}: fold {fold} requires exactly one checkpoint, got {paths}")
    if not (seed_dir / "all_gnn_time.pkl").is_file():
        raise FileNotFoundError(seed_dir / "all_gnn_time.pkl")
    dirs = {key: Path(config[key].replace("\\ ", " "))
            for key in ("DATA_ROOT_DIR", "GENE_DIR", "CLINIC_DIR", "SPLIT_DIR")}
    return model_dir, seed_dir, dirs


def eve3_splits(study, split_dir, missing_ids, packed_ids):
    import pandas as pd

    folds = []
    for fold in range(5):
        path = split_dir / f"splits_{fold}.csv"
        frame = pd.read_csv(path)
        splits = {key: frame[key].dropna().astype(str).tolist() for key in ("train", "val", "test")}
        for key, ids in splits.items():
            if len(ids) != len(set(ids)) or set(ids) & missing_ids or set(ids) - packed_ids:
                raise ValueError(f"{path}/{key}: duplicate, natural-missing overlap or unpacked IDs")
        if set(splits["train"]) & set(splits["test"]):
            raise ValueError(f"{path}: train/test overlap")
        folds.append(splits)
    return folds


def eve3_assets(study, build, asset_root, *, prepare=False):
    """Read existing native assets or prepare a separate, natural-missing-only cache."""
    import torch
    from native_hgcn.rna import DEFAULT_MSIGDB_FAMILY_GMT, build_case_rna, load_gene_families, resolve_rna_tsv

    meta, labels, available = eve3_cohort(study)
    model_dir, seed_dir, dirs = eve3_source(study)
    pack_dir = build.hgcn_pack_dir(
        study, wsi_experiment=HGCN_WSI_EXPERIMENT, gene_experiment=HGCN_GENE_EXPERIMENT,
        clinic_scheme=HGCN_CLINIC_SCHEME, repo_root=Path(_PROJECT_ROOT))
    packed_ids = list(map(str, joblib.load(pack_dir / "patients.pkl")))
    if len(packed_ids) != len(set(packed_ids)) or set(packed_ids) & set(available):
        raise ValueError(f"{pack_dir}: duplicate IDs or natural-missing patients in source pack")
    splits = eve3_splits(study, dirs["SPLIT_DIR"], set(available), set(packed_ids))
    clinic = build.load_clinic_pkl_bundle(dirs["CLINIC_DIR"])
    missing_clinic = [pid for pid, use in available.items() if "cli" in use and pid not in clinic["x_cli"]]
    if missing_clinic:
        raise FileNotFoundError(f"{study}: missing native clinical encodings: {missing_clinic}")

    target = asset_root / study
    img_path = target / "P" / HGCN_WSI_EXPERIMENT / "t_img_fea.pkl"
    rna_path = target / "G" / HGCN_GENE_EXPERIMENT / "t_rna_fea.pkl"
    if not prepare and target.exists() and not (img_path.is_file() and rna_path.is_file()):
        raise FileNotFoundError(f"{study}: incomplete EVE3 asset directory: {target}")
    if not prepare and img_path.is_file() and rna_path.is_file():
        images, rnas = joblib.load(img_path), joblib.load(rna_path)
    else:
        if prepare and target.exists():
            raise FileExistsError(f"refusing to overwrite EVE3 assets: {target}")
        # Select only target patients; do not apply the complete-cohort allowlist.
        native_images = joblib.load(dirs["DATA_ROOT_DIR"] / "t_img_fea.pkl")
        images = {pid: native_images[pid] for pid, use in available.items()
                  if "img" in use and pid in native_images}
        del native_images
        native_rnas = joblib.load(dirs["GENE_DIR"] / "t_rna_fea.pkl")
        rnas = {pid: native_rnas[pid] for pid, use in available.items()
                if "rna" in use and pid in native_rnas}
        del native_rnas
        raw_images, raw_rnas = {}, {}
        for pid, use in available.items():
            group = meta[meta["case_id"] == pid]
            if "rna" in use and pid not in rnas:
                token = group["rna_file_name"].iloc[0]
                path = resolve_rna_tsv(study, pid, token)
                if path is None:
                    raise FileNotFoundError(f"{study}/{pid}: observed RNA has no raw TSV ({token})")
                raw_rnas[pid] = token
            if "img" in use and pid not in images:
                from native_hgcn.wsi import resolve_svs_path
                paths = [(sid, resolve_svs_path(study, sid)) for sid in group["slide_id"].unique()]
                if not paths or any(path is None for _, path in paths):
                    raise FileNotFoundError(f"{study}/{pid}: observed pathology has missing slides: {paths}")
                raw_images[pid] = paths
        print(f"[EVE3 ASSETS] {study} missing={len(available)} native_P={len(images)} "
              f"native_G={len(rnas)} native_C={len(available) - len(missing_clinic)} "
              f"raw_P_to_encode={len(raw_images)} raw_G_to_encode={len(raw_rnas)}", flush=True)
        if not prepare:
            return None
        if raw_rnas:
            families = load_gene_families(gmt_path=DEFAULT_MSIGDB_FAMILY_GMT)
            for pid, token in raw_rnas.items():
                result = build_case_rna(study, pid, token, families)
                if result is None:
                    raise ValueError(f"{study}/{pid}: RNA graph construction failed")
                rnas[pid] = result[0].cpu().numpy()
        if raw_images:
            from native_hgcn.generate import merge_patient_patch_dict
            from native_hgcn.kimianet import load_kimianet
            from native_hgcn.wsi import extract_slide_features

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            encoder = load_kimianet(device=device)
            for pid, paths in raw_images.items():
                slides = []
                for sid, path in paths:
                    cache = target / "wsi_cache" / Path(sid).stem
                    slides.append((sid, extract_slide_features(path, cache, model_final=encoder, device=device)))
                images[pid] = merge_patient_patch_dict(slides)
            del encoder
    graphs = {}
    expected_images = {pid for pid, use in available.items() if "img" in use}
    expected_rnas = {pid for pid, use in available.items() if "rna" in use}
    if set(images) != expected_images or set(rnas) != expected_rnas:
        raise ValueError(f"{study}: asset IDs disagree with natural availability")
    for pid in expected_images:
        expected_slides = {Path(str(sid)).stem for sid in meta.loc[meta["case_id"] == pid, "slide_id"]}
        actual_slides = {str(key).rsplit("/", 1)[0] for key in images[pid] if "/" in str(key)}
        if actual_slides != expected_slides or any("/" not in str(key) for key in images[pid]):
            raise ValueError(f"{study}/{pid}: pathology slide mismatch: expected={expected_slides}, actual={actual_slides}")
    for pid, use in available.items():
        graph = build.assemble_case_graph(
            pid, meta[meta["case_id"] == pid], wsi_root=img_path.parent, gene_root=rna_path.parent,
            clinic_root=dirs["CLINIC_DIR"], clinic_bundle=clinic, t_img_fea=images, t_rna_fea=rnas)
        if graph.data_type != use:
            raise ValueError(f"{study}/{pid}: graph modalities {graph.data_type} != natural {use}")
        for name in HGCN_TRAIN_USE_TYPE:
            x = getattr(graph, f"x_{name}")
            edge = getattr(graph, f"edge_index_{'image' if name == 'img' else name}")
            if (x.ndim != 2 or x.shape[1] != 1024 or not torch.isfinite(x).all()
                    or (x.shape[0] == 0) != (name not in use)
                    or edge.ndim != 2 or edge.shape[0] != 2 or edge.dtype != torch.long
                    or (edge.numel() and (edge.min() < 0 or edge.max() >= x.shape[0]))):
                raise ValueError(f"{study}/{pid}/{name}: invalid observed features")
        graphs[pid] = graph
    if prepare:
        for path, payload in ((img_path, images), (rna_path, rnas)):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                joblib.dump(payload, handle)
    print(f"[EVE3 ASSETS OK] {study} natural_graphs={len(graphs)}", flush=True)
    return model_dir, seed_dir, pack_dir, splits, labels, available, graphs


def run_eve3(study, folds, asset_root, out_root):
    import torch
    import pandas as pd

    train, build = load_hgcn_modules()
    prepared = eve3_assets(study, build, asset_root)
    if prepared is None:
        raise FileNotFoundError(f"{study}: prepare separate EVE3 assets with --prepare-assets first")
    model_dir, seed_dir, pack_dir, splits, labels, available, graphs = prepared
    out_dir = out_root / study / "hgcn"
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite EVE3 results: {out_dir}")
    source = joblib.load(pack_dir / "all_data.pkl")
    patients = list(map(str, joblib.load(pack_dir / "patients.pkl")))
    survival = joblib.load(pack_dir / "sur_and_time.pkl")
    if set(source) != set(patients) or set(survival) != set(patients):
        raise ValueError(f"{pack_dir}: inconsistent patient/graph/label keys")
    reference_risks = joblib.load(seed_dir / "all_gnn_time.pkl")
    reference_ci = pd.read_csv(model_dir / "test_result.csv")["test_cindex"].to_numpy(dtype=float)
    if reference_ci.shape != (5,) or not np.isfinite(reference_ci).all():
        raise ValueError(f"{model_dir}: incomplete PCG reference")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source.update(graphs)
    output_rows = []
    for fold in folds:
        test_ids = splits[fold]["test"]
        ids = test_ids + sorted(available)
        for pid in test_ids:
            event, time = survival[pid]
            if (int(event) != 1 - int(labels.loc[pid, "censorship"]) or
                    not np.isclose(time, labels.loc[pid, "survival_months"], rtol=0, atol=1e-8)):
                raise ValueError(f"{study}/{pid}: source and EVE3 survival labels disagree")
        model = build_model(train, source)
        checkpoint = next((seed_dir / f"fold_{fold + 1}").glob("*.pth"))
        model.load_state_dict(torch.load(str(checkpoint), map_location=device), strict=True)
        model.eval()
        risks = {}
        with torch.no_grad():
            for pid in ids:
                graph = source[pid].to(device)
                use = available.get(pid, HGCN_TRAIN_USE_TYPE)
                prediction = model(graph, HGCN_TRAIN_USE_TYPE, use, mix=HGCN_MIX)[0][0]
                risks[pid] = float(prediction.detach().cpu().reshape(-1)[0])
        if not np.isfinite(list(risks.values())).all():
            raise ValueError(f"{study}/fold {fold}: nonfinite risks")
        bad = [pid for pid in test_ids if pid not in reference_risks or not np.isclose(
            risks[pid], float(reference_risks[pid]), rtol=RISK_RTOL, atol=RISK_ATOL)]
        if bad:
            raise ValueError(f"{study}/fold {fold}: PCG risk reproduction failed: {bad}")
        ci = float(train.get_val_ci(
            {pid: risks[pid] for pid in test_ids},
            {pid: survival[pid][-1] for pid in test_ids},
            {pid: survival[pid][0] for pid in test_ids}))
        if not np.isclose(ci, reference_ci[fold], rtol=0, atol=1e-8):
            raise ValueError(f"{study}/fold {fold}: PCG C-index {ci} != {reference_ci[fold]}")
        times = labels["survival_months"].to_dict()
        cens = labels["censorship"].to_dict()
        payload = {pid: {"time": np.asarray(np.float64(np.float32(times[pid]))), "risk": np.asarray(risks[pid]),
                         "censorship": np.asarray(cens[pid]),
                         "clinical": [("N/A", study.removeprefix("tcga_").upper(), study)],
                         "logits": np.asarray([risks[pid]])} for pid in ids}
        out_dir.mkdir(parents=True, exist_ok=True)
        import pickle
        with (out_dir / f"split_{fold}_results.pkl").open("xb") as handle:
            pickle.dump(payload, handle)
        output_rows.append({"test_cindex": ci})
        max_diff = max(abs(risks[pid] - float(reference_risks[pid])) for pid in test_ids)
        print(f"[EVE3 PCG OK] {study} fold={fold} test={len(test_ids)} missing={len(available)} "
              f"max_risk_abs_diff={max_diff:.9g} cindex={ci:.9g}", flush=True)
        del model
    # This CSV records PCG reproduction, not the mixed-cohort score; partial runs omit it.
    if folds == list(range(5)):
        pd.DataFrame(output_rows).to_csv(out_dir / "test_result.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="EVE1/EVE2 hgcn 前向（按队列）")
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--cohort", default="coad,brca", help="逗号分隔：coad/brca")
    eve3 = parser.add_mutually_exclusive_group()
    eve3.add_argument("--eve3-study", choices=["tcga_brca", "tcga_coad", "tcga_kirc", "tcga_kirp",
                                              "tcga_lihc", "tcga_luad", "tcga_lusc"])
    eve3.add_argument("--eve3-all", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="EVE3 只读资产与划分核验")
    parser.add_argument("--prepare-assets", action="store_true", help="构建独立 EVE3 原生资产，不写训练 pack")
    parser.add_argument("--asset-root", type=Path, default=EVE3_ASSET_ROOT)
    parser.add_argument("--out-root", type=Path, default=EVE3_ROOT)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    folds = [int(part) for part in args.folds.split(",") if part.strip()]
    if not folds or len(folds) != len(set(folds)) or any(fold not in range(5) for fold in folds):
        raise ValueError("folds must be unique integers in 0..4")
    if args.eve3_study or args.eve3_all:
        from EVE3_Table2_Modality_Missing_Natural import EVE3_STUDIES
        studies = EVE3_STUDIES if args.eve3_all else [args.eve3_study]
        if args.preflight and args.prepare_assets:
            parser.error("--preflight and --prepare-assets are mutually exclusive")
        if args.preflight or args.prepare_assets:
            _, build = load_hgcn_modules()
            for study in studies:
                eve3_assets(study, build, args.asset_root, prepare=args.prepare_assets)
        else:
            for study in studies:
                run_eve3(study, folds, args.asset_root, args.out_root)
        return
    if args.preflight or args.prepare_assets:
        parser.error("EVE3 asset options require --eve3-study or --eve3-all")
    cohort_map = {"coad": ("tcga_coad", "cptac_coad"), "brca": ("tcga_brca", "cptac_brca")}
    for name in [item.strip() for item in args.cohort.split(",") if item.strip()]:
        source, target = cohort_map[name]
        run_cohort(source, target, folds)


if __name__ == "__main__":
    main()
