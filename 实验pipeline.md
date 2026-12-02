# 实验 pipeline（MosaicSurv）

本文件定义当前实验计划；详细分组、配置与指标见 `z_temp/实验配置清单.md`。构建历史保留在 `z_temp/dataset_build/`，不作为现行实验设置。

## 1. 研究问题

1. 完整模态下，MosaicSurv相对单模态、双模态及三模态方法的生存预测能力如何？
2. 推理期任意模态缺失、训练期不同模态缺失，以及真实天然缺失分别带来什么影响？
3. 条件化读出、子集训练、联合生存监督与分布正则分别贡献了什么？
4. 重构特征是否保持下游响应、群体分布及患者级身份信息，模型能否迁移到独立外部队列？

## 2. 公共实验条件

内部主线为TCGA-BRCA、COAD、KIRC、KIRP、LIHC、LUAD、LUSC七队列，使用患者级五折划分。P、G、C分别为病理、基因、临床模态；常规冻结表征为UNI-v1、scFoundation及L0临床prompt，HGCN保留原生图表征。

完整预测与缺失预测是不同实验条件。Table1、Table2、Table3与Table4（完整与缺失模态）统一使用cell_norm；不把不同批次或不同输入设置的主模型分数相互替换。

## 3. 内部实验

| 实验 | 比较设计 | 核心指标 | 说明 |
|---|---|---|---|
| Table1 | MosaicSurv 对比 13 个单/双/三模态基线，完整模态输入 | C-index、IBS、时间依赖 AUC、平均排名、配对检验 | `z_temp/experiments/Table1/Table1_design.md` |
| Table2 | MosaicSurv 对比五个缺失模态基线，完整病例训练，七子集测试 | 各输入条件的 C-index | `z_temp/experiments/Table2/Baselines_tests.md` |
| Table3 | 三方法共享七种训练缺失设置，各评七测试子集 | C-index 与跨缺失条件变化 | `z_temp/experiments/Table3/Table3_design.md` |
| Table4 | A1 读出头、A2 训练增强、B 训练范式、C 损失项；分完整与缺失评估，完整模型作共同参照 | 相对同批次完整模型的 C-index 差异 | `z_temp/experiments/Table4/ablation_checklist.md` |
| FigC | 每个模型按折内风险中位数分高低风险组 | KM、log-rank、HR 及 95%CI | `z_temp/experiments/FigC/KM_curve_design.md` |
| FigD | 同患者真实与重构特征的配对对照，当前为第 0 折 | 注意力、降维分布/距离、患者级检索 | `z_temp/experiments/FigD/FigD_design.md` |

## 4. 外部迁移与天然缺失

实验说明独立放在 `z_temp/experiments/EVE/EVE_design.md`。

- EVE1：TCGA源模型零微调迁移到CPTAC-COAD/BRCA，比较外部C-index及内部参照。
- EVE2：以源训练折中位风险作阈值，五折多数票划分外部高低风险组，比较生存曲线、log-rank和HR/CI。
- EVE3：TCGA天然缺失患者与本折完整测试患者组成评估集，仅统计至少一方天然缺失的可比对；与四个缺失处理基线比较，并报告完整病例参照。

EVE1/2是独立外部验证，EVE3是内部来源的天然缺失评估。CPTAC-COAD为100例/8事件，BRCA为95例/2事件；EVE3 包含七队列、五模型、五折共 175 次预测，天然缺失 65 人，其中缺 P 45 人、缺 G 20 人。EVE3完整PCG参照先求各癌种五折均值，再求七癌种等权均值，不附标准差，不与混合配对指标的患者对加权口径混用。低事件数、重复评估相同患者和表征差异需分别披露。

投稿取舍保留EVE3正文评估；EVE1/2受外部事件数限制，是否展示需结合不确定性另行决定。尚未采用CPTAC与TCGA混合评估方案。

## 5. 数据与证据边界

数据构建资料统一放在 `z_temp/dataset_build/`，分别记录通用规范、TCGA、CPTAC、COADREAD和其他外部切片队列；它们是独立构建参考，不是当前实验配置来源。COADREAD属于合并队列准备，不自动纳入当前七队列对比。

现有内部验证集与测试集重合；当前 Table2/Table4 主模型复用 Table1 正式 checkpoint 与结果，Table1/Table2 的 HGCN 统一使用 Table2 的20轮正式运行，Table3 保留独立配置。HGCN 使用原生图表征及其优化器，不同方法并非严格同配置实验。Table4 生存头 train/eval 均使用 μ，采样 z 仅用于 VAE 重建；B 组两种训练范式不是单因素对照。

FigD 的分布与检索覆盖七队列及五种输入条件；LUAD/LUSC attention 的 C/G 因所选患者原始 WSI 暂不可用而未完成。对应旧图不计入当前实验结果。

不确定性随缺失程度的单调性与校准曲线尚需独立实验支持，不能从VAE结构或IBS结果直接推定。

## 6. Bstar统一事件加权交接（2026-12-02）

现行设计见 [Bstar统一事件加权实现与实验验收](z_temp/experiments/Table3/Bstar_统一事件加权设计.md)，取代此前直接推广原B的收尾方案。本轮仅更新文档，不修改代码、配置或结果。

第一部分由实现Agent完成统一损失及消融接线，主Agent审查通过后才进入第二部分：主模型与每个相关消融的逐批等效性验证、COAD/KIRC缺P60%的小范围试跑、Bstar全量Table3和归档。

最终目标是将统一规则接入 `mosaic_surv`，不是并存两套正式训练算法；`mosaic_surv_event_cox` 仅在验证通过后停止新任务，历史checkpoint加载路径仍需兼容。完整病例逐位等价尚待验证，不能提前据此改写旧结果来源。

Table1/2/4、EVE3沿用旧结果以完整病例及推理兼容性验收通过为前提，且不更换原源checkpoint。旧Table3不再进入Bstar正式主结果，但保留历史证据；任何归档移动须先列清单并确认。
