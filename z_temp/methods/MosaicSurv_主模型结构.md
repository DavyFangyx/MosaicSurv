# MosaicSurv 主模型结构与训练方法

本文描述当前完整模型的编码、融合、重建与生存读出，实验配置键为 `mosaic_surv`。

WSI、Gene、Clinic经独立编码器输出对角高斯后验，由带固定标准正态先验的加权PoE融合为联合后验。解码器从采样隐变量重构各模态目标，FiLM生存头根据后验均值和可用模态模式预测风险。实验分组见[实验配置清单](../实验配置清单.md)。

对应实现：[model_mosaic_surv.py](/data/fangyuxuan/projects/medical_dl/SurvPGC_github_init/models/ablation_models/model_mosaic_surv.py) 与 [model_SurvTriPoEVAE.py](/data/fangyuxuan/projects/medical_dl/SurvPGC_github_init/models/model_SurvTriPoEVAE.py)。入口类强制 `poe_variant="C"`、挂上 `FiLMHead`，并冻结旧的 `fuse_fc / classifier / linear_probe`；骨干是三模态 PoE-VAE。

```
WSI / Gene / Clinic
        |
   各模态 Encoder
        |  (mu_i, logvar_i)
        v
  Generalized PoE  ->  (mu_joint, logvar_joint)
        |
        |- 训练采样 z，推理取 mu_joint
        |
        |- 三个 Decoder 重建各模态
        |
        +- FiLMHead(mu, pattern_id) -> Cox risk
```

---

## 1. 总体框架

| 项 | 实现 |
|---|---|
| 训练模式 | 编码器、PoE、解码器和生存头从头联合训练，无预训练阶段 |
| 生存头 | 共享 MLP，用 7 种缺失模式 embedding 做 FiLM |
| 总损失 | `L = L_rec + beta * J + lambda * L_surv` |
| 代码 | `MosaicSurv` = `SurvTriPoEVAE`（`poe_variant="C"`）+ `FiLMHead` |

和相邻消融的差别：

- Single + Enumeration：同一套 VAE 和七子集训练，共享普通 MLP，无 FiLM 条件化。
- Multi-head：七个子集专用 MLP，共享最终线性风险层。
- 完整模型：共享 MLP，通过 FiLM 对可用模态模式进行条件化。

---

## 2. 输入

| 模态 | 特征 | 形状 |
|---|---|---|
| WSI | 冻结 UNI-v1 | `(B, n_patch, 1024)`，`n_patch` 可变，带 padding mask |
| Gene | 冻结 scFoundation `cell_norm` | `(B, 4, 768)` |
| Clinic | L0 临床 prompt 冻结特征 | `(B, n_c, 512)`，`n_c` 初始化时按 `.pt` 检测 |

数据加载器提供 P/G/C 可用性掩码，PoE 只融合可用模态。Table1/Table2 的完整模型采用0.35模态 dropout；Table3 关闭额外 dropout，Table4 按消融设置调整。掩码由种子、折号与患者 ID 确定，同一患者的训练掩码在折内固定，且至少保留一个模态。详见 [缺失模态处理](缺失模态处理.md)。

隐变量维度硬编码 `d_z = 128`。

---

## 3. 编码器

三路专家结构相同、权重独立，各自输出对角高斯 `(mu_i, logvar_i)`，形状 `(B, 128)`，`logvar` clamp 到 `[-4, 2]`。

### 3.1 WSI：MIL Resampler + TokenSetEncoder

```
patches (B, n_patch, 1024)
  Linear(1024 -> 768)
  K=16 个可学习 query，对 patch 做 2 层 cross-attention（使用 padding mask）
  再 1 层 query 间 self-attention
-> wsi_tokens (B, 16, 768)
-> TokenSetEncoder -> (mu_wsi, logvar_wsi)
```

WSI 重建目标不走 posterior 分支，而是独立池化头：`mean(wsi_tokens) -> Linear(768, 768)`。

### 3.2 Gene / Clinic：TokenSetEncoder

```
[mu_query, logvar_query, tokens]
  -> 1 层 Transformer（LN -> MHA -> residual -> LN -> FFN）
  -> 取两个 query，分别 Linear 到 128 维
```

Gene 输入 dim=768，Clinic 输入 dim=512，不先投影到同一维。三路 TokenSetEncoder 均为1层、8个注意力头、前馈隐藏维1024，编码器 dropout 为0.25；FiLM 读出 MLP 的 dropout 单独为0.1。

---

## 4. Generalized PoE

三个模态专家加一个固定先验`N(0, I)`，先验精度为1。令`avail`表示当前可用模态集合，模态权重通过masked softmax仅在该集合上归一化：

```
alpha = masked_softmax(a, avail)
tau_i = exp(-logvar_i)        # 即 1 / sigma_i^2
tau_joint = 1 + sum_{i in avail} alpha_i * tau_i
mu_joint = (sum_{i in avail} alpha_i * tau_i * mu_i) / tau_joint
```

完整模型的模态权重可学习，初始 logits 为0，对可用专家赋予相同的初始权重。

重参数化：训练 `z = mu + sigma * eps`，推理 `z = mu_joint`。Decoder 用 `z`；FiLM 生存头用 `mu`。

---

## 5. Decoder 与 VAE 损失

每个模态一个 decoder，输入只有 `z`，不拼接 condition：

```
Linear(128, 512) -> ELU -> Linear(512, out_dim)
```

| Decoder | 输出 | 重建目标 |
|---|---|---|
| WSI | 768 | 独立池化头 `wsi_target` |
| Gene | `4 x 768` | 原始 gene tokens |
| Clinic | `n_c x 512` | 原始 clinic tokens |

完整病例的训练增强只改变融合可用性，`available_mask`不屏蔽重建监督，重建目标仍覆盖三种真实模态。每模态学习一个标量观测对数方差`logvar_m`，并clamp到`[-4, 4]`：

```
L_rec_m = MSE_m / (2 * sigma_m^2) + 0.5 * log(sigma_m^2)
L_rec   = sum_m L_rec_m
```

正则项是 joint 后验与 `N(0,I)` 的 Jeffreys 散度：

```
J = 0.5 * mean_j (sigma_j^2 + 1/sigma_j^2 - 2 + mu_j^2 * (1 + 1/sigma_j^2))
```

---

## 6. FiLM 生存头

真正的预后头是 `FiLMHead`（[model_utils.py](/data/fangyuxuan/projects/medical_dl/SurvPGC_github_init/models/model_utils.py)）：

```
pattern_id in {1..7}          # P=1, G=2, PG=3, C=4, PC=5, GC=6, PGC=7
                              # bit0=WSI, bit1=Gene, bit2=Clinic

e = Embedding(8, 32)[pattern_id]
(gamma, beta) = Linear(32 -> 256)(e)  # 2 * d_z；权重偏置初始化为 0
z_tilde = (1 + gamma) * mu + beta     # 起步等价于恒等变换

h = Linear(128 -> mmhid) -> ReLU -> Dropout(0.1)
  -> Linear(mmhid -> mmhid) -> ReLU -> Dropout(0.1)
risk = Linear(mmhid -> 1)(h)
```

当前实验 `mmhid=128`。7 种缺失模式共享同一套 MLP，只通过 FiLM 的 `gamma, beta` 区分。

---

## 7. 7-pattern Cox 与联合训练

主模型从头联合优化：

```
L = L_rec + beta * J + lambda * L_surv
```

生存损失权重 λ=1，正则目标权重 β=0.1；β 在前3轮由0线性升至目标值。学习率0.001、权重衰减0.0001、RAdam、batch size 16，共训练20轮。

Table4的Two-stage/Frozen为独立训练范式，No Enumeration与完整模型均以`mu`作为生存头输入。各实验的训练与选模配置见[Table1](../experiments/Table1/Table1_design.md)、[Table2](../experiments/Table2/Baselines_tests.md)、[Table4](../experiments/Table4/ablation_checklist.md)和[对照模型设置](对照模型设置.md)。

`L_surv` 不是只对当前 `avail` 算一次 Cox，而是对 7 种模式分别重做 PoE 再加权平均：

1. 用已经算好的三路 `(mu_i, logvar_i)`
2. 对模式 `s in {P, G, C, PG, PC, GC, PGC}`，只取真实拥有该模式全部模态的样本
3. 按该模式的 avail mask 再融合一次 PoE
4. `FiLMHead(mu_s, s)` 得到该模式的 risk
5. 子集人数 `>= 8` 才计入 Cox，否则跳过；跳过项不重新归一化其余项
6. `L_surv = sum_s (1/7) * Cox_s`，固定按七个模式的权重计算

前向里的 VAE 重建仍按样本真实 `avail` 融合；生存损失则在同一组 encoder 后验上枚举 7 种融合模式。当前 train/eval 的生存头均使用 `mu`；采样 `z` 仅用于 VAE 重建。推理时不再枚举，只用当前真实缺失模式对应的 `pattern_id`，取 `mu_joint` 过 FiLM 得到 risk。

---

## 8. 数据流

**训练**

```
三模态输入 + avail
  -> Encoder 得到 (mu_wsi, mu_gene, mu_clinic)
  -> PoE(真实 avail) -> 采样 z -> Decoder -> L_rec + beta * J
  -> 对 7 个 pattern 再 PoE -> FiLMHead -> lambda * L_surv
```

**推理**

```
可用模态 Encoder
  -> PoE(真实 avail) -> mu_joint
  -> pattern_id = bits_to_id(avail)
  -> FiLMHead(mu_joint, pattern_id) -> risk
```
