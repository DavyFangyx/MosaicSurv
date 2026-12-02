# Table4：组件消融实验

## 实验目的与完整模型

通过改变读出结构、训练范式或损失项，检验 MosaicSurv 各组件对完整模态预测与缺失模态鲁棒性的贡献。

完整模型采用可学习加权 PoE-VAE、FiLM 条件化生存头、七个非空模态子集的生存训练及训练期模态 dropout。编码器、PoE 与读出头联合优化，目标为重建损失 + Jeffreys 正则 + Cox 生存损失。

七个队列为 BRCA、COAD、KIRC、KIRP、LIHC、LUAD、LUSC，各使用相同五折划分。各组共享隐变量128、读出隐藏维128、解码器隐藏维512，学习率0.001、权重衰减0.0001、batch size 16、有监督训练20轮；除明确移除的组件外，正则目标权重0.1、生存权重1、模态 dropout 0.35保持一致，随机种子为1。

以下逐组说明实际改动与保留项。共享编码器、PoE、解码器与损失公式见 [主模型结构与训练方法](../../methods/MosaicSurv_主模型结构.md)；其他对照方法的结构见 [基线设置](../../methods/对照模型设置.md)，不以该文替代本表的消融实现定义。

完整模型的读出为：模式嵌入8×32（只使用7个非空模式）→32至256线性映射产生 γ、β→对128维后验均值做 `(1+γ)⊙μ+β` 调制→128→128→128→1风险头。两层隐藏映射均使用 ReLU 与0.1 dropout，FiLM 的调制参数零初始化。联合目标为 `L_rec + β_reg J + λ L_surv`，λ=1，β_reg 在前3轮从0升至0.1。

有监督训练使用 RAdam、3轮学习率 warmup 和余弦调度。训练期模态掩码由种子、折号和患者 ID 确定，折内固定；模拟缺失不删除完整病例的真实重建目标。七子集生存目标固定为各模式 Cox 项乘1/7后相加，少于8人的项跳过，其余项不重新归一化。

## A 组：读出头与训练增强对照

### A1：读出头结构

三组均保留七个非空子集的生存训练和0.35模态 dropout，只改变生存读出结构。

| 实验组 | 生存读出 | 相对完整模型的主要改变 | 检验问题 |
|---|---|---|---|
| 完整模型 | FiLM 条件化共享头 | 无 | 同批次参照 |
| Single + Enumeration | 不使用模式条件化的普通共享单头 | FiLM 条件化头替换为共享单头 | 模式条件化的作用 |
| Multi-head | 七个子集专用 MLP，共享最终线性分类层 | FiLM 共享 MLP 替换为子集专用 MLP | 条件化参数共享与专用映射的差异 |

**Single + Enumeration（`mosaic_surv_single_enum`）**：以普通共享 MLP 替换 FiLMHead。所有模式共用同一条128→128→128→1路径，隐藏层仍为 ReLU 与0.1 dropout。该头忽略传入的模式编号，但各模式仍分别重算 PoE，并保留七子集 Cox 监督。编码器、可学习 PoE 权重、解码器、重建、Jeffreys 正则及0.35模态 dropout 均保留。不使用同时移除枚举的普通 Single 作为本组对照。

**Multi-head（`mosaic_surv_multi`）**：每个非空模式具有独立的128→128→128 MLP，隐藏层为 ReLU 与0.1 dropout；七条分支共用最后的128→1线性风险层。模式编号决定选择哪条 MLP。移除的是 FiLM 调制与隐藏映射的跨模式共享，不是为七个模式训练七个完整模型；编码器、PoE、解码器、最终线性层和联合目标仍共享，七子集训练及0.35模态 dropout 保留。

### A2：子集训练与缺失增强

三组均使用相同的 FiLM 条件化共享头，分别考察七子集枚举和随机模态 dropout。

| 实验组 | 子集枚举训练 | 模态 dropout | 相对完整模型的主要改变 |
|---|---|---|---|
| 完整模型 | 保留 | 0.35 | 无 |
| No Enumeration | 移除，仅训练当前可用输入 | 0.35 | 移除七子集枚举 |
| No Dropout | 保留 | 0 | 移除随机缺失增强 |

两类比较共享同一个完整模型，共五个不同模型。各变体分别与完整模型比较；No Enumeration 与 No Dropout 不作为彼此的直接对照。生存头在训练和推理时均使用后验均值 μ，采样 z 只用于 VAE 重建。

**No Enumeration（`mosaic_surv_noenum`）**：保留与完整模型相同的 FiLMHead，将七模式生存监督关闭。每次训练前向按当前可用性掩码计算一次 PoE，将其后验均值 μ 输入相应模式的 FiLM 头，仅计算这一次 Cox 损失；不再对七个模式重复融合并按1/7求和。0.35模态 dropout、可学习 PoE 权重、三路重建与 Jeffreys 正则均保留。

**No Dropout（`mosaic_surv_nodropout`）**：只将训练期模态 dropout 概率从0.35改为0。完整病例的基础训练前向保留三模态输入，七模式生存监督仍逐模式构造各子集后验。编码器内部的0.25 dropout 和读出头内部的0.1 dropout 不因此关闭；“No Dropout”在本表特指无额外模态缺失增强。

## B 组：训练范式

| 实验组 | 训练设置 | 与完整模型的区别 |
|---|---|---|
| Two-stage | 先进行 VAE 预训练，再冻结编码、PoE 与解码部分，仅训练 FiLM 生存头；采用两阶段范式 | 生存监督不能端到端更新表征 |
| Frozen | 预训练 VAE 后冻结主干，进行 FiLM 读出的冻结表征探针训练 | 检验固定无监督表征的生存预测能力；保留原冻结探针范式 |

两组均保留 FiLM 与子集读出；VAE 预训练预算为10轮，batch size 128。Two-stage 与 Frozen 是原两阶段训练和冻结探针范式的两个变体，不能概括为仅改变“是否预训练”的单变量对照。

**两组共同的预训练阶段**：仅在本队列当前折的训练患者上优化 `L_rec + β_reg J`，不使用生存监督。优化器为 AdamW，学习率0.0001、权重衰减0.0001、batch size 128、10轮；学习率1轮 warmup 后余弦衰减，正则权重前3轮升至0.1。按验证 VAE 损失选择预训练 checkpoint，再进入20轮的有监督读出训练。配置中预留的多队列列表不表示这两组实际使用跨队列预训练。

**Two-stage（`mosaic_surv_twostage`）**：通过 B 训练路径加载预训练模型，冻结 WSI resampler、三路编码器、PoE 权重、WSI 目标池化头、三路解码器和重建方差参数，仅训练 FiLMHead。冻结模块置于评估模式。第二阶段只优化七子集 Cox 生存目标，不联合更新 VAE；前向仍可为重建采样 z，但生存头输入始终为 μ。没有缺失特征回填后再编码的步骤，也不采用旧 B 模型的编码器分组微调学习率。

**Frozen（`mosaic_surv_frozen`）**：通过 A 训练路径加载预训练模型，冻结范围与上述 Two-stage 相同，由 FiLMHead 接受七子集 Cox 监督。底座中保留的 `linear_probe` 被显式冻结，不参与预测；这里的“探针”是 FiLM 加两层 MLP 的风险读出，不能写成单层线性 Cox probe。第二阶段前向使用后验均值，重建和正则不参与优化。

当前两组均为“预训练主干固定、只训练 FiLM 读出”；不能将两行解释为“主干微调 vs 主干冻结”的对照。它们区别在 A/B 训练路径及相关前向行为，分别与从头联合训练的完整模型比较。

## C 组：正则与生存监督

| 实验组 | 改变的组件 | 保留的组件 | 检验问题 |
|---|---|---|---|
| KL | 将 Jeffreys 正则替换为标准 KL，目标权重仍为0.1 | 重建与生存目标、FiLM、子集训练 | 正则形式的作用 |
| No Jeffreys | 将正则权重置0 | 重建与生存目标、FiLM、子集训练 | 分布正则项的作用 |
| Detached | 阻断生存损失对编码器和 PoE 模态权重的梯度 | 生存损失仍训练 FiLM 头；重建与正则仍训练表征 | 生存监督塑造共享表征的作用 |

**KL（`mosaic_surv_kl`）**：仅将联合后验相对于标准正态先验的 Jeffreys 散度替换为单向 `KL(q_joint ∥ N(0,I))`。KL 按 latent 维度与 batch 求均值，目标权重仍为0.1并保留3轮热身；联合目标为 `L_rec + β_reg KL + λ L_surv`。它不是将 PoE 换成 MVAE，也不引入 MVAE 的子集 ELBO 或独立 Cox 头。

**No Jeffreys（`mosaic_surv_nojeffreys`）**：沿用完整模型类，将正则目标权重置0，联合目标为 `L_rec + λ L_surv`。三路编码器、可学习 PoE 权重、FiLMHead 和七子集 Cox 监督均保留；该组不冻结 VAE，不删除重建，也不改用 KL。

**Detached（`mosaic_surv_detached`）**：保留数值上的 `L_rec + β_reg J + λ L_surv`，生存权重λ仍为1。在七子集生存分支重算 PoE 时关闭梯度记录，使生存损失不能更新编码器、上游 WSI resampler 或 PoE 模态权重；FiLMHead 继续接受生存损失梯度。VAE 分支仍按重建与 Jeffreys 正则更新主干，解码器继续从重建目标学习。因此该组既不是移除生存损失，也不是冻结整个主干。

## 实现键与模型选择

| 论文组名 | 实际模型键 | 相对完整模型的实现开关 |
|---|---|---|
| 完整模型 | `mosaic_surv` | 联合训练、FiLM、七子集、模态 dropout 0.35 |
| Single + Enumeration | `mosaic_surv_single_enum` | 共享普通 MLP，忽略模式编号；保留枚举 |
| Multi-head | `mosaic_surv_multi` | 七条专用 MLP，末端线性风险层共享 |
| No Enumeration | `mosaic_surv_noenum` | `uses_multi_pattern_surv=False`，一次当前模式 Cox |
| No Dropout | `mosaic_surv_nodropout` | `POE_MODALITY_DROPOUT=0` |
| Two-stage | `mosaic_surv_twostage` | B 路径预训练，第二阶段冻结主干 |
| Frozen | `mosaic_surv_frozen` | A 路径预训练，只训练 FiLMHead，线性 probe 冻结 |
| KL | `mosaic_surv_kl` | Jeffreys 替换为标准 KL |
| No Jeffreys | `mosaic_surv_nojeffreys` | `POE_BETA_TARGET=0` |
| Detached | `mosaic_surv_detached` | `surv_detach_poe=True`，只切断生存分支的主干梯度 |

各模型实现位于 `models/ablation_models/`；No Dropout 与 No Jeffreys 通过配置改变完整模型的对应参数。共享读出和梯度逻辑位于 `models/model_utils.py`、`models/model_SurvTriPoEVAE.py`；阶段分派与 checkpoint 选择位于 `utils/core_utils.py`。

最终生存模型统一按 PCG 验证 C-index 选点；No Enumeration 的基础验证前向在本批对应 PCG。Single + Enumeration、Multi-head、Two-stage、Frozen 的历史结果曾按七模式验证均值选点，现已注册按 PCG 选点的重训任务，旧结果仅作备份，不作为新实验结论。Two-stage 与 Frozen 的预训练 checkpoint 仍按验证 VAE 损失选择，其他训练设置不变。

## 测试条件与指标

完整模态评估包含全部10个模型，在 P+C+G 输入下比较五折 C-index 均值与标准差。输入为冻结 UNI-v1、scFoundation cell_norm 和 L0 临床特征。

缺失模态评估仅包含 A 组五个模型，分别测试 P、C、G、PC、PG、CG、PCG；输入的基因特征为 scFoundation cell_norm，其他特征不变。各模型只训练一次，所有测试子集使用同一折模型。

同训练配置的完整模型统一引用 Table1 的正式五折 checkpoint：PCG 复用原结果，缺失输入由同一套 checkpoint 补测，不再分别重训参照模型。四个重训变体的完整与缺失预测也共用一次正式训练。Table3 的训练缺失配比与模态 dropout 设置不同，仍使用各自独立模型。单个变体平均分较高或较低只说明观测差异，不能仅据五折均值或标准差宣称统计显著。
