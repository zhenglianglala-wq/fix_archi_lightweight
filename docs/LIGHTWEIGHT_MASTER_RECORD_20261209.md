# 屋顶标注纠错轻量化主线（GPU 1）完整实验台账、锁定协议与下一轮交接手册

- **更新时间**：2026-12-09
- **适用接棒对话**：`4neon`（负责原始基线对照 + 近几年纠错 SOTA 对照 + Light-V3 `Q1–Q4` 四大范式跃迁 + 后续 `< 20M` 轻量化迭代）
- **工作区根目录**：`/Volumes/zhengliangl/architecture`
- **工作站主机**：`ssh sxzx`（双 RTX 3090 24GB，**本线严格只用 GPU 1 `CUDA_VISIBLE_DEVICES=1`，严禁触碰 GPU 0 及外部监控进程**）

---

## 一、永久锁定训练与审核协议（严禁擅自改动）

> **2026-12-15 长期记忆更新（用户明确锁定，最高优先级）**：
> - 当前所有纠错实验统一使用**原生 `BONAI 1024×1024`**（仅以原生 `1024×1024` 尺寸训练、校准与审核 BONAI，**禁止将 1024 裁剪或缩放为 512**，当前实验不再混入 WHU 512 / Inria）；
> - 工作站新实验队列统一使用纯 BONAI manifest：`/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/bonai_only_empty_manifest.json`；
> - 模型结构仍保持 32 倍数自动 pad/unpad 能力，其余硬约束（`< 20.0M`、零蒸馏零教师、`mild85`、`clean ≥ 98.0%`、下限 10 轮/早停耐心 5 轮/无紧上限）不变。

1. **轻量化参数硬上限**：
   - 本线整网推理参数严格 **`< 20.0M`**（2026-12-09 用户最终锁定）；
   - **全程零蒸馏、零教师模型**（严禁引入 SAM、DINOv3、e6 软标签或任何重型教师监督）。
2. **原生多尺寸支持（训练 + 审核全链路）**：
   - 模型必须原生支持多尺寸输入（32 倍数自动 pad/unpad）；
   - **原生 `1024×1024` 数据（BONAI、Inria）直接按 `1024×1024` 输入训练与审核**；
   - **原生 `512×512` 数据（WHU）直接按 `512×512` 输入训练与审核**；
   - **严禁把 1024 审核图强裁为 512，也禁止把 512 强行拉伸为 768/1024**；训练阶段采用**按尺寸分桶混合训练（Size-Bucketed Training）**。
3. **统一三数据集与输入口径**：
   - 三数据集联合训练：**BONAI**（固定地理分组 train 2412 / calib 288 / audit 288~300，排除运动场 `L18_107040_219552`，官方 test 零读取）+ **WHU**（`whu_train` 1600/ep，`whu_val` 审核）+ **Inria**（`inria_train` 800×1024 或 1600×512/ep，`inria_val` 审核）；
   - 统一输入难度 `mild85`（约 **75.60%** 三库宏平均输入 IoU：BONAI 1024 `75.29%`、WHU 512 `74.77%`、Inria 1024 `76.75%`）；
   - 屋顶 ≠ 侧立面/地基（BONAI 使用 `roof_mask` 及已核验 `roof_coco_source_policy`）。
4. **统一训练轮次与验收门限**：
   - 训练轮次：**不设紧上限（`max_epochs=60`）、下限 10 轮（`min_epochs=10`）、早停耐心 5 轮（`patience=5`）**；
   - Clean 保持门限：审核集 **`clean ≥ 98.0%`**（建议校准集设 `clean_min_calib = 0.986` 以抵消校准→审核约 `0.5–0.8pp` 域移）；
   - 严禁预先主观判定 IoU 上限，必须从实测误差出发设计大幅架构改动，用真实三库原生指标说话。
5. **工程铁律**：
   - **永不向正在跑训练的工作目录热覆盖代码**（每个新系列必须使用独立工作目录）；
   - ExFAT 文件遍历必须排除 `._*` 与 `.DS_Store`；
   - 验证/校准/审核 DataLoader 固定 `workers=0` 防 CUDA fork 死锁；
   - 简单查询/文献检索等轻量任务优先派发 `flash` 子代理处理。

---

## 二、历史全部已尝试方案与实测结果台账

### 2.1 轻量主线历代成绩（三库原生生态 `mild85` 审核）

| 系列 / 模型 | 训练数据 | 参数量 | BONAI 1024（总 / shift / partial / missing / rgb / clean） | WHU 512（总 / clean） | Inria 1024（总 / clean） | 三库宏平均 | 结论与教训 |
|---|---|---:|---|---|---|---|---|
| `v2_lite_vmamba` | 单 BONAI | 15.51M | `80.49%` / — / — / — / `55.82%` / `98.96%` | — | — | — | `Lite-VMamba-T` 切片继承验证成功 |
| `v3_dual_shift` | 单 BONAI | 15.51M | `81.25%` / — / — / — / `55.86%` / `98.28%` | — | — | — | 单库 BONAI 轻量化早期高点 |
| `v4_plus_o1` / `v5_plus_o2fg` | 单 BONAI | 15.51M | `77.06%` / `77.62%`（掉点） | — | — | — | **教训**：无门控逐像素软并集覆盖全图会严重掉点 |
| `r1`–`r6_plus_o4_dysample` | 单 BONAI | 15.52M | `r6` 单库 `83.04%` (`clean=97.74%`, `rgb=56.66%`) | 零样本 `83.80%` | 零样本 `82.90%` | `83.25%` | 仅单库训跨域弱，且 clean 略低于 98% |
| `r6_champion_3ds_train` | **三数据集** | 15.52M | `80.58%` / `76.88%` / `83.51%` / `81.36%` / `55.35%` / `98.14%` | `93.98%` / `99.81%` | `88.48%` / `98.78%` | **`87.68%`** | 三库轻量基线；暴露 `shift` 短板、R2 空转、三库域冲突 |
| `branch_a_inst_poly_v2_3ds` | **三数据集** | 15.57M | `80.16%` / — / — / — / `53.71%` / `98.39%` | `93.19%` | `87.73%` | `87.03%` | 边缘/多边形辅助略弱于 `r6` |
| `p5_dual_fft_shift_align` | **三数据集** | 15.81M | `80.29%` / `77.43%` / `82.50%` / `80.98%` / `56.05%` / `97.90%` | `94.04%` / `99.81%` | `88.64%` / `98.82%` | `87.66%` | `shift` 与 `rgb` 抬升，但校准选出过严 `add=0.65` 拖累 `partial` |
| `p6_obj_gate_style_film` | **三数据集** | 15.83M | `81.08%` / `77.78%` / `83.85%` / `81.65%` / `57.12%` / `97.62%` | `94.57%` / `99.92%` | `89.21%` / `98.77%` | `88.29%` | 旧盲 RGB 轻量化高点；暴露盲主干天花板与 R1 远区幻觉 |
| `q1_raft_corr_align` (修复版) | **三数据集** | 16.12M | `80.62%` / `80.17%` / `80.87%` / `81.66%` / `55.02%` / `97.32%` | **`95.22%`** / `99.92%` | `88.76%` | `88.20%` | WHU 512 纪录；证实 4D 相关体对 `shift` 有效，但仍受盲 RGB 限制 |
| `sota_crm_cvpr2022_3ds` | BONAI-only | 8.56M | `83.56%` / `79.72%` / `90.16%` / `82.15%` / — / `98.97%` | — | — | — | SOTA 零预训练 4ch 早融合 + CAM，揭示早融合决定 `partial` |
| `sota_cascadepsp_cvpr2020_3ds` | BONAI-only | 42.01M | `84.76%` / `80.77%` / `91.27%` / `83.54%` / — / `98.96%` | — | — | — | SOTA 42M R50 2 步级联，强力验证权重共享级联精修 |
| `sota_segrefiner_neurips2023_3ds` | BONAI-only | 66.74M | `77.77%` / `74.91%` / `81.99%` / `76.15%` / — / `98.63%` | — | — | — | 66.7M 离散扩散 SOTA 显著落后 |
| **`x1_early_cascade_crm_hrnet18`** | **三数据集** | **`11.61M`** | **`84.29%`** / `80.51%` / `90.67%` / `83.07%` / — / **`99.35%`** | `91.74%` | `88.04%` | `88.02%` | 早融合 7ch HRNet-W18 + 2 步级联 + CAM + 3D，超 `CRM` 且 `clean 99.35%` |
| **`x3_flow_morph_cascade_hrnet18`** | **三数据集** | **`11.84M`** | **`85.38%`** / **`82.26%`** / **`91.31%`** / **`84.05%`** / — / **`98.83%`** | `92.98%` | **`89.74%`** | **`89.37%`** | **2026-12-16 全场新冠军**：以 11.84M 全面击败 42M `CascadePSP`、66.7M `SegRefiner` 与全部旧 `<20M` 模型！详见 `纠错/分析/GPU1轻量化与SOTA全周期总结_20261216.md` |

> **已明确废弃并彻底清理的禁区（严禁复现）**：
> - `ObjBoxSDF-Net`（含 303M 冻结 `DINOv3-ViT-L`）——违背轻量化约束，已删除；
> - `branch_b/d/e`、`roofpeel_*`、`teacher_cache_e6`、`export_teacher_probs.py`（SAM / DINOv3 / e6 教师蒸馏）——用户严禁任何蒸馏与教师模型，已全部清理；
> - `PureLite P7/P8` 小幅增量修补——用户明确认为改动过小不值得跑，已取消。
> - `PureLite P1–P4` 中断教训：`P1` 在 ep3 时因向同目录热覆盖 `train_branches.py` 崩溃，`P7` 因 `_UniformPatchWrapper` 漏对齐 `teacher_s4` 在 ep1 退出；已全部在新架构中根治。

### 2.2 全工作站 Backbone 纯 RGB 精度摸底与 BONAI 1024 全量 1440 例误差尸检

1. **Backbone 死锁现象（BONAI 1024 纯 RGB）**：
   - `Lite-VMamba-T` (`15.83M`, `p6`) = **`57.12%`**（BONAI 512 裁片 `59.26%`，WHU 512 **`86.29%`**，Inria 1024 **`74.86%`**）
   - `VMamba-T + Lite-Neck` (`29.7M`) = `57.24%`
   - `OverLoCK-T` (`41.9M`) = `57.39%`
   - `VMamba-T` (`42.3M`) = `57.04%`
   - `OverLoCK-T + DINOv3` (`66.7M`) = `56.65%–57.35%`（纠错终值 `80.0%–81.37%`）
   - **规律**：纠错终值与 Backbone 纯 RGB 强线性绑定（`57% → 81%`，`75% → 89%`，`86% → 94.6%`）；盲目放大主干无法破 `57%`。
2. **BONAI 1024 全量 1440 例像素尸检（基于 `P6`）**：
   - **Backbone RGB (`57.12%`, Prec `68.0%`, Rec `78.1%`)**：FP `20.42M`（占总误差 `62.7%`，远区 `>4px` 高达 `11.99M`），边界 `≤4px` 误差占 `47.5%`。
   - **`SHIFT` (`77.78%`)**：**`83.8%` 误差（未删旧位 `5.85M` + 未补新位 `5.94M`）是整栋偏移根本没搬动**；探针实测拿噪声 `rgb_prob` 做 `global_fft` 塌缩为常数 `~1.3px (g_gate=0.129)`。
   - **`MISSING` (`81.66%`) / `PARTIAL` (`83.84%`)**：未补回 FN 占 `65.7%–71.1%`；远区新建幻觉 FP 占 `28.2%–33.4%`；误删仅 `<1%`。
   - **`CLEAN` (`97.63%`)**：`86.6%` 损坏为误增 FP，其中 `76.3%`（`1.03M`）是在远离屋顶的空白处硬造新建筑。
   - **用户自创“两层软背景剥离”评估**：在 `P6` 组合中有效推高了纯 RGB (`+1.77pp`) 与真错误修复召回 (`+22.1%`, `+4.20M` 像素)，但缺少单模块独立消融；且剥离出的空白高响应区若无本图范例核验，会放大 `CLEAN` 空白区误报，建议后续在 `Q` 系列中与 `Scene Target Bank` 配合做单开关对照验证。
3. **已同步精度线**：完整诊断与三大范式重构报告已写入 `纠错/交接/20261209_轻量化诊断与三大范式重构建议.md` 并发送给 `Paper Screening And Model Improvement`。

---

## 三、工作站 GPU 1 当前排队的两波实验（截至 2026-12-09 11:00）

### 第一波：原始基线 + 近几年纠错 SOTA 同口径对照（正在运行）
- **目录**：`/home/sxzx409/roof_correction/lightweight/bench_baselines_sota_3ds_20261209`
- **本地代码**：`纠错/代码/sota_bench/benchmark_3ds_baselines_sota.py`、`run_queue_baselines_sota_gpu1.sh`
- **主队列进程**：`PID 3189458`（主日志 `logs/queue_master.log`）
- **5 个同口径对照模型**（全部三库 `mild85`、下限 10 轮、早停耐心 5 轮、原生 `1024/512/1024` 审核，同时报 `direct 0.5` 与 `clean≥98%` 校准结果）：
  1. `raw_vmamba_t_3ds`（`33.60M`，最原始官方预训练 `VMamba-T` + 极简 UNet，0 自研模块）——**已开跑，ep1 耗时 361s**
  2. `raw_overlock_t_3ds`（`36.23M`，最原始官方预训练 `OverLoCK-T` + 极简 UNet，0 自研模块，运行在 `cug_overlock` 环境）
  3. `sota_crm_cvpr2022_3ds`（`8.56M`，CVPR 2022 轻量连续隐式坐标对齐 SOTA）
  4. `sota_cascadepsp_cvpr2020_3ds`（`42.01M`，CVPR 2020 ResNet-50 级联多尺度纠错 SOTA）
  5. `sota_segrefiner_neurips2023_3ds`（`66.74M`，NeurIPS 2023 官方 `DenoiseUNet` 6 步离散扩散 SOTA）

### 第二波：Light-V3 四大 `< 20M` 范式跃迁（自动接力守护）
- **目录**：`/home/sxzx409/roof_correction/lightweight/light_v3_paradigms_20261209`
- **本地代码**：`纠错/代码/light_v3_paradigms/models_v3.py`、`train_v3.py`、`test_light_v3.py`、`run_queue_v3_gpu1.sh`
- **接力进程**：`PID 3193655`（`WAIT_PID=3189458`，主日志 `logs/queue_v3_master.log`，第一波结束后先自动跑 4 模型 GPU 1 BF16 烟测再正式训练）
- **全部特性**：原生多尺寸分桶训练（BONAI `1024` + Inria `1024` + WHU `512`）、Clean 零编辑约束、3 动作分通道校准（`clean_min_calib=0.986`）、严格推理参数 `< 20.0M`：
  1. **`q1_raft_corr_align`（16.07M）**：RAFT 式 4D 图像边缘特征-轮廓相关体（s4 `±20px` + s8 `±32px`）+ 4 步 ConvGRU 迭代流场 + 推理期逐栋无损刚性搬移 + `s1/s2` 高分细节流（专杀 `shift` 83.8% 未搬动）
  2. **`q2_hires_geom3d_dual`（15.94M）**：`s1/s2` 原生高分双流 + `D=128` 宽 FPN + 显式 3D 屋顶/地基/侧立面/整图倾角几何一致性 + Stage-0（6 轮纯 RGB+3D 预热，专破 `57%` Backbone 死锁）
  3. **`q3_incontext_query_inst`（16.06M）**：Mask2Former 式实例 Query（逐栋完好锁 + 逐栋平移 + 邻域专属掩膜核）+ 本图 Scene Target Bank 跨注意力核验空白区新建（专杀空白区远区幻觉与缺角）
  4. **`q4_trinity_lite20m`（16.53M）**：三大范式 `< 20M` 融合体（`Q1` + `Q2` + `Q3` + Stage-0 预热）

---

## 四、新对话（`4neon`）下一轮接棒职责

1. **监控并汇总第一波结果**：读取 `bench_baselines_sota_3ds_20261209/runs/*/final_report.json`，检验原始 `VMamba-T` / `OverLoCK-T` 在同口径下能否达到 80%，并给出 `CRM / CascadePSP / SegRefiner` 三大 SOTA 的三库真实基准线；
2. **监控并深度剖析第二波 `Q1–Q4` 结果**：读取 `light_v3_paradigms_20261209/runs/*/final_report.json`，逐模式对比 `shift / partial / missing / clean / rgb_only` 相对原始基线、三大 SOTA 和 `P6` (`88.29%`) 的跃迁幅度；
3. **补做两层软背景剥离单开关消融（可选）**：在获胜的 `Q` 范式上验证加入“两层软背景剥离 + Scene Target Bank 过滤”的独立净收益；
4. **主导下一轮 `< 20M` 架构大迭代**：基于 `Q1–Q4` 和 SOTA 对比暴露的新瓶颈，继续设计真正的大改动（如矢量/顶点多边形对齐、迭代实例分割精修、跨尺度特征金字塔增强等），向超越 SOTA 与冲刺 95% 总 IoU 推进。

---

## 五、工作站常用环境与只读路径速查
- **标准 Python（VMamba / CRM / CascadePSP / SegRefiner / Light-V3）**：`/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python`
- **OverLoCK Python**：`/home/sxzx409/miniconda3/envs/cug_overlock/bin/python`
- **BONAI Cache**：`/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1`
- **WHU/Inria Manifest**：`/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/whu_inria_train_eval_manifest.json`
- **BONAI Public Phys3D Cache**：`/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205/phys3d_cache`
- **预训练权重**：`VMamba-T` `/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth`；`OverLoCK-T` `/home/sxzx409/roof_backbone2025_20261202/weights/overlock_t_in1k_224.pth`；`ResNet-50` `/home/sxzx409/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth`
- **C 编译器（Triton 必需）**：`export CC=/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc`
