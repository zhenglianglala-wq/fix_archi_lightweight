# fix_archi_lightweight

轻量化屋顶标注纠错（`< 20M` 参数、零蒸馏/零教师、原生 `1024×1024` / `512×512` 多尺寸）历代实验、代码、日志与结果溯源仓库。

## 目录结构

- `docs/`：全周期迭代台账与溯源档案
  - [LIGHTWEIGHT_ITERATION_ARCHIVE_20261230.md](docs/LIGHTWEIGHT_ITERATION_ARCHIVE_20261230.md)：历代轻量化方法尝试、SOTA 对照与 2026-12-30 权重清理溯源
  - [LIGHTWEIGHT_MASTER_RECORD_20261209.md](docs/LIGHTWEIGHT_MASTER_RECORD_20261209.md)：轻量化锁定协议、像素级误差尸检与范式演进总账
- `workstation_lightweight/`：工作站 `sxzx` (`/home/sxzx409/roof_correction/lightweight`) 全部实验系列的代码、配置、训练日志与 `final_report.json` / `history.jsonl`（已排除模型权重、数据集与缓存）
- `local_code/`：本地保存的轻量化纠错、Light-V3 与 SOTA 对照代码
- `local_notes/`：本地分析总结与交接文档（`纠错/分析`、`纠错/交接`）

## 核心进展速览（BONAI 1024 `mild85`，初始 IoU `75.29%`）

| 模型 / 系列 | 参数量 | BONAI 1024 IoU | `clean` IoU | `2px BF1` | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `sota_crm_cvpr2022_3ds` | 8.56M | 83.56% | 98.97% | 79.12% | SOTA 对照 |
| `sota_cascadepsp_cvpr2020_3ds` | 42.01M | 84.76% | 98.96% | 80.26% | SOTA 对照 |
| `x1_early_cascade_crm_hrnet18` | 11.61M | 84.29% | **99.35%** | 80.05% | 早融合级联 |
| **`x3_flow_morph_cascade_hrnet18`** | **11.84M** | **85.38%** | 98.83% | 80.87% | 三库均值 **89.37%** |
| **`m1_rigid_sofa_posneg_cascade`** | **12.17M** | **85.46%** | 98.74% | **81.08%** | 纯 BONAI 1024 新高 |
