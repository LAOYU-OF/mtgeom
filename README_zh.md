# `mtgeom` — 微管三维几何、完整性与界面损失率分析工具（v0.6.5）

[English](README.md) | [简体中文](README_zh.md)

> **版本与维护说明（v0.6.5）：** 当前阶段专注于 **UCSF ChimeraX 插件（`ChimeraX-mtgeom`）** 的修复与完善；**独立 Python 包与命令行端暂缓更新，Python 安装包（`.whl`）下载已暂时关闭**（已从 GitHub Releases 下架）。请使用下方自包含的 ChimeraX 插件安装包。

**`mtgeom`** 是一套面向科研人员的微管（Microtubule）三维原丝几何、界面损失率（ILR）与结构失稳分析工具，当前以 **UCSF ChimeraX 原生交互插件** 形式维护发布。

工具同时兼容 **静态单帧结构**（`PDB`、`mmCIF`、`GRO`）与 **MD 分子动力学轨迹**（`DCD`、`XTC`），原生支持 **全原子（`CA`）** 与 **Martini 粗粒化（`BB`）** 体系，并针对 **完整 13 原丝微管** 与 **不完整微管**（缺整根原丝、截断原丝、原丝内部单体空洞、$<180^\circ$ 小弧片、参差末端）分别提供稳健算法。

---

## 核心特性（v0.6.5）

- **Stage 0 微管完整性体检与规范拓扑识别**：
  - 防短管 PCA $90^\circ$ 翻转的共识定轴与稳健拟圆（仅对 $<180^\circ$ 小弧片启用软半径护栏）；
  - 严格锁定规范左手 $13_3$ 环向顺序与 **`Seam`（`PF13-PF01`）**，自动保留缺失原丝槽位编号（`missing_pf_ids`）、识别**截断原丝（`truncated_protofilaments`）**并桥接原丝内部单体空洞；先天缺丝处标为 `open_boundary` 单独追踪开口宽度。
- **新生跨缺口闭合引擎（De Novo Cross-Gap Closure）**：
  - 自动识别缺丝/截断缺口两侧原丝，基于参考态原生横向接触线密度 $\rho_{\text{native,ref}}$ 计算高斯核平滑的新生闭合度 $C_{\text{new}}(z) = \rho_{\text{new}}(z)/\rho_{\text{native,ref}}$、轨迹峰值 $C_{\text{new}}(t)$ 及跨缺口最小宽度 $W_{\text{open}}$（`min_gap_d_perp_nm`）。
- **局部中轴平行移动标架（PTF）截面压扁率**：
  - 默认 `local_ptf` 模式沿微管光滑中轴线 $\mathbf{C}(s)$ 建立无扭转 Bishop 平行移动标架，严格在局部法平面切取横截面，**彻底消除整体香蕉弯曲导致的虚假压扁**（同时保留 `global_z` 快速对照模式）。
- **对侧原丝曲率矢量解耦**：
  - 通过 Huber 全环解耦 $\vec{\kappa}_i = \vec{\kappa}_{\text{shaft}} + \kappa_{\text{sym}}\hat{e}_{r,i} + \vec{\varepsilon}_i$，精确区分**整管弯曲**、**对称喇叭口外翻**与**单侧局部弯曲**。
- **全原子与粗粒化独立标定的接触 $Q$ 与双物理分离阈值**：
  - 采用 Best–Hummer–Eaton 连续平滑 $Q(t)$，默认配置 **`AA_CA = 0.80 nm`**（横向分离 $\Delta d_\perp \ge 1.00\text{ nm}$）与 **`CG_BB = 1.10 nm`**（横向分离 $\Delta d_\perp \ge 1.10\text{ nm}$），横向分离接触阈值默认为 **`Q_lat < 0.10`**（原生接触丢失 $>90\%$；纵向二聚体间 `Q_long < 0.30`），并行输出原始 $Q$、$\Delta Q$ 与标准化 $Z_Q$。
- **严格的物理长度单位管理**：
  - 内部统一采用 `nm` / `deg` / `nm⁻¹`；`PDB`/`mmCIF` 默认 `Å`，`GRO`/`XTC` 默认 `nm`；**`DCD` 严禁静默猜测单位**，必须显式通过 `--traj-length-unit A|nm` 指定。
- **动态连接图 $G(t)=(V,E(t))$ 脱落识别**：
  - 严格区分**“界面局部开裂但仍附着在管壁上”**（`N_lattice_attached_abnormal`）与**“彻底脱离主体晶格”**（`N_detached`，并细分独立脱落单体、二聚体、寡聚体片段与可逆重连历史）。
- **物理持久门控与可选参考窗统计检验**：
  - 默认 `ref_window=None` 采用**纯物理双阈值 + $\ge 1.0\text{ ns}$ 持久门控**，避免将位置限制平衡期（NVT/NPT）误作无约束热涨落基线导致方差偏低；若显式提供无约束平衡参考窗 `--ref-window START:END`，则自动启用平稳性漂移检验、$\tau_{\text{corr}}$ 块平均、**BH-FDR（$q<0.05$）** / **BY** 检验及起裂置信区间。
- **严格仅保留用户参考基线**：
  - 不内置任何个人模型或人工理想晶格基线；参考半径、参考界面间距与原生接触库均严格提取自用户 `--ref` 结构、轨迹参考帧/平衡窗或单帧纯几何自身（`self_structure_only`），附 11 项溯源元数据。
- **界面损失率（ILR）与 5 张中英文双语科研图 + UCSF ChimeraX 原生插件**：
  - 基于 Martini 核心 BB+SC（α 1–436、β 1–427）相对首帧/参考态计算环向界面损失率 `ILR(t) = (1 - T(t)/T(0)) × 100%`（**方案 A**：`T = T_native + T_gap`，同时纳入缺丝/截断缺口两侧原丝对的新闭合接触并排除无关对侧碰撞，完整 13 原丝体系与仅原生缝 100% 等价；`timeseries.csv` 新增 `T_gap_nm_inv3`）；已完整接入 ChimeraX 实时分析、双静态对比、侧边栏摘要卡片与 Interfaces 表，并移除面板与日志中的 `RMSD_ref` 展示；
  - 五图版输出 S1 局部界面损失率与径向倾角、S2 轴向 Q 分布、T1 整管四行原始轨迹（首行整合 ILR 与同步右侧 `T` 双轴，无 RMSD）、T2 逐缝 `RdBu_r` 界面损失率热图（0% 居中，红=损失/蓝=增强）和 T3 正端外翻角与径向位移。详见[界面损失率定义](docs/CONTACT_RETENTION.md)与[完整技术文档（目的、功能、算法与出图）](docs/SOFTWARE_ARCHITECTURE_ZH.md)；
  - ChimeraX 侧边栏插件支持一键分析、5 图层独立勾选（含原丝 PF 标签）、Seam 对齐确定性相机视角与 **轨迹播放实时联动**。

---

## 安装指南

### UCSF ChimeraX 插件（当前唯一维护与下载入口）
普通用户**无需安装 Python 或额外依赖**：
1. 在 [GitHub Releases](https://github.com/LAOYU-OF/mtgeom/releases) 下载单文件安装包 `chimerax_mtgeom-0.6.5-py3-none-any.whl`；
2. 打开 UCSF ChimeraX（1.6+ / 1.10），直接将 `.whl` 文件**拖进 ChimeraX 窗口**，或在底部命令行输入：
   ```text
   toolshed install "你的路径/chimerax_mtgeom-0.6.5-py3-none-any.whl" reinstall true
   ```
3. 重启后点击顶部菜单 **`Tools → Structure Analysis → mtgeom`**，或在命令行输入 `mtgeom analyze #1`。

详细图文教程见 [`docs/CHIMERAX_GUIDE.md`](docs/CHIMERAX_GUIDE.md)。

### 独立 Python 包与命令行工具（暂缓更新 · 下载已暂时关闭）
当前项目集中精力完善 **UCSF ChimeraX 插件**，独立 Python 包与 CLI 端暂缓维护，GitHub Releases 中的 Python 安装包下载已暂时关闭，后续视计划再行恢复。

---

## 快速上手

### 1. 一键运行零外部数据的合成演示
```bash
python examples/run_synthetic_demo.py
```
脚本会自动生成一段 13 原丝微管在 `PF07-PF08` 开裂的合成轨迹，完整输出 CSV/JSON 数据表、科研图（S1/S2/T1/T2/T3）和 ChimeraX 3D 叠画文件到 `demo_output/analysis/`。

### 2. 命令行常用示例

**分析单个静态结构（纯几何模式）：**
```bash
mtgeom analyze structure.pdb --selection core --out results_static --plots --chimerax
```

**末帧结构 vs 初始参考结构（`--ref`）：**
```bash
mtgeom analyze final.pdb --ref initial.pdb --selection core --out results_vs_ref --plots --chimerax
```

**分析 MD 轨迹（`DCD` 必须显式指定 `--traj-length-unit`）：**
```bash
mtgeom analyze continuous_view.pdb \
    --traj continuous_view.dcd \
    --traj-length-unit A \
    --timeline continuous_timeline.tsv \
    --stride 5 \
    --selection core \
    --slice-mode local_ptf \
    --out results_traj \
    --plots \
    --chimerax
    # 可选：仅当轨迹包含无位置限制的平衡基线段时再传入 `--ref-window START:END`
    # （切勿将带位置限制的 NVT/NPT 阶段作为参考窗）
```

---

## 完整文档导航

- [**完整使用教程 (`docs/TUTORIAL.md`)**](docs/TUTORIAL.md)：覆盖 4 大典型场景、全部 CLI 参数、输出文件字段详解、5 张科研图读图指南及常见问题解答。
- [**UCSF ChimeraX 插件使用手册 (`docs/CHIMERAX_GUIDE.md`)**](docs/CHIMERAX_GUIDE.md)：插件安装、侧边栏面板逐项说明、轨迹实时联动、命令行参数及开发者打包指南。
- [**算法数学定义与参数溯源 (`docs/METRICS_AND_THEORY.md`)**](docs/METRICS_AND_THEORY.md)：Stage 0、A–E 指标、PTF 截面、对侧曲率解耦、AA/CG 独立 $Q$、动态连接图、BH-FDR/BY 统计及 T1/T2/T3 参数文献来源。

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
