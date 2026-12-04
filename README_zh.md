# `mtgeom` — 微管三维几何、完整性与解离动力学分析工具（v0.6.2）

[English](README.md) | [简体中文](README_zh.md)

**`mtgeom`** 是一套面向科研人员的微管（Microtubule）三维原丝几何与结构失稳分析工具集，同时提供 **Python 包**、**命令行工具（CLI）** 和 **UCSF ChimeraX 原生交互插件**。

工具同时兼容 **静态单帧结构**（`PDB`、`mmCIF`、`GRO`）与 **MD 分子动力学轨迹**（`DCD`、`XTC`），原生支持 **全原子（`CA`）** 与 **Martini 粗粒化（`BB`）** 体系，并针对 **完整 13 原丝微管** 与 **不完整微管**（缺整根原丝、原丝内部单体空洞、$<180^\circ$ 小弧片、参差末端）分别提供稳健算法。

---

## 核心特性（v0.6.2）

- **Stage 0 微管完整性体检与自动拓扑识别**：
  - 防短管 PCA $90^\circ$ 翻转的共识定轴与稳健拟圆（仅对 $<180^\circ$ 小弧片启用软半径护栏）；
  - 自动桥接原丝内部单体空洞、自动锁定 **`Seam`（A-lattice）** 与 **`B-lattice`** 界面、先天缺丝处标为 `open_boundary` 单独追踪开口宽度。
- **局部中轴平行移动标架（PTF）截面压扁率**：
  - 默认 `local_ptf` 模式沿微管光滑中轴线 $\mathbf{C}(s)$ 建立无扭转 Bishop 平行移动标架，严格在局部法平面切取横截面，**彻底消除整体香蕉弯曲导致的虚假压扁**（同时保留 `global_z` 快速对照模式）。
- **对侧原丝曲率矢量解耦**：
  - 通过 Huber 全环解耦 $\vec{\kappa}_i = \vec{\kappa}_{\text{shaft}} + \kappa_{\text{sym}}\hat{e}_{r,i} + \vec{\varepsilon}_i$，精确区分**整管弯曲**、**对称喇叭口外翻**与**单侧局部弯曲**。
- **全原子与粗粒化独立标定的原生接触保留率 $Q$**：
  - 采用 Best–Hummer–Eaton 连续平滑公式，默认配置 **`AA_CA = 0.80 nm`** 与 **`CG_BB = 1.10 nm`**；并行输出原始 $Q$、偏离量 $\Delta Q$ 及相对平衡态标准化指标 $Z_Q$，并附完整参数溯源。
- **严格的物理长度单位管理**：
  - 内部统一采用 `nm` / `deg` / `nm⁻¹`；`PDB`/`mmCIF` 默认 `Å`，`GRO`/`XTC` 默认 `nm`；**`DCD` 严禁静默猜测单位**，必须显式通过 `--traj-length-unit A|nm` 指定。
- **动态连接图 $G(t)=(V,E(t))$ 脱落识别**：
  - 严格区分**“界面局部开裂但仍附着在管壁上”**（`N_lattice_attached_abnormal`）与**“彻底脱离主体晶格”**（`N_detached`，并细分独立脱落单体、二聚体、寡聚体片段与可逆重连历史）。
- **时间自相关感知的动力学事件统计**：
  - 参考窗平稳性漂移检验 + 自相关时间 $\tau_{\text{corr}}$ 块平均 + 明确检验家族的 **BH-FDR（$q<0.05$）** 与保守 **BY** 校验 + 持续门控与起裂时间置信区间 `[t_onset_ci_low, t_onset_ci_high]`。
- **严格仅保留用户参考基线**：
  - 不内置任何个人模型或人工理想晶格基线；参考半径、参考界面间距与原生接触库均严格提取自用户 `--ref` 结构、轨迹参考帧/平衡窗或单帧纯几何自身（`self_structure_only`），附 11 项溯源元数据。
- **6 张出版级科研图 + UCSF ChimeraX 原生插件**：
  - 输出 `S1`、`S2`、`T1`、`T2`、`T3`、`C1`（300 DPI `PNG` + 可编辑矢量 `PDF`，`Seam` 固定置顶于 12 点钟 / 第 1 行）；
  - ChimeraX 侧边栏插件支持一键分析、4 图层独立勾选与 **轨迹播放实时联动**。

---

## 安装指南

### 方式一：UCSF ChimeraX 插件（适合图形化交互与 3D 叠画）
普通用户**无需安装 Python 或额外依赖**：
1. 在 [GitHub Releases](https://github.com/LAOYU-OF/mtgeom/releases) 下载单文件安装包 `chimerax_mtgeom-0.6.2-py3-none-any.whl`；
2. 打开 UCSF ChimeraX（1.6+ / 1.10），直接将 `.whl` 文件**拖进 ChimeraX 窗口**，或在底部命令行输入：
   ```text
   toolshed install "你的路径/chimerax_mtgeom-0.6.2-py3-none-any.whl"
   ```
3. 重启后点击顶部菜单 **`Tools → Structure Analysis → mtgeom`**，或在命令行输入 `mtgeom analyze #1`。

详细图文教程见 [`docs/CHIMERAX_GUIDE.md`](docs/CHIMERAX_GUIDE.md)。

### 方式二：Python 包与命令行工具（适合批量轨迹分析与论文出图）
需要 Python `>= 3.10`，仅依赖 `numpy`、`scipy`、`matplotlib`（纯 Python 原生读取 `PDB`/`mmCIF`/`GRO`/`DCD`；如需 `XTC`/`TRR` 可选装 `mdtraj` 或 `MDAnalysis`）：

```bash
git clone https://github.com/LAOYU-OF/mtgeom.git
cd mtgeom
pip install -e .
```

运行内置的 7 项 v6.1 合成基准验收测试以确认环境正常：
```bash
pytest -v tests/test_v61_acceptance.py
```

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
    --ref-window 0:5 \
    --stride 5 \
    --selection core \
    --slice-mode local_ptf \
    --out results_traj \
    --plots \
    --chimerax
```

---

## 完整文档导航

- [**完整使用教程 (`docs/TUTORIAL.md`)**](docs/TUTORIAL.md)：覆盖 6 大典型场景、全部 CLI 参数、输出文件字段详解、6 张科研图读图指南及常见问题解答。
- [**UCSF ChimeraX 插件使用手册 (`docs/CHIMERAX_GUIDE.md`)**](docs/CHIMERAX_GUIDE.md)：插件安装、侧边栏面板逐项说明、轨迹实时联动、命令行参数及开发者打包指南。
- [**算法数学定义与参数溯源 (`docs/METRICS_AND_THEORY.md`)**](docs/METRICS_AND_THEORY.md)：Stage 0、A–E 指标、PTF 截面、对侧曲率解耦、AA/CG 独立 $Q$、动态连接图、BH-FDR/BY 统计及 T1/T2/T3 参数文献来源。

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
