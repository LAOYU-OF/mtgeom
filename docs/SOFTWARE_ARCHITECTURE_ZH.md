# `mtgeom` v0.6.5 完整技术文档：目的、功能、算法实现与出图能力

> **适用版本**：`v0.6.5`（UCSF ChimeraX 原生插件版，`ChimeraX-mtgeom`）
> **阅读门槛**：面向结构生物学/分子动力学科研人员，**不要求深厚数学背景**。第 3 章每个公式前都有直观物理图像，公式后都附逐个符号的大白话解释与数值小例子。
> **相关文档**：[中文 README](../README_zh.md) · [ChimeraX 使用指南](CHIMERAX_GUIDE.md) · [界面损失率定义（ILR）](CONTACT_RETENTION.md) · [英文数学定义与参数溯源](METRICS_AND_THEORY.md)

---

## 第 1 章：软件目的、定位与核心设计原则

### 1.1 软件的最初目的与核心定位

`mtgeom` 最初的设计目的非常直接：**为了在分子动力学（MD）模拟轨迹或静态结构中，更直观、定量地观察微管（Microtubule, MT）的几何特征与崩解趋势**。具体围绕三件事展开：

1. **看清微管三维几何特征的演变**：整管是否弯曲、横截面是否压扁、各根原丝（protofilament, PF）是否扭转或正端外翻、缺陷微管的缺口是否扩张或闭合。
2. **量化横向界面的崩解趋势**：以生产首帧或参考态为基准，连续追踪整管和每一条相邻原丝缝隙（含异型接缝 `Seam`）的**界面损失率（ILR）**与横向接触保持率（`Q_lat`），判断失稳何时开始、从哪条缝开始、如何演变。
3. **打通“三维可视化”与“定量出图”**：在 UCSF ChimeraX 里一边拖动轨迹看三维结构，一边实时叠加原丝曲线、编号标签和开裂界面，并一键导出可直接用于组会汇报和论文的五张科研图与结构化数据表。

### 1.2 版本定位（v0.6.5）

自 `v0.6.5` 起，`mtgeom` 专注于以 **UCSF ChimeraX 原生交互插件（`ChimeraX-mtgeom`）** 的形式维护与分发：
- 纯 Python、**单文件自包含打包**（内置全部核心算法模块 `_mtgeom`），普通用户无需另行安装 Python 环境或任何第三方库，拖进 ChimeraX 窗口或运行一条 `toolshed install` 命令即可使用。
- 独立 Python 包与命令行端维护及 GitHub `.whl` 下载当前暂缓/关闭；仓库内保留 `src/mtgeom/` 源码并与 `chimerax_bundle/src/_mtgeom/` 保持字节级一致。

> **关于纵向接触的说明**：当前版本的科学分析核心**聚焦于相邻原丝间的横向界面**（界面损失率 `ILR`、横向接触率 `Q_lat`、横向间距与跨缺口闭合）。全部五张科研图、ChimeraX 界面摘要卡片、数据表与日志均**不再展示纵向接触**。底层代码仅在后台保留了二聚体间纵向接触率 `Q_long` 用于动态连通图判断“彻底脱落”及写入原始事件文件（详见第 3.3 Group E 与第 3.5 节）。

### 1.3 四大底线设计原则

| 设计原则 | 大白话含义与工程保障 |
|---|---|
| **1. 不内置参考构象基线（User-Reference-Only）** | 软件**不会**偷偷套用某个私人结构或“教科书理想微管”的尺寸。像参考半径 $R_0$、参考横向间距 $d_{\perp,0}$、参考接触密度 $\rho_{\text{native,ref}}$ 以及界面损失率的起点基准 $T(0), S_e(0), L(0)$，**全部**实时从你传入的参考结构（`external_user_ref`）、轨迹首帧/参考窗（`trajectory_ref_frame`）或单帧自身（`self_structure_only`）中提取，并附 11 字段溯源信息（不知道的填 `"unknown"`）。**注意区分**：软件**确实内置了一组公开可追溯的先验物理/力场/算法参数**（如 Martini 3 界面损失率的 $a=0.46\text{ nm}, b=1.10\text{ nm}, p=4$ 与核心残基范围、拓扑窗口、AA/CG 阈值等），完整清单见第 3.4 与 3.6 节。 |
| **2. 严格物理长度单位管理（`units.py`）** | 程序内部一律换算成 **`nm`（距离）/ `deg`（角度）/ `nm⁻¹`（曲率）**。`PDB` / `mmCIF` 默认按 `Å`（乘 `0.1`），`GRO` / `XTC` 默认按 `nm`（乘 `1.0`）；**`DCD` 禁止静默猜测单位**，未显式声明或无元数据校验时直接报错 `UnitAmbiguityError`。 |
| **3. AA / CG 双分辨率独立标定** | 全原子（`AA_CA`）与 Martini 粗粒化（`CG_BB` / `BB+SC`）使用各自独立的接触截断和横向分离阈值，绝不混用。 |
| **4. 无侵入式宿主集成** | 在 ChimeraX 里画图一律使用后台离屏画布（`Figure` + `FigureCanvasAgg`）与临时样式作用域（`rc_context`），**不会**劫持 ChimeraX 的 `qtagg` 界面后端，也不会污染全局 `plt.rcParams`。 |

---

## 第 2 章：软件功能总览与系统架构

### 2.1 全链路数据流架构

```mermaid
flowchart TD
    IN["输入结构与轨迹<br/>PDB / mmCIF / GRO + DCD / XTC"] --> IO["1. 读取与单位校验<br/>io_readers.py · units.py<br/>转nm · 识别AA/CG · 切分单体与核心珠"]
    IO --> S0["2. Stage 0 拓扑重建<br/>topology.py<br/>防翻定轴 · 定极性 · 拟圆 · 桥接空洞<br/>左手13_3编号 · 锁定Seam · 检出缺丝/截断"]
    S0 --> BL["3. 建立参考基线<br/>baselines.py<br/>从用户参考态提取R0/间距/接触档案"]
    BL --> FRAME["4. 逐帧定量计算"]
    FRAME --> G["geometry.py · curves.py<br/>倾角 · 3D惩罚B样条 · 横向间距<br/>PTF无假扁压截面 · 横向Q_lat · 跨缺口闭合"]
    FRAME --> R["retention.py<br/>Martini BB+SC 横向界面损失率 ILR<br/>整管/逐缝/局部 + 周期盒最小镜像"]
    G --> GR["graph.py<br/>动态连通图（后台区分附着异常与彻底脱落）"]
    G --> EV["events.py<br/>横向界面分离事件检测（可选参考窗+FDR）"]
    R --> PIPE["5. pipeline.py 汇总导出"]
    GR --> PIPE
    EV --> PIPE
    PIPE --> DATA["三层数据表<br/>JSON / CSV"]
    PIPE --> PLOT["五张期刊级图（中英文）<br/>plotting.py: S1 · S2 · T1 · T2 · T3"]
    PIPE --> CX["ChimeraX 实时联动与3D导出<br/>cmd.py · tool.py · chimerax_export.py"]
```

### 2.2 源码模块职责清单

#### 核心算法包（`src/mtgeom/`，与 `chimerax_bundle/src/_mtgeom/` 字节镜像同步）

| 模块 | 职责（一句话读懂） |
|---|---|
| `units.py` | 识别文件格式并安全换算为 `nm`，对单位不明的 `DCD` 直接报错拦下 |
| `io_readers.py` | 读取静态结构（`PDB`/`mmCIF`/`GRO`）和轨迹（`DCD`/`XTC`），切分 $\alpha$/$\beta$ 单体，读取正交周期盒并筛选核心珠 |
| `topology.py` | Stage 0 微管“建档体检”：定主轴、定正负端、拟圆、桥接空洞、统一编号、锁 `Seam`、标记缺丝与截断 |
| `baselines.py` | 保存用户参考基线（11 字段溯源）以及 `AA_CA` / `CG_BB` 两套独立接触与分离阈值 |
| `curves.py` | 去掉相邻 $\alpha/\beta$ 的锯齿摆动，把每根原丝拟合成一条光滑的 3D 惩罚三次 B 样条曲线 |
| `geometry.py` | 逐帧核心几何与接触引擎（原丝倾角、横向间距、PTF 防弯压扁截面、横向 `Q_lat`、曲率解耦、跨缺口闭合 `C_new`） |
| `retention.py` | 计算 Martini 核心 `BB+SC` 横向连接强度（$S_e, T$）与界面损失率（`ILR` / `ILR_e` / `local_ILR`） |
| `graph.py` | 构建单体连通图，区分“裂开但仍连在管壁上”与“彻底掉出主体”的碎片并追踪寿命 |
| `events.py` | 检测持续时间够长的分离事件（默认纯物理门控；可选参考窗做自相关与多重检验校正） |
| `pipeline.py` | 总调度器：串联全部计算并写出三层 JSON/CSV 文件、五张图和 ChimeraX 脚本 |
| `plotting.py` | 绘制 `S1`–`T3` 五张期刊级中英文双语图（`PNG` + 矢量 `PDF`/`SVG`），与宿主界面彻底隔离 |
| `chimerax_export.py` | 生成离线可复现的 ChimeraX `.bild` 三维图层、`visualize.cxc` 脚本与 `overlay_frame.dcd` |
| `cli.py` | 底层命令行入口（独立 Python 分发当前暂缓，源码保留） |
| `synthetic.py` | 生成理想/微扰 13 原丝合成微管，用于自动化测试 |
| `__init__.py` | 版本号声明（`0.6.5`） |

#### UCSF ChimeraX 原生插件层（`chimerax_bundle/src/`）

| 模块 | 职责（一句话读懂） |
|---|---|
| `__init__.py` | 向 ChimeraX 注册命令（`mtgeom analyze`、`mtgeom export`）与侧边栏工具 `mtgeom` |
| `cmd.py` | 把 ChimeraX 打开的模型安全转换成内部数据结构（处理 NumPy `coordset_ids`、`cpp_pointer` 残基唯一键、单帧哨兵值 `4294967295` 与 `<100` 珠短链），管理 `_REF_CACHE` 弱引用缓存并将异常转为 `UserError` |
| `tool.py` | Qt 交互侧边栏界面：下拉选择、实时轨迹同步播放、摘要卡片、结果表高亮、确定性相机视角、可取消的导出弹窗 |

### 2.3 UCSF ChimeraX 插件交互功能

打开方式：**`Tools → Structure Analysis → mtgeom`**

1. **控制面板（`mtgeom Controls`）**
   - **`Target MT`（含 `Refresh`）**：自动列出当前打开的所有 `AtomicStructure` 模型。
   - **`Reference`**：
     - `Auto (Frame 1 if traj / Self)`：多帧轨迹自动拿**第 1 帧**做基准（实时算出 `Q_lat`、`Max Δd`、`ILR` 和红色裂口）；单帧静态模型则只做纯几何分析（`self_structure_only`）。
     - 手动选择另一个打开的模型（如 `#2`）：比较两份静态结构并计算相对参考态的 `ILR` 与 `Q_lat`。
   - **`Slice`**：`local_ptf`（默认，跟着弯管中心线垂直切片，不会把弯管误判成压扁）或 `global_z`（直管快速模式）。
   - **`Atoms`**：GUI 默认 `core`（几何核心 $\alpha$ `1–430` / $\beta$ `1–426`，去掉柔性尾巴 CTT），可选 `full`（全部主链珠）；`mtgeom analyze` / `export` 命令行默认 `full`（底层 `io_readers.py` 另支持 `auto_trim_ctt` 自动裁剪）。
   - **`Q Cutoff`**：分别调节 `CG_BB`（默认 `1.10 nm`）与 `AA_CA`（默认 `0.80 nm`）接触截断距离。
   - **`Live Trajectory Sync`**：勾选后绑定 ChimeraX 的 `'active_coordset changed'` 事件并复用首帧缓存，拖动时间轴或播放轨迹时三维图层和表格实时跟着动。
   - **`Export Full Trajectory (CSV + Plots)...`**：弹出导出窗口，自动推荐抽样步长、自动探测时间轴文件（`continuous_timeline.tsv` / `frame_times.csv` / `timeline.tsv`），支持中英文（`en`/`zh`）、`pdf`/`svg`、可选平衡参考窗与中途取消导出。

2. **摘要卡片与数据表**
   - **摘要卡片**：拓扑分类、单体/原丝数、`Seam` 编号、半径 $R$（及参考 $R_0$）、最大压扁 $e_{\max}$、最大轴比 $\eta_{\max}$、弯曲半径 $R_{\text{bend}}$、$\bar{Q}_{\text{lat}}$、横向分离比例 $F_{\text{lat,sep}}$、整管 **`ILR`**，以及脱落数 `N_det` 与附着异常数 `abn`（不显示 `RMSD_ref`）。
   - **`Protofilaments` 表**：每根原丝的单体数、平均径向倾角 $\theta_{\text{rad}}$、正端外翻角 $\theta_{\text{tip}}$ 与直线拟合残差 `RMSE`。
   - **`Interfaces (Seam top)` 表**：金星 `★ Seam` 置顶，展示逐缝 **`ILR (%)`**、`Max Δd (nm)`、`Min Q` 与彩色状态（`WARNING` 琥珀 / `SEPARATED` 红 / `OPEN` 灰）。

3. **三个固定视角按钮**
   - `End-on Ring`：沿着管轴往里看，把 `★ Seam` 锁在正上方 12 点钟位置。
   - `Side / Seam`：正对 `★ Seam` 侧面观察，正端朝上。
   - `Reset View`：一键恢复全局视角。

4. **命令行指令**
   ```text
   mtgeom analyze #1 [ref #2] [sliceMode local_ptf|global_z] [selection core|full] [cgCutoff 1.1] [aaCutoff 0.8] [render true|false]
   mtgeom export  #1 outDir "/path/to/out" [stride 1] [refWindow START:END] [dtNs 0.1] [timeline "/path/timeline.tsv"] [lang en|zh] [vector pdf|svg]
   ```

### 2.4 三层结构化数据输出

| 层级 | 文件名 | 里面存什么 |
|---|---|---|
| **Layer 1（摘要与事件）** | `summary.json` | 末态/峰值摘要卡片、参考窗诊断、`event_testing_provenance`、检测事件与警告汇总 |
| | `integrity_report.json` | Stage 0 完整性报告（拓扑类型、原丝数、`Seam` 编号、缺失原丝槽位、截断原丝、内部空洞） |
| | `events.csv` | 分离事件清单（起裂时间 `t_onset_ns`、置信区间、持续时间、峰值偏离、最小 $Q$、回弹/邻域传播标记、$p$/$q_{\text{BH}}$/$q_{\text{BY}}$） |
| **Layer 2（整管时间序列）** | `timeseries.csv` | 每帧一行整管指标：`ILR_pct`、`T_nm_inv3`、`kappa_shaft_mag_nm_inv`、`kappa_sym_nm_inv`、`bend_radius_nm`、`e_memet_max/mean`、`eta_max/mean`、`theta_tip_max/mean_deg`、`Q_lat_mean`、`Z_Q_lat_mean`、`F_lat_sep`、`C_new_max`、`N_detached` 及其分类计数 |
| **Layer 3（逐实体明细）** | `per_pf.csv` | 每帧每根原丝：柱面倾角 `theta_total/rad/tan_deg`、正端外翻 `theta_tip_deg`（另存 `chord`/`tan`）、正端半径 `radius_plus_end_nm`、切向位移 `delta_s_phi_plus_nm`、样条曲率 `kappa_mean/max_nm_inv`、`curve_fit_rmse_nm`、`curve_edf`、`curve_kink_warning` |
| | `per_interface.csv` | 每帧每对横向邻居：`interface_id`、`kind`、`lattice_kind`、`S_e_nm_inv3`、`ILR_pct`（注意：同一条缝的多行重复同一个缝级值，手动汇总时每缝每帧只取一次）、`local_ILR_pct`、`d_perp/3d/phi/r_nm`、`delta_d_perp_nm`、`Q_lat`、`Q_lat_hard`、`delta_Q_lat`、`Z_Q_lat`、`state`、`alpha_ij_plus/max_deg` |
| | `per_slice.csv` | 每帧每个截面：`s_nm`、`z_nm`、覆盖角、长短半轴 `a_nm`/`b_nm`、`e_memet`、`eta`、`flattening`、`shape_note`、截面中心与切向 |
| | `graph_components.csv` | 每帧脱离主晶格的碎片记录（类型、大小、是否持续脱落、包含的单体编号） |

---

## 第 3 章：核心算法与数学实现（自洽详解）

### 3.0 阅读前必读：数学符号与四个常用工具速查

如果你平时很少看公式，先花 1 分钟扫一眼下面两张表，后面的公式基本就能顺畅读懂：

#### 表 A：全文数学符号速查表

| 符号 | 怎么读 / 是什么 | 直观含义（大白话） |
|---|---|---|
| $\mathbf{r}, \mathbf{c}, \mathbf{C}(s)$ | 粗体字母 | **三维坐标点或箭头**（包含 $x, y, z$ 三个数），例如单个珠子的位置或单体质心。 |
| $\hat{a}, \hat{v}, \hat{e}_z, \hat{e}_r, \hat{e}_\phi$ | 头上戴“小帽”的字母 | **单位方向向量**（长度固定为 `1`，只管指方向，不管长短）。 |
| $\|\mathbf{v}\|$ | 双竖线 | **向量的长度**，即 $\sqrt{v_x^2 + v_y^2 + v_z^2}$；若是 $\|\mathbf{p} - \mathbf{q}\|$ 就是两点之间的三维直线距离。 |
| $\mathbf{u}\cdot\mathbf{v}$ | 点积（内积） | 两个方向的**对齐程度**：同向为正，垂直为 `0`，反向为负。若 $\hat{a}$ 是单位方向，则 $\mathbf{v}\cdot\hat{a}$ 就是**箭头 $\mathbf{v}$ 投影在 $\hat{a}$ 方向上的长度**。 |
| $\sum$ | 求和号 | 把后面列出的一串数**全部加起来**。 |
| $\int_a^b (\cdots)\,\mathrm{d}d$ | 定积分 | 求和的“连续版”：把阈值 $d$ 从 $a$ 连续扫到 $b$，把曲线下面的**面积**加起来。 |
| $\mathbb{I}(\text{条件})$ | 示性函数（开关） | 括号里的条件**成立就取 `1`，不成立就取 `0`**。 |
| $\exp(x)$ | 指数函数 $e^x$ | $e \approx 2.718$；$x=0$ 时 $\exp(0)=1$，$x$ 越大增长越快，$x$ 为大负数时迅速趋近 `0`。 |
| $\operatorname{atan2}(y, x)$ | 带象限反正切 | 根据横纵分量 $(x, y)$ 算出带正负号的夹角（范围 $-180^\circ$ 到 $+180^\circ$），不会弄混方向。 |
| `RMSE` | 均方根误差 | 可以直接理解为**“拟合线/圆和真实数据点之间的平均偏离距离”**（越小越贴合，单位 `nm`）。 |
| 均值 / 中位数 | 统计代表值 | **均值**易被极端值拉偏；**中位数**取排在最中间的那个数，抗极端异常值能力强。 |

#### 表 B：软件里反复用到的四个算法工具

| 工具名称 | 一句话懂原理 | 在 `mtgeom` 里用来干什么 |
|---|---|---|
| **Huber 稳健拟合** | 偏差小时按常规“误差平方”算，偏差特别大时改成“线性增长”。 | 防止一两颗跑飞的异常单体把整管主轴、圆心或曲率“拽偏”。 |
| **Sigmoid 平滑开关** | 形如 $\dfrac{1}{1+\exp[\text{斜率}\times(r - r_{\text{cut}})]}$ 的“S 形柔和开关”。距离远小于截断时≈`1`，刚好在截断处=`0.5`，远大于截断时≈`0`。 | 把“小于截断算接触、大于算断开”的生硬悬崖变成柔和斜坡，防止热振动在边界反复跳变。 |
| **高斯核平滑** | 把每个离散接触点当成一小座“钟形小山包”（宽度由 $\sigma_z$ 控制），全部叠起来就得到平滑曲线。 | 沿管轴方向画出连续的接触分布图（如 S2 的 `Q_lat(z)` 与跨缺口闭合密度 `C_new(z)`）。 |
| **最小镜像（PBC）+ `cKDTree`** | 在模拟周期盒子里自动判断“直接量近，还是穿过盒子墙从对面量更近”；`cKDTree` 是把三维点按空间分区放进树形索引里，只查附近邻居，避免暴力两两算距离。 | 在 Martini 轨迹中快速、准确地计算跨周期边界的珠对距离。 |

---

### 3.1 输入解析、亚型识别与残基分组（`io_readers.py`、`units.py`、`cmd.py`）

**为什么要把这一步做仔细？** 真实 MD 导出文件五花八门：有的缺链号、有的多条原丝复用同一个链号 `A` 和残基号 `1–436`、有的夹杂额外短链或配体。如果直接按“链号+残基号”硬拼，就会把不同原丝的侧链珠合并到一起，算出的接触量全错。

- **分辨率与珠类型**：自动识别全原子（`CA` 骨架原子）或 Martini 粗粒化（`BB` 骨架珠 + `SC*` 侧链珠）。
- **核心残基边界（排除柔性尾巴 CTT）**：
  - **几何主链核心**（`selection_mode="core"`）：$\alpha$-微管蛋白取残基 `1–430`，$\beta$-微管蛋白取残基 `1–426`；
  - **界面损失率 `ILR` 核心**：Martini 核心 `BB+SC`，$\alpha$ 取残基 **`1–436`**，$\beta$ 取残基 **`1–427`**（排除 CTT、水与离子）。
- **ChimeraX 宿主模型的三道防错保护**：
  1. 优先用 ChimeraX 底层残基指针 `Residue.cpp_pointer` 作为**唯一残基身份证**，彻底杜绝链号复用导致侧链错拼；若 `cpp_pointer` 为 `None`，则按 `BB` 出现顺序分组，并跳过第一个 `BB` 前面的孤立 `SC*`；
  2. 多帧模型读取 `coord_indices` 前，先检查 `model.coordset_ids is not None and len(cs_ids) > 0`（兼容 ChimeraX 1.10 返回 NumPy 数组），并以首帧坐标槽数检查越界；单帧模型自动忽略 ChimeraX 哨兵值 `4294967295`（`uint32(-1)`）；
  3. 从外部源 PDB 读取 `segid` 时传 `min_monomer_residues=1`，避免文件里混有 `< 100` 珠的短链时丢失整管 `segid`。

---

### 3.2 Stage 0：拓扑重建与完整性体检（`topology.py`）

**直观故事**：拿到一堆微管单体的三维坐标，程序按以下 5 步给微管“建档体检”：

1. **先连纵向小串，再汇总定主轴（防短管 PCA 翻转）**
   - 正常微管同一原丝上相邻单体的质心间距约为 `4 nm`。程序先在距离窗口 `long_bond_range_nm = (2.9, 5.1) nm` 且相邻转角 `< 45°` 的条件内，把纵向邻居串成若干条短链段；
   - 对长度 `>= 2` 的链段方向做**迭代 Huber 加权平均**，得到整管主轴单位向量 $\hat{a}$。因为每根短链段天生沿管轴排布，哪怕微管很短也不会像 PCA 那样翻到横截面里。

2. **四级极性判定（确定哪头是负端 `−`，哪头是正端 `+`）**
   - 按可靠度从高到低依次尝试：
     1. `monomer_t7_t4_structure`：在单个单体内，从 `T7/H8`（残基 `245–259`）指向 `T4` 环的矢量天然指向同一端；要求平均投影 `|mean_proj| >= 0.5` 且同向比例 `>= 80%`；
     2. `sequence_dimer_ends`：依据 $\alpha\to\beta$ 异二聚体的序列顺序判断；
     3. `intra_vs_inter_dimer_spacing`：利用二聚体内与二聚体间纵向间距差异；
     4. `geometric_fallback_pos_z`：以上都判断不出时，退回沿 $+z$ 方向。

3. **压扁成二维圆，求圆心与半径（Taubin 初值 + Huber 拟圆）**
   - 把单体质心投影到垂直于主轴 $\hat{a}$ 的平面上，先用 **Taubin 代数拟圆**（一种不偏心、算得快的初值估计方法）给出圆心和半径，再用 **Huber 稳健拟圆**（`huber_scale_nm = 0.5 nm`）精修；
   - 如果圆周覆盖角 `>= 180°` 且链段数 `>= 6`，则完全自由拟合；
   - 如果只是小弧片（`< 180°`）或链段太少（`< 6`），单靠几颗点拟圆很容易把半径飞到几百纳米，此时启用物理软半径先验 **`[8.0, 15.0] nm`** 并标记 `radius_prior_applied = true`。

4. **桥接原丝内部单体空洞**
   - 如果两段不重叠的小原丝落在**几乎同一个方位角**（差值 $|\Delta\phi| < 0.35\,\Delta\phi_0$，13 原丝时约为 `9.7°`），且两段端头的轴向间隙正好约等于 $(k+1)$ 倍单体间距（误差 `<= 0.5 nm`，$k \ge 1$），说明中间只是缺了几颗单体（不是两根不同的原丝）。程序会把它们合并成同一根原丝并记入 `internal_vacancies`。

5. **规范 $13_3$ 顺时针编号、锁定 `Seam` 与检出缺丝/截断**
   - 从正端朝负端看，按左手 $13_3$ 微管晶格顺时针排序（`ring_direction = "cw_from_plus"`）；
   - 找到唯一的异型（$\alpha\text{–}\beta$）接触缝，把它锁定为 **`Seam` = `PF13-PF01`**（其余同型 $\alpha\text{–}\alpha$ / $\beta\text{–}\beta$ 界面标为 `B-lattice`）；
   - 删掉整根原丝时**保留原本的槽位号**（写入 `missing_pf_ids`），它两侧的缺口标为 `open_boundary`（开放边界，不冒充原生界面）；
   - 若某根原丝在正端、负端或两端相对整管长度缺失 `>= 2` 个末端单体，记入 `truncated_protofilaments`；
   - 相邻原丝间按 `3-start` 螺旋错位做横向互近邻配对（允许轴向错位 $|\Delta z| \le 2.0\text{ nm}$）。

---

### 3.3 Group A–F：原丝几何、曲线拟合、横向界面与闭合

#### Group A — 原丝整体平均倾角（SVD 直线拟合）

> **先说定位**：`mtgeom v0.6.5` 的原丝**主几何表示**是下一节 Group B 的 **3D 曲线拟合**。这里的 SVD 直线拟合只保留用来算整根原丝的**总体平均朝向**（`theta_rad_deg`、`theta_tan_deg`）、整管超扭转、直线偏离残差 `line_rmse_nm` 和全局夹角 `alpha_ij`。

**直观理解**：站在每根原丝所在的位置建立一个“贴身小坐标系”（局部柱坐标），有三个相互垂直的方向：
- $\hat{e}_z$：沿微管轴线指向正端（`+`）；
- $\hat{e}_{r,i}$：从管中心**向外**指向第 $i$ 根原丝（径向）；
- $\hat{e}_{\phi,i}$：沿管壁**绕圈**的切线方向（周向）。

把原丝平均方向 $\hat{v}_i$（由负端指向正端）分解到这三个方向后，用 `atan2` 算倾角：

$$\theta_{\text{rad},i} = \operatorname{atan2}(\hat{v}_i\cdot\hat{e}_{r,i},\; \hat{v}_i\cdot\hat{e}_z), \qquad \theta_{\text{tan},i} = \operatorname{atan2}(\hat{v}_i\cdot\hat{e}_{\phi,i},\; \hat{v}_i\cdot\hat{e}_z)$$

- **符号含义**：$\theta_{\text{rad},i} > 0$ 表示原丝向外翻（扩张），$< 0$ 表示向内塌陷；全体原丝的 $\theta_{\text{tan},i}$ 平均值 $\bar{\theta}_{\text{tan}}$ 就是微管的**超扭转角**（supertwist），单根原丝与均值之差 $\delta\theta_{\text{tan},i}$ 表示它自己有没有左右摆动。

---

#### Group B — 去锯齿与 3D 惩罚三次 B 样条曲线（`curves.py`）

**为什么要先“去锯齿（de-zig-zag）”？** 因为相邻 $\alpha$ 与 $\beta$ 单体的质心本来就有轻微的左右/内外交替错位（大约 $\sim 3^\circ$），直接连线会像锯齿一样抖，误把正常微管算成“处处在弯曲”。
- **基础弦估计**：改用隔一个单体的 2-单体弦 $\hat{u}_{i,k} = (\mathbf{c}_{i,k+2}-\mathbf{c}_{i,k})/\|\mathbf{c}_{i,k+2}-\mathbf{c}_{i,k}\|$（$\mathbf{c}_{i,k}$ 是第 $i$ 根原丝第 $k$ 颗单体质心），就能把直管噪声压到 $\approx 0.12^\circ$。
- **主算法：3D 弧长参数化三阶导惩罚三次 B 样条（`ProtofilamentCurve`）**
  1. 先从参考态测出 $\alpha/\beta$ 交替偏移的中位矢量（大小钳制 `<= 0.15 nm`），在随原丝轻轻转动的局部标架里把它扣掉；
  2. 把这根原丝的单体从负端到正端按**累计折线长度** $s$ 排成刻度（单位 `nm`），然后寻找一条三维光滑曲线 $\mathbf{C}(s)$，让下面这个“总代价”最小：

     $$\min_{\mathbf{C}}\;\underbrace{\sum_{k=1}^{N}\|\mathbf{r}_k - \mathbf{C}(s_k)\|^2}_{\text{贴合项：离单体质心越近越好}} \;+\; \underbrace{\lambda\int \|\mathbf{C}'''(s)\|^2\,\mathrm{d}s}_{\text{光滑项：别扭出尖角抖动}}$$

  3. **直观类比**：就像拉一根**有弹性的细钢丝**尽量穿过所有单体质心 $\mathbf{r}_k$——左边项拉着钢丝贴近点，右边项阻止钢丝乱弯抖动。三阶导 $\mathbf{C}'''(s)$ 衡量“弯曲程度变化得有多急”；权重 $\lambda = (\Lambda_c / 2\pi)^6 / L_{\text{mon}}$（默认平滑截止波长 $\Lambda_c = c_0 L_{\text{mon}}$，$c_0 = 4.5$，$L_{\text{mon}}$ 为单体轴向步长）决定了钢丝有多“硬”。
  4. **符号与工程护栏**：
     - $N$：当前连续原丝段的单体数。**短链自动降阶**：$N=2$ 只能用直线（曲率设为 `NaN`）；$N=3\text{–}4$ 用二次抛物线；$N \ge 5$ 用惩罚三次 B 样条；
     - `n_per_bond = 8`：每两个相邻单体之间等距采样 8 个点，用于 3D 绘图和截面求交；
     - `curve_edf`：有效自由度（数值越小说明曲线越顺直，越接近直线）；
     - `curve_fit_rmse_nm`：曲线离真实单体质心的平均偏离距离；如果 **`> 0.25 nm`**，说明原丝可能折出了急弯/尖角，软件会亮起 `curve_kink_warning` 诊断警告（提醒你去三维里看一眼，而不直接下定论）。
  5. **直接产出**：正端切线相对管轴切线的径向角 **`theta_tip_deg`**（外翻角）和切向角 `theta_tip_tan_deg`、正端半径 `radius_plus_end_nm`、切向位移 `delta_s_phi_plus_nm`（另保留旧版弦估计为 `theta_tip_chord_deg`）。

---

#### Group C — 原丝间横向界面间距与夹角

**直观理解**：两根相邻原丝面对面的单体 $(m, n)$ 之间有一条三维连线 $\Delta\mathbf{r} = \mathbf{c}_n - \mathbf{c}_m$。因为晶格本身有轴向错位（3-start 螺旋错开约 `0.94 nm`），直接量三维直线距离会混进轴向错位。把轴向分量减掉，剩下的就是**纯横截面里的间隙宽度** $d_\perp$：

$$d_\perp = \|\Delta\mathbf{r} - (\Delta\mathbf{r}\cdot\hat{a})\hat{a}\|, \qquad \Delta d_\perp(t) = d_\perp(t) - d_\perp(t_0)$$

- **符号说明**：$\Delta\mathbf{r}\cdot\hat{a}$ 是沿着管轴方向的错位长度；减掉 $(\Delta\mathbf{r}\cdot\hat{a})\hat{a}$ 后就只剩垂直于管轴的平面向量，取长度即 $d_\perp$；$\Delta d_\perp(t)$ 表示相对参考帧 $t_0$ **张开了多少纳米**（正=变宽，负=变窄）。
- **方向拆解**：再把间隙分成“沿管壁周向张开” $d_\phi$ 和“一根往外一根往里造成的径向台阶错位” $d_r$。
- **原丝夹角**：`alpha_ij` 是两根原丝全局直线的夹角；`alpha_ij_plus_deg` 与 `alpha_ij_max_deg` 分别用 Group B 的 3D 样条切线计算“最正端配对处”和“整条缝最大值”的局部夹角。

---

#### Group D — 局部平行移动标架（PTF）截面扁平化

**直观类比**：把一根直黄瓜垂直切成圆片；但如果黄瓜**弯了**，你还拿菜刀死板地竖直往下切，切面就会变成椭圆形。`local_ptf` 干的事，就是**让菜刀沿着弯管中心线移动，每一刀都严格垂直于当地管轴方向，同时刀面不沿着管轴乱转**（数学上叫 Bishop 平行移动标架）。

1. **护栏化拟合中轴线 $\mathbf{C}(s)$**
   - 在沿管轴的每个站位上，先用“最大完好弧”踢掉已经裂开飞走的原丝，再做 Huber 拟圆求截面圆心；
   - 一个站位要被采纳，必须同时满足：交点数 `>= max(6, int(0.6 * N_est))` **且** 完好弧覆盖角 `>= 220°`（单站位初步拟圆覆盖角 `< 180°` 时启软先验 `(8.0, 15.0) nm`）；
   - 有效站位 `>= 4` 个时用二次曲线（`deg=2`）拟合中轴，只有 `3` 个站位时用直线（`deg=1`）；拟合区间之外沿端点切线直线延长，防止曲线外推失控。
   - **4 类自动回退直轴的保护（写入 `centerline_fallback_reason`）**：
     - `short_tube_incomplete_ring`：有环缺陷、原丝中位长度 $L \le 2.2 R_0$ 且最大完好覆盖角 `< 280°`；
     - `insufficient_intact_coverage`：有环缺陷且最大完好覆盖角 `<= 180°`；
     - `insufficient_centerline_stations`：有效站位 `< 3`；
     - `centerline_fit_rmse`：中轴拟合 `RMSE > 1.5 nm`（管子变形太剧烈，拟合不再可信）。

2. **求交并拟合椭圆（Fitzgibbon 方法）**
   - 调用 `intersect_curve_with_plane()`，计算每根原丝的 **3D 惩罚三次 B 样条曲线** 与局部法平面的交点；
   - **单截面保护**：交点 `< 4` 个标为 `insufficient_points`；覆盖角 **`< 210°` 或交点 `< 6` 个**标为 `partial_arc_below_210deg`（不强行拟合成封闭椭圆，改用 `(7.5, 30.0) nm` 软先验报告弧半径比 `arc_radius_ratio`）；
   - 条件充足时拟合椭圆的长半轴 $a$ 与短半轴 $b$（$a \ge b$），计算两个指标：

     $$e_{\text{Memet}} = 1 - \frac{b}{R_0}, \qquad \eta = \frac{a}{b}$$

   - **符号与小算例**：$R_0$ 是参考圆半径。假设某微管 $R_0 = 11.0\text{ nm}$，受压变成椭圆 $a = 12.5\text{ nm}$、$b = 9.3\text{ nm}$：
     - $e_{\text{Memet}} = 1 - 9.3/11.0 \approx 0.155$（短半轴比原来压扁了 `15.5%`）；
     - $\eta = 12.5/9.3 \approx 1.34$（长轴是短轴的 `1.34` 倍）。
   - **联合参考形态标签**：`flattened_range`（显著扁平化：$e \ge 0.15$ 且 $\eta \ge 1.10$）、`brazier_buckling_range`（Brazier 屈曲区间：$e \ge 2/9 \approx 0.222$ 且 $\eta \ge 1.20$）、`uniform_radial_shrinkage`（均匀径向收缩：$e \ge 0.15$ 且 $\eta < 1.10$）。

---

#### Group E — 横向动态 Sigmoid 接触率 `Q_lat`

**为什么不用“锁死初始珠对列表”来算横向 `Q_lat`？** 因为相邻原丝之间可能会发生轻微滑移、换一个邻居贴着——原丝根本没裂开，但若只盯着初始那几对珠子，分数就会掉下去误报分离。所以源码对**横向界面**采用了**每帧动态重扫描**的核心主链（`selected_mask`）接触率：

- 每帧在 `cutoff + 0.35 nm` 范围内重新找所有跨缝主链珠对，给每一对按平滑 Sigmoid 开关打分：

  $$w_Q(r) = \frac{1}{1 + \exp\!\big[25.0\,(r - r_{\text{cut}})\big]}$$

- 与参考帧 $t_0$ 的总权重和硬计数对比（上限封顶 `1.0`）：

  $$Q_{\text{lat}}(t) = \min\!\left(1.0,\;\frac{\sum w_Q(r(t))}{\sum w_Q(r(t_0))}\right), \qquad Q_{\text{lat,hard}}(t) = \min\!\left(1.0,\;\frac{n_{\text{cur}}}{n_{\text{ref}}}\right)$$

- **符号解释**：$r$ 是当前珠对距离（`nm`）；$r_{\text{cut}}$ 是接触截断（`AA_CA` 默认 `0.80 nm`，`CG_BB` 默认 `1.10 nm`）；`25.0`（`nm⁻¹`）控制 S 形斜坡陡度——距离在 $r_{\text{cut}} - 0.1\text{ nm}$ 时权重≈`0.92`，在 $r_{\text{cut}}$ 时正好 `0.50`，在 $r_{\text{cut}} + 0.1\text{ nm}$ 时≈`0.08`；$n_{\text{cur}}, n_{\text{ref}}$ 分别是当前和参考帧距离 `<= r_cut` 的珠对个数。
- **状态判定逻辑（默认阈值）**：
  - `AA_CA`：`d_warn = 0.50 nm`、`d_sep = 1.00 nm`、`Q_warn = 0.60`、`Q_lat_sep = 0.10`；
  - `CG_BB`：`d_warn = 0.50 nm`、`d_sep = 1.10 nm`、`Q_warn = 0.60`、`Q_lat_sep = 0.10`；
  - **`separated`（分离）用 `AND`**：必须**同时满足**间距拉开（$\Delta d_\perp \ge d_{\text{sep}}$）**并且**接触几乎掉光（$Q_{\text{lat}} < 0.10$），避免单纯滑移或单指标噪声误判；
  - **`warning`（预警）用 `OR`**：满足间距变宽 **或者** 接触下降到 `< 0.60` 就亮黄灯提醒；
  - 若某体系没有 `Q` 值（`NaN`），自动退回只看距离变化；有参考窗统计均值 $\mu_{Q,\text{ref}}$ 和标准差 $\sigma_{Q,\text{ref}}$ 时，同时输出 $\Delta Q = Q - \mu_{Q,\text{ref}}$ 和 $Z_Q = (Q - \mu_{Q,\text{ref}})/\sigma_{Q,\text{ref}}$（表示偏离正常涨落多少个标准差）。

> **后台保留说明（非当前核心分析维度）**：底层源码 `geometry.py` 仍在后台计算二聚体间（`inter-dimer`）纵向接触率 `Q_long`（使用完整单车主链 `mon_bb` 上**固定**原生珠对 $\mathcal{C}_0$ 的 Best–Hummer–Eaton 公式：$Q_{\text{long}} = \frac{1}{|\mathcal{C}_0|}\sum \frac{1}{1+\exp[\beta_Q(r - \lambda_Q r_0)]}$，$\beta_Q=50\text{ nm}^{-1}, \lambda_Q=1.2$；预警 `d_warn=1.00 nm`/`Q<0.60`，分离 `d_sep=1.50 nm` 且 `Q<0.30`）。它**不参与 `ILR`、不画在任何一张图上、也不显示在 ChimeraX 界面上**，仅在后台协助连通图判定碎片是否彻底脱落，并保存在原始输出文件中。

---

#### Group F — 新生跨缺口闭合引擎（$W_{\text{open}}$ 与 $C_{\text{new}}$）

**直观理解**：当微管缺失一整根原丝（`open_boundary`）或某根原丝被截断（`truncated_protofilaments`）时，缺口两侧的原丝 $A$ 和 $B$ 可能随着模拟慢慢合拢。这里用两个直观指标定量回答两个问题：
1. **“缺口最窄的地方还剩多宽？” → 最小开口宽度 $W_{\text{open}}(t)$**（`min_gap_d_perp_nm`）：不做任何距离截断筛选，直接量轴向错位 $|z_b - z_a| \le 1.25 L_{\text{mon}}$ 内的最小面内距离，连续追踪从初始大缺口（约 `10–11 nm`）合拢到正常界面间距（约 `5.0–5.5 nm`）。
2. **“新贴合的紧密程度，相当于正常完整界面的几成？” → 闭合密度 $C_{\text{new}}(z)$**：对所有跨缺口距离 `<= r_cut` 的主链接触点，用带宽 $\sigma_z = 0.45 L_{\text{mon}}$ 的高斯钟形山包叠加成“每纳米有多少个新接触”的线密度 $\rho_{\text{new}}(z)$，再除以参考态正常完整界面的平均接触线密度 $\rho_{\text{native,ref}} = \bar{N}_{\text{native}} / L_{\text{mon}}$：

   $$C_{\text{new}}(z) = \frac{\rho_{\text{new}}(z)}{\rho_{\text{native,ref}}}, \qquad C_{\text{new,max}}(t) = \max_z C_{\text{new}}(z, t)$$

   - **怎么读数**：$C_{\text{new}} = 0$ 表示完全没贴上；$C_{\text{new}} \approx 1$ 表示新形成的接触密度已经达到正常完整界面的水平。

---

### 3.4 Martini 界面损失率（`ILR`，`retention.py`）

> **只看横向环向界面，不看纵向与对侧塌陷碰撞（方案 A）**：`ILR` 使用 Martini 核心 **`BB+SC` 珠**（$\alpha$ 残基 `1–436`、$\beta$ 残基 `1–427`，排除 CTT、水与离子），计算对象包含 Stage 0 识别出的全部**原生相邻原丝缝隙**（含 `Seam`）**以及因整根原丝缺失（`open_boundary`）或末端截断（`truncated_protofilaments`）形成的缺口两侧夹持原丝对**（例如 `PF13` 缺失或截断时自动纳入 `PF12–PF01`）。这样既把跨缺口新闭合真实计为接触恢复，又严格排除管壁压扁后正背面非相邻原丝相撞的假接触；对完整 13 原丝体系，缺口集合为空，与仅原生缝 100% 等价。**完全不计纵向接触**。

#### 1. 为什么不用“距离小于 `1.1 nm` 的珠子对个数”？
如果只做硬计数，两颗珠子在 `1.09 nm` 和 `1.11 nm` 之间轻轻抖一下，计数就会突然 `+1` 或 `-1`；而且贴得很近（`0.48 nm`）和快分开了（`1.05 nm`）竟然算作同等权重，非常不合理。所以这里把距离阈值 $d$ 从下限 $a$ 连续积分到上限 $b$，并用反幂核 $d^{-4}$ 给**近距离接触更高权重**。

#### 2. 完整公式与符号逐项拆解

对第 $e$ 条缝隙两侧的核心珠集合 $A_e, B_e$，定义“阈值 $d$ 以内有多少对跨侧珠”为 $C_e(d,t) = \sum_{(i,j)\in A_e\times B_e}\mathbb{I}\!\big(r_{ij}(t)\le d\big)$。对 $d$ 从 $a$ 到 $b$ 按 $d^{-4}$ 积分并交换求和与积分次序，得到**无需离散扫描阈值、一次就能精确算出**的解析权重公式：

$$S_e(t) = \int_{a}^{b} C_e(d,t)\,d^{-4}\,\mathrm{d}d = \sum_{(i,j)\in A_e\times B_e} w\!\big(r_{ij}(t)\big)$$

$$w(r) = \int_{a}^{b}\mathbb{I}(r\le d)\,d^{-4}\,\mathrm{d}d = \begin{cases}\dfrac{a^{-3}-b^{-3}}{3}, & 0\le r\le a,\\[6pt]\dfrac{r^{-3}-b^{-3}}{3}, & a < r < b,\\[4pt]0, & r\ge b.\end{cases}$$

- **符号解释**：
  - $r_{ij}(t)$（或简写 $r$）：第 $t$ 帧时，缝隙左边第 $i$ 颗珠和右边第 $j$ 颗珠之间的三维距离（单位 `nm`）；
  - $a = 0.46\text{ nm}$、$b = 1.10\text{ nm}$：权重函数的“饱和下限”与“归零上限”；
  - $w(r)$：单对珠子的连接贡献权重（单位 `nm⁻³`）；
  - $S_e(t)$：第 $e$ 条缝在当前帧的总连接强度（所有跨侧珠对权重相加）。
- **权重衰减直觉表**：
  - $0 \le r \le 0.46\text{ nm}$：达到饱和上限 **`3.1741 nm⁻³`**（记作 `100%`）；
  - $r = 0.50\text{ nm}$：`76.12%`；$r = 0.60\text{ nm}$：`40.73%`；$r = 0.80\text{ nm}$：`12.62%`；$r = 1.00\text{ nm}$：`2.61%`；
  - $r \ge 1.10\text{ nm}$：**`0%`**（完全归零，边界连续无跳变）。

#### 3. 三个内置参数（$a, b, p$）是怎么从 Martini 3 力场先验定出来的？

这三个参数在分析任何轨迹之前，就只根据 **Martini 3 力场公式和模拟设置**固定下来，**不受轨迹长度或热涨落影响**：

- **上限 $b = 1.10\text{ nm}$**：直接对齐 Martini 3 生产模拟的非键截断距离（含势能平移 Lennard-Jones 势 $U_{\text{LJ}}$ 与 $\varepsilon_r = 15, \varepsilon_{\text{rf}} = \infty$ 反应场静电势 $U_{\text{RF}}$）。超过 `1.10 nm` 两颗珠子不再有直接相互作用，权重自然归零。
- **下限 $a = 0.46\text{ nm}$**：微管核心珠一共涵盖 **23 种 Martini 3 珠型**，两两组合共 **276 类无序珠型对**。对每一类组合算总势能 $U_k(r) = U_{\text{LJ},k}(r) + U_{\text{RF},k}(r)$ 最低点处的平衡距离 $r_{0,k}$（吸力与斥力刚好抵消的位置，防止珠子轻微挤压导致权重暴涨），按它们在微管跨侧候选珠对里的出现次数加权后，中位数为 **`0.46021 nm`**，取整至 `0.01 nm` 得 **`a = 0.46 nm`**。
- **衰减指数 $p = 4$**：计算把珠对从平衡距离 $r_{0,k}$ 拉开到截断 $b$ 所需克服的“剩余分离功” $W_k(r) = U_k(b) - U_k(r)$，找到分离功降到一半时的距离（半值距离 $h_k$）。276 类组合的加权中位数是 **`0.56352 nm`**。对比反幂积分核 $d^{-p}$ 自己的解析半值距离 $h_p = [(a^{1-p}+b^{1-p})/2]^{1/(1-p)}$：

  | 整数指数 $p$ | 解析半值距离 $h_p$（`nm`） | 与力场中位数 `0.56352 nm` 的偏差 |
  |---:|---:|---:|
  | $p=3$ | `0.60017` | `0.03665 nm` |
  | **$p=4$（采用）** | **`0.56609`** | **`0.00257 nm`（最小）** |
  | $p=5$ | `0.54293` | `0.02059 nm` |

  所以直接选取最贴合 Martini 3 能量衰减曲线的 **`p = 4`**。

#### 4. 整管汇总、归一化基准与心算小例子

$$T(t) = \sum_{e \in \mathcal{E}_{\text{native}}} S_e(t) + \sum_{g \in \mathcal{E}_{\text{gap}}} S_g(t) = T_{\text{native}}(t) + T_{\text{gap}}(t)$$

$$\mathrm{ILR}(t) = \left(1 - \frac{T(t)}{T(0)}\right)\times 100\%, \qquad \mathrm{ILR}_e(t) = \left(1 - \frac{S_e(t)}{S_e(0)}\right)\times 100\%$$

- **先求和，再归一化**：整管 `ILR` 必须先把所有原生缝与缺口两侧缝的 $S_e$ 加成总连接量 $T$ 再除 $T(0)$，**不能**把每条缝的百分比直接取平均；若跨缺口缝首帧 $S_g(0)=0$，其单独的 `ILR_pct` 留为 `NaN`（防除零），但其连接量 `S_e_nm_inv3`（以及汇总 `T_gap_nm_inv3`）仍直接计入整管 `T(t)` 与 `ILR(t)`。
- **心算小例子**：
  - 起点帧 $t=0$：不管 $T(0)$ 是多少，都有 $\mathrm{ILR}(0) = 0\%$；
  - 若某组 $T(0)=25{,}000\text{ nm}^{-3}$，模拟后期降到 $22{,}500$：$\mathrm{ILR} = (1 - 22{,}500/25{,}000)\times 100\% = \mathbf{+10\%}$（**正值/红** = 横向接触净损失 10%）；
  - 若早期松弛收紧升到 $27{,}500$：$\mathrm{ILR} = (1 - 27{,}500/25{,}000)\times 100\% = \mathbf{-10\%}$（**负值/蓝** = 横向接触比起点更紧 10%）。
- **为何采用第 0 帧基准，而不是全程峰值基准 $D(t)=1-T(t)/T^*$？** 因为不同实验组的早期松弛峰值 $T^*$ 高低不同（例如对照组峰值往往高于拉伸组），若各自拿峰值当 `0%`，即使模拟后期两组的实际接触强度 $T(t)$ 几乎相等，峰值更高的组归一化后也会显得“损失更大”；而且峰值必须等整条轨迹算完才知道，无法支持 ChimeraX 实时播放和双静态结构对比。改用第 0 帧/参考帧基准后，各组起点统一对齐 `0%`，物理含义最直白。
- **S1 局部 `local_ILR_pct`**：把每一对跨缝珠的权重 $w(r)$ **对半分**给左右两端的单体，取轴向中点最接近截面的那对单体，把两者贡献相加得 $L(t)$，再算 $100\times(1 - L(t)/L(0))$（这样既局部又保留了与邻近轴向单体新形成的接触）。
- **周期盒最小镜像**：带正交盒的 `XTC` / `DCD` 轨迹通过 `cKDTree(pts, boxsize=box)` 自动做当帧最小镜像距离；无盒信息和 ChimeraX 直接使用传入坐标。

---

### 3.5 整管曲率解耦、动态连通图与事件检测

#### 1. 整管曲率矢量解耦（`geometry.py`）
**直观理解**：假设从正端看微管圆环：
- 如果整管像香蕉一样**集体向左弯**，那么左边和右边的原丝曲率箭头都**指向左边（同向）**；
- 如果微管正端像喇叭花一样**四周向外炸开（外翻）**，那么左边的原丝往左弯、右边的原丝往右弯（**沿各自径向指向外侧，彼此反向**）。

因此，把每根原丝的 3D 惩罚三次 B 样条沿弧长求平均曲率并投影到横截面 $(\mathbf{e}_1, \mathbf{e}_2)$ 得到二维矢量 $\vec{\kappa}_i$ 后，用 Huber 回归（`f_scale = 0.005 nm⁻¹`）拆成三项：

$$\vec{\kappa}_i = \vec{\kappa}_{\text{shaft}} + \kappa_{\text{sym}}\hat{e}_{r,i} + \vec{\varepsilon}_i$$

- $\vec{\kappa}_{\text{shaft}}$：全体同向的**整管香蕉弯曲**（对应的弯曲半径 $R_{\text{bend}} = 1/\|\vec{\kappa}_{\text{shaft}}\|$，曲率越小管子越直）；
- $\kappa_{\text{sym}}\hat{e}_{r,i}$：四周对称的**喇叭口外翻/内收**（正=外翻，负=内收）；
- $\vec{\varepsilon}_i$：扣掉上述两者后剩下的**单侧局部弯折残差**。
- **护栏**：有效原丝 `< 4` 根或环向覆盖角 `<= 180°` 时，两侧凑不成对，输出 `N/A`。

#### 2. 动态连通图 $G(t) = (V, E(t))$（`graph.py`）
把每颗单体当成一颗“珠子”（节点 $V$），把相邻连接当成“绳子”（边 $E(t)$：`intact` 与 `warning` 算没断，`separated` 算断了）。每帧看所有还连在主晶格大部队（$C_{\text{main}}(t)$）里的单体：
- **`N_lattice_attached_abnormal`**：人还在大部队里，但身边至少有一条缝已经裂开了（附着异常）；
- **`N_detached`**：彻底和大部队失联的脱落单体总数（按碎片大小再分成孤立单体 `monomer`、完整 $\alpha\beta$ 二聚体 `dimer`、寡聚体 `oligomer`，并追踪它们会不会又重新粘回去）。
- *（后台说明：此处底层会结合横向边与后台计算的纵向 `inter-dimer` 边，判断某颗单体是否所有连接都断了。）*

#### 3. 双模式横向分离事件检测（`events.py`）
- **默认模式（`ref_window=None`，纯物理持久门控）**：只要某条界面同时满足分离阈值（横向 $\Delta d_\perp \ge 1.00$ [AA] / $1.10\text{ nm}$ [CG] 且 $Q_{\text{lat}} < 0.10$），并且连续维持至少 `1.0 ns`（`min_persistence_ns`），就记为一次正式分离事件。之所以默认不开统计学检验，是因为很多 MD 轨迹开头是带位置限制的 NVT/NPT 平衡期，热涨落被人为压得很小，直接拿它当基线很容易误报一大堆假阳性。
- **可选参考窗模式（显式指定 `--ref-window START:END`，仅用于无约束平衡段）**：
  1. **平稳性检查**：确认参考窗自己没发生漂移（全局漂移 $|z|<2.5$，单实体最大漂移 `< 0.50 nm`）；
  2. **自相关时间 $\tau_{\text{corr}}$（Geyer 初始正序列）**：MD 相邻两帧长得太像，不算独立样本；$\tau_{\text{corr}}$ 告诉你“至少隔多少 ns 才算一次真正独立的抽样”；
  3. **块平均**：按块长 $B = \max(1, \lceil 2\tau_{\text{corr}}/\Delta t_{\text{ref}}\rceil)$ 打包成独立块再算均值方差；
  4. **多重检验校正（BH-FDR `q < 0.05` + 保守 BY `q_BY`）**：当你同时盯着 13 条缝、很多个时间窗口时，碰巧撞出一次“看起来显著”的概率会大增；FDR / BY 用来把假阳性比例控制在 5% 以内；
  5. **持久门控**：需持续至少 $\max(1.0\text{ ns}, 3\tau_{\text{corr}})$，并给出起裂时间置信区间、是否回弹、是否传播到相邻缝。

---

### 3.6 内置先验参数总览与分级溯源表

- **严格不内置（每次分析动态提取自用户参考结构或首帧）**：参考半径 $R_0$、参考横向间距 $d_{\perp,0}$、参考接触集 $\mathcal{C}_0$、原生接触线密度 $\rho_{\text{native,ref}}$、界面损失率基准 $T(0), S_e(0)$ 与局部基准 $L(0)$。
- **内置先验参数（按溯源等级 T1 / T2 / T3 分类）**：

| 层级 | 内置参数 | 默认值 | 固定 / 可配置 | 来源与适用边界 |
|---|---|---|---|---|
| **T1（物理与实验常数）** | $13_3$ 螺旋扭角、$Z$-rise；Brazier 临界压扁 $e_c$、弹性扁平参考 | $-27.69^\circ$、`0.938 nm`；$2/9 \approx 0.222$、`~15%` | 固定 | Sui & Downing (2010); Zhang et al. (2015, 2018); Memet et al. (2018) |
| **T2（力场/结构先验与几何窗口）** | Martini 3 ILR 积分参数 $a, b, p$ | **`a=0.46 nm`、`b=1.10 nm`、`p=4`** | 当前源码固定 | Martini 3 非键截断 + 23 珠型 / 276 组合加权中位数先验标定（见第 3.4 节） |
| **T2** | 核心残基范围（排除 CTT） | 几何核心 $\alpha$ `1–430` / $\beta$ `1–426`；ILR 核心 $\alpha$ `1–436` / $\beta$ `1–427` | 几何核心在 GUI 默认 `core`、CLI 默认 `full`（另支持 `auto_trim_ctt`）；ILR 核心固定 | 微管蛋白结构域边界 |
| **T2** | Stage 0 拓扑窗口 | `long_bond=(2.9, 5.1) nm`、转角 `<45°`、Huber 圆拟合 `0.5 nm`、横向错位 `2.0 nm`、空洞桥接 `±0.5 nm`、小弧软先验 `[8.0, 15.0] nm` | 源码默认 | Zakharov et al. (2015); Tong & Voth (2020); 晶格几何 |
| **T2** | Group D 中轴与截面护栏 | 站位 `>= max(6, int(0.6*N_est))` 且 `>= 220°`；回退 `RMSE > 1.5 nm`、短缺陷管 `L <= 2.2*R0` 且 `< 280°`、缺环 `<= 180°`；单截面 `< 210°` 或 `< 6` 点不拟椭圆 | 源码默认 | 局部 PTF 几何稳健护栏 |
| **T2** | 横向分离物理阈值（及后台纵向） | 横向预警 `0.50 nm`；分离 `1.00 nm`（AA）/ `1.10 nm`（CG）。*后台纵向 `inter-dimer`：预警 `1.00 nm` / 分离 `1.50 nm`* | `ContactCalibrationProfile` 可编程调整 | 平衡态轨迹灵敏度核查 |
| **T3（统计与操作参数）** | 横向 `Q_lat` 参数（及后台纵向 `Q_long`） | `AA_CA=0.80 nm`、`CG_BB=1.10 nm`；横向动态 Sigmoid：扫描 `cutoff + 0.35 nm`、斜率 `25.0 nm⁻¹`、`Q_warn=0.60`、`Q_lat_sep=0.10`。*后台纵向 BHE：$\beta_Q=50\text{ nm}^{-1}$、$\lambda_Q=1.2$、`Q_long_sep=0.30`* | 截断支持 `cgCutoff`/`aaCutoff` 覆盖 | Best, Hummer & Eaton (2013); AA/Martini 独立档案 |
| **T3** | 样条平滑、zig-zag 与闭合核 | zig-zag 钳制 `<= 0.15 nm`；样条 $c_0=4.5$、采样 `n_per_bond=8`、折点警告 `0.25 nm`；曲率解耦 `f_scale=0.005 nm⁻¹`；闭合核带宽 $\sigma_z=0.45 L_{\text{mon}}$ | 样条支持 `curve_cutoff_nm` 覆盖 | 合成真值基准标定 |
| **T3** | 事件检测门控与校正 | 默认持久门控 `>= 1.0 ns`；参考窗平稳性 $|z|<2.5$ / 漂移 `<0.50 nm`、BH-FDR / BY $\alpha=0.05$ | 支持 `refWindow` 开关与时长设置 | Benjamini & Hochberg (1995); Benjamini & Yekutieli (2001) |

---

## 第 4 章：科研出图与三维可视化能力

### 4.1 期刊出版级绘图规范（`plotting.py`）

- **双格式高保真导出**：每张图同时生成 **`300 DPI PNG`**（可直接插 Word/PPT/汇报）与可编辑矢量 **`PDF` / `SVG`**（TrueType 字体嵌入，便于期刊投稿或 Illustrator 后期排版）。
- **统一视觉语言**：白底去上右框线、加粗清晰大字号（约 `9.5–13.5 pt`）、Okabe-Ito 色盲友好配色、**`★ Seam` 统一在 12 点钟位置（S1）或首行置顶（S2/T2）**、缺失/无基准统一灰显、动态图例（不放无关图元）。
- **中英文双语与兼容机制**：原生支持 `lang="en"` 与 `lang="zh"`；全部通过离屏 `Figure` + `FigureCanvasAgg` 与临时样式作用域渲染，不干扰 ChimeraX 界面；读取旧缓存时若只有 `CRR_pct`，自动换算为 `ILR_pct = 100 - CRR_pct`。

### 4.2 五张标准出版图详解（附读图速览）

| 图号 | 名称 | 适用模式 | 展示内容与配色亮点 | 读图速览（怎么一眼看懂） |
|---|---|---|---|---|
| **S1** | 微管截面形态与局部界面损失率 | 静态 & 轨迹末帧 | 负端、中段、正端三截面（1:1 同比例）；参考圆 $R_0$、拟合椭圆（$e, \eta$）、缺丝/截断占位（`*`/`×`）；连线为局部 ILR（蓝青 `-150%` 收紧 → **暖米白 `0%` 不在白底隐身** → 珊瑚红 `+100%` 损失，`p02` 截断防离群冲淡）；圆点与箭头为径向倾角 `RdBu_r`（`[-20°, +20°]`） | 看哪一段连线发红 → 那里局部横向界面接触在损失；看哪个圆点箭头往外指且偏红 → 那根原丝在向外翻；看黑椭圆是不是比灰虚线圆扁 → 判断截面压扁。 |
| **S2** | 三维微管形态与横向接触保留率 | 静态 & 轨迹末帧 | 左图：正交三维投影（区分前后侧原丝、$\Delta R$ 着色、裂口与新生闭合连线）；右图：轴向 `Q_lat(z)` 热图（无参考态回退 `d_perp(z)`），缺失/截断斜线遮罩，闭合处叠加 `C_new(z)` 色带（无冗余青色分离框） | 左图看微管整体有没有弯、涨开或出现红裂口；右图横着看轴向位置（左负端 → 右正端）、竖着看哪条缝颜色变浅/突变 → 定位裂口究竟开在正端还是中段。 |
| **T1** | 整管轨迹总览（4 行） | 轨迹（$\ge 2$ 帧） | **原始逐帧，无平滑，无 RMSD**。依次为：① 整管 `ILR (%)`（`0%` 虚线基准）+ 右侧同步反向 $T$（`nm⁻³`）双轴；② 管身曲率 $\kappa_{\text{shaft}}$；③ 扁平化 $e_{\text{Memet}}$（最大/平均）；④ 正端外翻角 $\theta_{\text{tip}}$（最大/平均） | 从上往下扫一遍时间轴，一眼看出“整体界面开始松弛/损失、管身弯曲、截面压扁、正端外翻”这四件事谁先发生、谁后发生。 |
| **T2** | 逐缝界面损失率热图 | 轨迹（$\ge 2$ 帧） | 单张「界面 × 时间」热图，**无额外柱图/曲线/判定框**；采用与 T3 同款的 **`RdBu_r` 发散色图，`0%` 居中**（红 = 损失，蓝 = 收紧增强）；`★ Seam` 金星加粗置顶 | 顺着每一行从左往右看：变蓝说明这条缝越贴越紧，变红说明这条缝正在损失接触；直接对比 `★ PF13-PF01` 是不是最先变红的那条。 |
| **T3** | 原丝正端外翻角与径向位移 | 轨迹（$\ge 2$ 帧） | 9 列精确布局：左图逐原丝外翻角 $\theta_{\text{tip}}(t)$、中图正端径向位移 $\Delta R_+(t)$（均 `RdBu_r` 0 居中，缺失/正端缺失原丝斜线遮罩）、右图末态双向 $\theta_{\text{tip}}$ 柱状图 | 左、中两图看哪几根原丝从什么时候开始外翻/扩张（变红）或向内塌陷（变蓝）；最右柱图直接读模拟结束时每根原丝歪了多少度。 |

> **导出规则**：静态结构输出 `S1` 与 `S2`；轨迹（`≥ 2` 帧）自动输出全部 5 张图（`fig_S1_ring_map`、`fig_S2_axial_heatmap`、`fig_T1_overview`、`fig_T2_interface_kymograph`、`fig_T3_pf_kymograph`）。

### 4.3 ChimeraX 实时三维叠加层与离线复现包

在 ChimeraX 侧边栏点击分析，或导出离线 `.bild` / `.cxc` 文件时，均生成 **5 个独立可勾选开关的 3D 图层**（坐标自动由 `nm` 换算为 ChimeraX 的 `Å`）：

| 图层名称 | 三维内容与含义 | 默认显示 |
|---|---|---|
| `MT_Axis` | 蓝色中心轴圆柱 + 正端锥形箭头（管身显著弯曲时附金色整体弯曲方向箭头） | 开启 |
| `PF_Lines` | 由 **3D 惩罚三次 B 样条** 采样绘制的平滑多段原丝曲线（`curve_segments_nm`，圆柱段+连接球；仅拟合不可用时回退直线），按径向倾角 `RdBu_r` 着色（蓝：内塌，灰：直，红：外翻） | 开启 |
| `PF_Labels` | 每根原丝正端外侧的规范编号（`PF01`–`PF13`），`Seam` 两侧带金色 `★` | 开启 |
| `Interface_Links` | 只画出 `warning`（琥珀色）和 `separated`（粗红色）横向裂口连线，正常完整界面隐藏以免画面杂乱 | 开启 |
| `Reference_Overlay` | 负端与正端的参考半径 $R_0$ 灰色圆环，方便对照有没有压扁或径向收缩 | 关闭（按需勾选） |

离线导出目录 `chimerax/` 内含 4 个 `.bild` 文件、`visualize.cxc` 脚本（自动挂载 `PF_Labels` 并注册 `view_ring`、`view_seam`、`view_max_sep` 三个预设视角）以及轨迹模式下的 `overlay_frame.dcd`——就算发给**没安装 `mtgeom` 插件**的同事，对方也能直接用 ChimeraX 打开复现末帧三维结果。
