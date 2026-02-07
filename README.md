# ChemStructSearch — Chemical Structure Search Tool

> **版本**: v1.0 | **最后更新**: 2026-02-07 | **技术栈**: Python 3.11, Streamlit, RDKit, NumPy

---

## 目录

- [项目概述](#项目概述)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [架构设计](#架构设计)
- [更新分子数据库](#更新分子数据库)
- [UI 修改指南](#ui-修改指南)
- [核心模块详解](#核心模块详解)
- [性能与扩展](#性能与扩展)
- [常见问题](#常见问题)

---

## 项目概述

本项目是一个基于 Streamlit 的化学结构搜索工具，支持三种搜索模式：

| 搜索模式 | 说明 | 核心技术 |
|---------|------|---------|
| **精确匹配 (Exact)** | 通过标准化 SMILES 精确匹配 | Canonical SMILES 字典 O(1) 查找 |
| **子结构搜索 (Substructure)** | SMARTS/SMILES 模式匹配 | RDKit SubstructLibrary（C++ 加速） |
| **相似性搜索 (Similarity)** | 分子指纹相似度计算 | NumPy 向量化批量计算 |

**关键特性：**
- 预计算指纹缓存，支持扩展到 100 万 + 分子
- 完全自包含，整个文件夹可独立移动
- 无缓存时自动降级为实时计算（向后兼容）

---

## 项目结构

```
streamlit_app/
├── app.py                # 🎯 主应用（Streamlit UI + 搜索逻辑）
├── precompute.py         # 🔧 指纹预计算脚本
├── pyproject.toml        # 📦 uv 依赖管理
├── uv.lock               # 📦 锁版本文件
│
├── data/                 # 📂 分子数据（原始文件）
│   ├── Sample.sdf        # SDF 格式，100 个药物分子
│   └── Sample.smi        # SMILES 格式
│
├── cache/                # ⚡ 预计算缓存（由 precompute.py 生成）
│   ├── metadata.pkl      # 分子元数据（名称、SMILES、二进制 Mol、属性）
│   ├── smiles_index.pkl  # Canonical SMILES → 索引映射
│   ├── substruct_lib.pkl # RDKit SubstructLibrary 对象
│   ├── fp_morgan.npz     # Morgan (ECFP4) 指纹，2048-bit
│   ├── fp_rdkit.npz      # RDKit 指纹，2048-bit
│   ├── fp_maccs.npz      # MACCS Keys 指纹，167-bit
│   ├── fp_atompairs.npz  # Atom Pairs 指纹，2048-bit
│   └── fp_torsions.npz   # Topological Torsions 指纹，2048-bit
│
├── lib/                  # 📚 RDKit 工具库
│   ├── RDKitUtil.py
│   └── MiscUtil.py
│
├── test_basic.py         # ✅ 基础功能测试
└── test_cache.py         # ✅ 缓存正确性 + 性能测试
```

---

## 快速开始

### 环境要求

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) 包管理器

### 安装与运行

```bash
# 1. 进入项目目录
cd streamlit_app

# 2. 安装依赖（uv 会自动创建虚拟环境）
uv sync

# 3. 预计算指纹缓存（首次运行或更换数据后）
uv run python precompute.py --input data/Sample.sdf --cache-dir cache/

# 4. 启动应用
uv run streamlit run app.py

# 5. 运行测试
uv run python test_basic.py
uv run python test_cache.py
```

### 依赖列表

| 包 | 版本 | 用途 |
|----|------|-----|
| `streamlit` | 1.54+ | Web UI 框架 |
| `rdkit` | 2025.9+ | 化学信息学核心 |
| `numpy` | 2.4+ | 向量化指纹计算 |
| `pillow` | 12+ | 分子图像处理 |
| `tqdm` | 4+ | 预计算进度条 |
| `pandas` | 2.3+ | Streamlit 依赖 |

---

## 架构设计

### 数据流

```
┌─────────────────────────┐
│   SDF / SMILES 文件      │
│   (原始分子数据)          │
└──────────┬──────────────┘
           │ precompute.py
           ▼
┌─────────────────────────┐
│   cache/ 目录            │
│   ├─ metadata.pkl       │  ← 分子元数据 + 二进制 Mol
│   ├─ smiles_index.pkl   │  ← 精确匹配索引
│   ├─ substruct_lib.pkl  │  ← 子结构搜索库
│   └─ fp_*.npz           │  ← 指纹矩阵 (N × bits)
└──────────┬──────────────┘
           │ app.py (启动时加载)
           ▼
┌─────────────────────────┐
│   MoleculeDatabase      │  ← 内存中的数据库对象
│   (缓存感知)             │
└──────────┬──────────────┘
           │ 用户输入查询
           ▼
┌─────────────────────────┐
│  search_exact()         │  O(1) 字典查找
│  search_substructure()  │  SubstructLibrary.GetMatches()
│  search_similarity()    │  NumPy 向量化计算
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  结果展示 (卡片网格)      │
│  + SDF 下载              │
└─────────────────────────┘
```

### 核心类：`MoleculeDatabase`

位于 `app.py` 第 93–217 行，是整个搜索系统的数据层：

```python
class MoleculeDatabase:
    metadata: list[dict]       # 分子元数据
    mols: list[Mol]            # RDKit 分子对象
    smiles_index: dict         # SMILES → 索引（精确匹配）
    substruct_lib: SubstructLibrary  # 子结构搜索库
    fp_cache: dict[str, np.ndarray]  # 指纹类型 → NumPy 矩阵
    cached: bool               # 是否使用缓存
    size: int                  # 分子数量
```

**加载方式（优先级由高到低）：**

1. `MoleculeDatabase.load_from_cache(cache_dir)` — 加载预计算缓存 ⚡
2. `MoleculeDatabase.load_sdf(file_path)` — 直接读 SDF 文件（无缓存）
3. `MoleculeDatabase.load_smi(file_path)` — 直接读 SMILES 文件（无缓存）
4. `MoleculeDatabase.load_upload(uploaded_file)` — 用户上传的文件

---

## 更新分子数据库

### 场景 1：替换为新的 SDF 文件

```bash
# 1. 将新文件放入 data/ 目录
cp /path/to/new_database.sdf data/Sample.sdf

# 2. 重建缓存（旧缓存会被覆盖）
uv run python precompute.py --input data/Sample.sdf --cache-dir cache/

# 3. 重启应用（如果正在运行）
# Streamlit 会自动检测文件变化并重新加载
```

### 场景 2：使用 SMILES 文件（.smi / .txt）

SMILES 文件格式要求：
- **第一列**：SMILES 字符串
- **第二列**：分子名称（可选）
- **分隔符**：空格或 Tab
- **第一行**：可以是表头（含 "SMILES" 或 "Name" 会被自动跳过）

```
SMILES Name
CC(=O)Oc1ccccc1C(=O)O Aspirin
Cn1c(=O)c2c(ncn2C)n(C)c1=O Caffeine
```

```bash
uv run python precompute.py --input data/molecules.smi --cache-dir cache/
```

### 场景 3：使用 CSV 文件

目前 `precompute.py` 的 CSV 支持较简单（按空格/Tab 分割）。如果你的 CSV 是标准逗号分隔格式，需要修改 `precompute.py` 中的 `load_molecules()` 函数：

**修改位置**：`precompute.py` 第 66–115 行

```python
# 在 load_molecules() 函数的 elif 分支中，替换简单解析逻辑：
import csv

elif ext in (".csv",):
    with open(input_path, "r") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(tqdm(reader, desc="Reading CSV")):
            smiles_str = row.get("SMILES") or row.get("smiles") or row.get("canonical_smiles")
            name = row.get("Name") or row.get("name") or f"Mol_{idx + 1}"
            if not smiles_str:
                continue
            mol = Chem.MolFromSmiles(smiles_str)
            if mol is None:
                continue
            mols.append({
                "name": name,
                "smiles": smiles_str,
                "mol": mol,
                "props": {k: v for k, v in row.items() if k.lower() not in ("smiles", "name")},
            })
```

### 场景 4：增量更新（追加分子）

当前版本不支持增量更新，每次需要全量重建缓存。如果需要增量（append），可以：

1. 合并新旧 SDF 文件
2. 重新运行 `precompute.py`

### 注意事项

- 重建缓存后必须重启 Streamlit 应用（`st.cache_resource` 会缓存旧数据）
- 数据文件和缓存文件要一一对应，避免不匹配
- 建议在 `cache/` 下记录数据源哈希值（未来改进点）

---

## UI 修改指南

### 文件结构

`app.py` 的代码按以下区域组织（用注释分隔）：

```
第   1–  42 行  # 导入 & 页面配置
第  43–  89 行  # 常量定义（指纹类型、Demo 分子等）
第  90– 217 行  # MoleculeDatabase 类
第 218– 287 行  # 指纹 & 相似度计算函数
第 288– 410 行  # 搜索函数（exact / substructure / similarity）
第 411– 454 行  # 显示辅助函数（图片生成、SDF 导出）
第 455– 535 行  # CSS 样式
第 536– 545 行  # 页面头部
第 546– 622 行  # 侧边栏（搜索类型、参数、数据集选择）
第 623– 668 行  # 主区域：查询输入 + 预览
第 669– 825 行  # 搜索执行 + 结果展示
第 826– 839 行  # 页脚
```

### 常见 UI 修改

#### 1. 修改页面标题和主题色

**文件**: `app.py` 第 34–42 行（页面配置）和第 457–468 行（CSS .main-header）

```python
# 页面配置
st.set_page_config(
    page_title="你的标题",    # 浏览器标签页标题
    page_icon="🧪",          # 浏览器标签页图标
    layout="wide",            # wide | centered
)
```

```css
/* 修改头部渐变色 */
.main-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0d9488 100%);
    /* 三个颜色点：深色开始 → 中间色 → 强调色 */
}
```

#### 2. 添加新的搜索类型

1. 在侧边栏 radio 添加选项（第 553 行）：
```python
search_type = st.radio(
    "Select search type",
    ["Exact", "Substructure", "Similarity", "YourNewType"],  # 新增
)
```

2. 实现搜索函数（在第 288–410 行区域新增）：
```python
def search_your_new_type(query_mol, db: MoleculeDatabase) -> list[dict]:
    results = []
    # 你的搜索逻辑
    return results
```

3. 在搜索执行区域调用（第 697 行附近）：
```python
elif search_type == "YourNewType":
    results = search_your_new_type(query_mol, db)
```

#### 3. 修改结果卡片布局

**文件**: `app.py` 第 758–810 行

当前布局是每行 4 列的卡片网格。关键参数：

```python
cols_per_row = 4  # 第 758 行，修改每行显示的分子数
```

卡片的 HTML 模板在第 784–803 行（`result-card` 相关的 HTML）。你可以：
- 添加更多分子属性到卡片中
- 调整图片尺寸（`size=(280, 200)` 在第 762 行）
- 修改 CSS 中的 `.result-card` 样式（第 476–495 行）

#### 4. 添加新的指纹类型

1. 在常量中添加（第 47–53 行）：
```python
FINGERPRINT_TYPES = {
    # ... 现有的 ...
    "Your Fingerprint": "your_fp_name",
}

FP_SIZES = {
    # ... 现有的 ...
    "your_fp_name": 1024,  # 位数
}
```

2. 在 `FP_GENERATORS` 中注册生成器（第 65–70 行）

3. 在 `precompute.py` 中同步更新 `FP_SIZES` 和 `FP_GENERATORS`

4. 重新运行 `precompute.py` 重建缓存

#### 5. 添加新的相似性度量

在 `app.py` 第 73–78 行添加：

```python
SIMILARITY_METRICS = {
    # ... 现有的 ...
    "Your Metric": "your_metric",
}
```

然后在第 278–286 行的 `BULK_SIMILARITY_FN` 中添加对应的向量化函数：

```python
def bulk_your_metric_numpy(query_fp, db_fps):
    # 实现向量化计算，输入输出格式参考 bulk_tanimoto_numpy
    pass

BULK_SIMILARITY_FN["your_metric"] = bulk_your_metric_numpy
```

#### 6. 添加 Demo 查询分子

在第 81–88 行的 `DEMO_QUERIES` 字典中添加：

```python
DEMO_QUERIES = {
    # ... 现有的 ...
    "你的分子名": "SMILES_STRING",
}
```

#### 7. 修改 CSS 样式

所有自定义样式在第 457–535 行的 `<style>` 块中。主要的 CSS 类：

| CSS 类 | 用途 | 位置 |
|--------|------|------|
| `.main-header` | 页面顶部渐变头 | 第 460 行 |
| `.query-card` | 查询分子预览卡片 | 第 473 行 |
| `.result-card` | 搜索结果分子卡片 | 第 480 行 |
| `.mol-name` | 分子名称文字 | 第 495 行 |
| `.mol-smiles` | SMILES 文字（等宽字体） | 第 500 行 |
| `.sim-badge` | 相似度分数标签 | 第 507 行 |
| `.stats-bar` | 搜索结果统计栏 | 第 514 行 |
| `.cache-badge` | 缓存状态标签 | 第 525 行 |

---

## 核心模块详解

### `precompute.py` — 预计算脚本

| 函数 | 功能 | 输出 |
|------|------|------|
| `load_molecules(path)` | 读取 SDF/SMI 文件 | `list[dict]`，每个 dict 含 name/smiles/mol/props |
| `save_metadata(mols, dir)` | 保存分子元数据（含二进制 Mol） | `metadata.pkl` |
| `build_smiles_index(mols, dir)` | 构建 SMILES → 索引映射 | `smiles_index.pkl` |
| `build_substruct_library(mols, dir)` | 构建 SubstructLibrary | `substruct_lib.pkl` |
| `precompute_fingerprints(mols, dir)` | 计算 5 种指纹并保存 | `fp_*.npz` |

### `app.py` — 搜索函数

| 函数 | 输入 | 有缓存时的策略 | 无缓存时的策略 |
|------|------|---------------|---------------|
| `search_exact()` | 查询 Mol + DB | 字典 O(1) 查找 | 线性扫描 O(N) |
| `search_substructure()` | 查询 Mol + DB | SubstructLibrary.GetMatches() | 逐分子 HasSubstructMatch() |
| `search_similarity()` | 查询 Mol + DB + FP 类型 + 度量 + 阈值 | NumPy 矩阵运算 | 逐分子计算 |

### 向量化相似度计算

以 Tanimoto 为例（`bulk_tanimoto_numpy`）：

```python
# query_fp: shape (bits,)  —— 查询分子的指纹
# db_fps:   shape (N, bits) —— 数据库所有分子的指纹矩阵

intersection = db_fps @ query_fp           # 矩阵乘法，一次算出所有交集
count_q = query_fp.sum()                   # 查询分子的 on-bit 数
count_d = db_fps.sum(axis=1)               # 每个数据库分子的 on-bit 数
union = count_q + count_d - intersection
similarity = intersection / union          # 全部 N 个相似度，一行搞定
```

---

## 性能与扩展

### 当前性能基准（100 分子）

| 操作 | 耗时 |
|------|------|
| 预计算全部缓存 | 0.4 秒 |
| 相似性搜索（缓存） | 0.13 毫秒 |
| 相似性搜索（实时计算） | 5.06 毫秒 |
| **加速比** | **37.7x** |

### 扩展到 100 万分子

| 项目 | 预估 |
|------|------|
| 预计算时间 | ~1 小时 |
| 缓存磁盘占用 | ~2 GB |
| 内存占用 | ~2 GB |
| 相似性搜索耗时 | ~100 毫秒 |

### 进一步优化思路

1. **内存映射 (mmap)** — 对 `.npz` 文件使用 `np.load(mmap_mode='r')`，减少内存占用
2. **多进程预计算** — `precompute.py` 可用 `multiprocessing.Pool` 并行计算指纹
3. **增量缓存** — 记录数据源 hash，只重算新增分子
4. **近似最近邻 (ANN)** — 对 100 万 + 规模，可集成 Faiss 或 Annoy 做近似搜索
5. **数据库后端** — 大规模部署可考虑将指纹存入 PostgreSQL（RDKit Cartridge）

---

## 常见问题

### Q: 缓存和数据文件不匹配怎么办？

删除 `cache/` 目录并重新运行 `precompute.py`：
```bash
rm -rf cache/
uv run python precompute.py --input data/Sample.sdf --cache-dir cache/
```

### Q: 应用没有加载最新的缓存？

Streamlit 的 `@st.cache_resource` 会缓存数据库对象。重启应用即可：
```bash
# 停止运行中的 Streamlit 进程，然后重新启动
uv run streamlit run app.py
```

### Q: 如何添加更多属性列到搜索结果中？

分子属性存储在 `metadata.pkl` 的 `props` 字段中。修改结果卡片的 HTML 模板（`app.py` 第 784–803 行）来显示额外属性。

### Q: SubstructLibrary 搜索结果和线性扫描不一致？

SubstructLibrary 使用 Pattern Fingerprints 进行预筛选，可能在极少数边界情况下漏掉匹配。如果需要 100% 准确，可在 `search_substructure()` 中强制使用线性扫描模式。

### Q: 如何在没有 uv 的环境部署？

```bash
# 用 pip 安装依赖
pip install streamlit rdkit-pypi pillow tqdm numpy pandas

# 直接运行
streamlit run app.py
```
