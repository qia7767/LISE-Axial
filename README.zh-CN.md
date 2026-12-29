# LISE-Axial

[English](README.md) · **简体中文**

**[下载预览版 v0.1.0-alpha.2 ZIP](https://github.com/qia7767/LISE-Axial/releases/download/v0.1.0-alpha.2/LISE-Axial-0.1.0-alpha.2.zip)** · [SHA-256](https://github.com/qia7767/LISE-Axial/releases/download/v0.1.0-alpha.2/LISE-Axial-0.1.0-alpha.2.zip.sha256) · [发布说明](https://github.com/qia7767/LISE-Axial/releases/tag/v0.1.0-alpha.2) · [正式版 v0.1.0](https://github.com/qia7767/LISE-Axial/releases/tag/v0.1.0) · Linux / Python / FP64

LISE-Axial 用于轴对称原子核的 Hartree–Fock–Bogoliubov（HFB）静态计算及含时演化（TDHFB）。程序在柱坐标 r、z 上计算，利用绕 z 轴的对称性按角动量投影 Ω 分块，适用于氧同位素基态、小振幅响应、阻塞态和轴向形变研究。

[快速开始](#快速开始) · [功能与验证](#功能与验证) · [输入卡](#输入卡) · [GPU 运行](#gpu-运行) · [幺正推进验证](#幺正推进验证) · [已知限制](#已知限制) · [许可证](LICENSE)

> 建议先用 CPU 完成 ²⁰O 快速测试。非中心碰撞会破坏轴对称性，仓库中的相关原型额外引入方位角模式或三维壳层基底。不要将这些算例的物理结论、用时或内存占用直接套用到二维求解器。

## 快速开始

在项目根目录运行。CPU 路径只需要 Python 3、NumPy 和 SciPy。GPU 是可选依赖。

~~~bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy scipy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
python -B LISE-Axial/run.py --input LISE-TESTS/O20/Axial/gpv.in --out runs/o20-gpv
python -B LISE-Axial/survey.py LISE-TESTS/survey/F18-multi.json runs/f18.json
~~~

1. [²⁰O 快速卡](LISE-TESTS/O20/Axial/gpv.in) 使用小盒，先做静态自洽，再演化零、正、负三支配对扰动。检查 `runs/o20-gpv/summary.json` 和 `scf.csv`。参考静态能量约 −138.147129 MeV，中子平均配对隙约 1.44682 MeV。这是该输入卡的数值回归值。
2. [¹⁸F 多分支卡](LISE-TESTS/survey/F18-multi.json) 分别试算中子和质子的两个准粒子序号。在 `runs/f18.json` 中检查 `trials` 的失败记录、`best`、`best_ranks`、`efa` 和 `scan`。本卡最低候选能量约 −115.775654 MeV。
3. 运行完整 CPU 检查。独立发布包使用 `python check.py`，开发仓库使用 `make check-axial PYTHON=python3`。预发布包已在独立解压目录通过 31 项测试。测试覆盖数值实现，不能替代网格、截断与时间步长收敛研究。

## 功能与验证

🟢 已在所列算例验证　🟡 有限验证　🟠 实验功能　⬜ 尚未实现

| 功能 | 状态 | 验证情况 |
|---|---|---|
| 二维 r–z 静态 HFB | 🟢 | ¹⁶O、²⁰O 自洽迭代、粒子数与残差检查 |
| 轴对称约化 | 🟢 | ²⁰O 共同圆柱谱空间中，与显式保留方位角的计算一致 |
| 独立径向和轴向网格 | 🟢 | 等距与非等距输入、基函数正交性和动能检查 |
| SeaLL1 场及自旋轨道项 | 🟢 | 动能、体积、表面、库仑、配对、时间偶奇场的数值检查 |
| 边界与正则化 | 🟡 | ²⁰O 硬壁、轴向周期和三种配对方案对照 |
| 含时小振幅响应 | 🟢 | GPV 正负扰动与零扰动、时间步长回归 |
| 轴对称外场 | 🟡 | 多极激发、高斯脉冲和表格插值，限保持轴对称的场 |
| 单奇核阻塞与等填充 | 🟢 | ¹⁹O、²¹O、¹⁷F、¹⁹F 的指定 Ω 算例 |
| 双奇核纯态与等填充 | 🟢 | ¹⁸F 中子和质子同时阻塞，CPU/GPU 候选能量对照 |
| 多分支搜索、近简并跟踪 | 🟡 | 给定 Ω 和序号范围，按相邻点波函数重叠选态，未做简并子空间平行输运 |
| 四极约束与形变曲线 | 🟡 | ¹⁶O、²⁰O、¹⁸F，偶偶核可求指定 Q20 的约束乘子 |
| 最低能量包络 | 🟡 | ¹⁸F 三个候选，仅比较各分支共同覆盖的 Q20 区间 |
| 轴向正碰与续算 | 🟡 | ¹⁶O+¹⁶O、²⁰O+²⁰O，含相对配对相位测试 |
| 碎片识别 | 🟡 | 含连通性、质量稳定性与阈值敏感性检查，输出为候选 |
| CUDA 常驻静态计算 | 🟢 | ¹⁶O、²⁰O、¹⁸F 六档网格与 CPU 交叉验证 |
| GPU 形变扫描与双流并发 | 🟡 | ¹⁸F 细网格 18 点，三个零约束候选经 CPU 复核 |
| 跨构型合并求谱 | 🟠 | 同维小块合并，等待与同步会影响性能 |
| 旋转与涡旋 | 🟠 | 限定对称性下的研究原型 |
| 非中心碰撞与指数推进 | 🟠 | 完整壳层及双中心对照。双中心基底的 Jy 守恒未通过 |
| 三轴势能面、任意非轴对称外场、多 GPU 协同 | ⬜ | 当前二维入口不支持 |

## 输入卡

[²⁰O 静态卡](LISE-TESTS/O20/Axial/static.in) 的网格部分如下，长度单位为 fm。

~~~text
nr 12
dr 0.75

nz 24
dz 0.75
~~~

`nr × dr` 是半径，`nz × dz` 是轴向全长。因此本卡直径和全长均为 18 fm。这里的格距用于定义谱空间，内部积分点数由积分规则确定。时间单位为 fm/c，能量单位为 MeV，角动量单位为 ℏ。

| 参数 | 含义与限制 |
|---|---|
| `N`、`Z` | 中子数、质子数。奇核阻塞请使用 survey.py 的 JSON 卡 |
| `boundary wall` | 径向外壁与 z 端面波函数为零。轴上取正则解 |
| `boundary periodic` | 仅 z 向周期，要求偶数 nz。径向仍为硬壁，库仑按孤立体系处理 |
| `regulator legacy` | 默认配对正则化，便于与历史基准比较 |
| `regulator cylinder` | 圆柱动量域。run.py 中 dr 与 dz 不相等时使用此项 |
| `regulator matched` | 自由配对响应匹配，要求 dr=dz、nz=2nr，详见[示例](LISE-TESTS/O20/Axial/matched.in) |
| `steps`、`dt` | steps=0 只做静态。改变截断后应复核步长 |
| `blocks`、`branches` | survey.py 中 0 为中子、1 为质子。整数 k 对应 Ω=k+½。branches 是每个 Ω 尝试的正能序号数量 |
| `lambda_abs` | 扫描 E+λQ20，Q20=∫(2z²−r²)ρ d³x。比较不同构型时统一 Q20，不能只对齐 λ |

静态精细网格运行示例：

~~~bash
python -B LISE-Axial/run.py --input LISE-TESTS/O20/Axial/static.in --out runs/o20-static
~~~

## GPU 运行

需要可用的 NVIDIA 驱动、与 CUDA 环境匹配的 CuPy 及其运行库。先验证设备可见，再启动计算。以下命令按单卡、独立进程运行。

~~~bash
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount())"
python -B LISE-Axial/survey.py LISE-TESTS/survey/F18-resident.json runs/f18-gpu.json resident
python -B LISE-Axial/batch_curve.py gpu smoke
~~~

[常驻扫描卡](LISE-TESTS/survey/F18-resident.json) 使用 18 fm 盒、1.5 fm 格距。`smoke` 仅测试四个小网格任务。省略它会使用[细网格批量卡](LISE-TESTS/survey/F18-batch.json)，显存和耗时显著增加。测试 `merge` 前请换用独立工作目录，避免命中已有输出。

### 资源参考

下表为 RTX PRO 4000 上的单个静态零约束任务。CPU 为共享服务器单线程。计时包含初始化和自洽求解，进程显存按时采样，可能漏掉瞬时峰值。

| 核 | nr dr nz dz | CPU RSS MiB | GPU 显存 MiB | GPU 秒 |
|---|---|---:|---:|---:|
| ¹⁶O | 12 0.75 24 0.75 | 1581 | 2306 | 466 |
| ²⁰O | 12 0.75 24 0.75 | 1580 | 2342 | 577 |
| ¹⁸F | 12 0.75 24 0.75 | 1580 | 2630 | 595 |

**单任务显存不能直接套用于整批扫描。** 早期 ¹⁸F 双流细网格主批次的进程显存采样峰值约 22.2 GiB，含内存池缓存。先检查可用显存。小矩阵上 CPU 可能更快。

### ¹⁸F 细网格批量性能

固定 `12 0.75 24 0.75`，三个零约束候选和一个非零约束点，共四个任务。CPU 用三个工作线程，GPU 两种模式在同一张 RTX PRO 4000 上依次独立运行。

| 后端 | 整批秒数 | 主机 RSS MiB | 显存 MiB | 最大 CPU 能差 MeV |
|---|---:|---:|---:|---:|
| CPU | 6542 | 3322 | — | — |
| GPU 普通双流 | 1765 | 1377 | 6654 | 1.31×10⁻¹² |
| GPU 跨构型合并 | 1784 | 1378 | 7006 | 1.31×10⁻¹² |

普通双流为默认。合并模式本次仅匹配到两次请求。该批次不代表完整 18 点扫描的峰值开销。复算可使用 `python -B LISE-Axial/batch_curve.py gpu bench`，附加 `merge` 可测合并模式。

## 幺正推进验证

在 N≤10 的完整振子壳层中，以步长 0.2 fm/c 推进 1,200 步，全程未加 Jy 约束。下表列出相对初态的最大绝对偏差。Jy 逐步记录，其他量每 10 步采样。

| 双核体系 | 最大 ΔJy (ℏ) | 最大 ΔE (keV) | 最大粒子数偏差 | 最大幂等误差 |
|---|---:|---:|---:|---:|
| ¹⁶O+¹⁶O | 3.83×10⁻⁵ | 0.553 | 3.50×10⁻¹² | 1.28×10⁻¹² |
| ²⁰O+²⁰O | 4.15×10⁻⁵ | 0.798 | 1.65×10⁻⁵ | 1.46×10⁻¹² |

![两种氧核的无约束长时间演化](validation/long240/stability.png)

[计算参数、原始轨迹和性能记录](validation/long240/README.md)。可用 `DUAL_METHOD=unitary` 选择指数中点法。保持广义密度幂等并不保证粒子数、能量和 Jy 严格守恒。以上是稳定性测试，未证明长轨迹的时间步长收敛。

## 已知限制

- 轴对称适用于绕 z 轴不变的密度和外场。非中心碰撞、倾斜转轴和三轴形变不能简单删除一个空间维度。
- 固定盒长再改变格距，并独立检查盒长、配对正则化、候选分支与时间步长。自洽残差小不代表物理量已经收敛。平均配对隙与最大局域配对隙应分别报告。
- ¹⁸F 包络只表示已搜索构型中的最低候选。独立求解的点可能发生换态，用于跟踪特定态时需检查重叠与占据。
- 完整壳层中的单核输入仍有截断误差。双核映射需复核质心、动量和内禀能量。N≤10 的 ¹⁶O 在 RK4、dt=0.2 fm/c 下出现过非有限值。幺正性本身不能保证能量及 Jy 的精度。
- `run.py` 要求新的输出目录。`survey.py` 会写入指定文件，批量入口可跳过已有 JSON。改变输入卡、后端或代码后请使用新目录。公开日志前移除主机名、私有路径等信息。

## 来源与引用

本项目独立开发，源自 [LISE-HPC](https://github.com/qia7767/lise-hpc) 的 26992f0 基线和 [LANL/LISE](https://github.com/lanl/LISE/tree/89dfb2ab8456179ad6b97fb6669571799b2bd4f4)。上游版权、BSD-3-Clause 条款及免责声明见 [LICENSE](LICENSE)。本项目未获上游机构背书。

发表数值结果时，请记录版本或提交号、完整输入卡、计算精度、软硬件环境及收敛判据，并引用实际使用的原始方法和软件。反馈问题时请附最小复现输入、预期结果和实际日志。

[版本说明](RELEASE.md)
