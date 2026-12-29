# LISE-Axial

**[下载 v0.1.0 正式版 ZIP](https://github.com/qia7767/LISE-Axial/releases/download/v0.1.0/LISE-Axial-0.1.0.zip)** · [SHA-256 校验文件](https://github.com/qia7767/LISE-Axial/releases/download/v0.1.0/LISE-Axial-0.1.0.zip.sha256) · [发布说明](https://github.com/qia7767/LISE-Axial/releases/tag/v0.1.0) · [English](README.md)

LISE-Axial 是用 Python 编写的轴对称核结构与动力学求解器，在柱坐标下求解 Hartree–Fock–Bogoliubov（HFB）方程。首次使用建议从 ²⁰O 算例开始，先求静态初态，再观察中子配对激发后的含时响应。CPU 算例只需 Python、NumPy 和 SciPy，无需显卡或编译 C/CUDA 程序。

压缩包包含求解器、输入卡、测试和精选参考数据。解压后，在包含 `check.py` 的目录打开终端。也可以用 `git clone --branch v0.1.0 https://github.com/qia7767/LISE-Axial.git` 获取相同版本。

## 安装与验证

主要验证环境为 Linux CPU 双精度计算。以下命令会创建独立 Python 3 环境并运行 31 项 CPU 测试，各组应以 `OK` 结束。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python check.py
```

## 运行算例

### 1. ²⁰O 配对响应

```bash
python LISE-Axial/run.py --input LISE-TESTS/O20/Axial/gpv.in --out runs/o20
```

[快速输入卡](LISE-TESTS/O20/Axial/gpv.in)使用 4 × 8 网格，格距 1.25 fm，计算区域半径 5 fm、轴向长度 10 fm。正、负、零激发各演化 8 步。每张输入卡请单独启动进程，重复运行时请换用新的输出目录。

| `runs/o20/` 中的文件 | 核对内容 |
|---|---|
| `summary.json` | 网格、计算后端、迭代次数、末次残差与能量 |
| `scf.csv` | 各次自洽迭代的能量、粒子数与场残差 |
| `density.csv` 和 `static.npz` | 空间密度和静态初态 |
| `plus.dat`、`minus.dat`、`zero.dat` | 时间、粒子数、配对观测量、FX、FY 和能量 |

本次发布前的 CPU 复核中，静态求解经过 33 次迭代，末次场残差约为 6.37 × 10⁻⁸。数值库不同可能导致结果略有差异。这个小算例用于检查计算流程，提取物理谱还需要更长时间的演化和收敛性研究。

### 2. ¹⁸F 构型扫描

```bash
mkdir -p runs
python LISE-Axial/survey.py LISE-TESTS/survey/F18-multi.json runs/F18.json
```

查看 `runs/F18.json` 中的 `trials`、`best`、`efa` 和 `scan`。[输入卡](LISE-TESTS/survey/F18-multi.json)限定了参与比较的阻塞构型。比较能量前请逐项检查错误记录。最低能量只代表本次收敛候选中的最小值，无法保证找到全局基态。

## 更多计算

| 任务 | 入口 |
|---|---|
| 更细网格的静态计算 | [²⁰O 静态输入卡](LISE-TESTS/O20/Axial/static.in)和 [run.py](LISE-Axial/run.py) |
| 阻塞、等填充与形变扫描 | [survey.py](LISE-Axial/survey.py) 和[扫描输入卡](LISE-TESTS/survey) |
| 轴向正碰与碎片候选分析 | [impact.py](LISE-Axial/impact.py)、[fragments.py](LISE-Axial/fragments.py) 和[碰撞算例](LISE-TESTS/impact) |

径向外壁为硬壁，周期边界仅适用于轴向。默认正则化方案为 `legacy`。计算不同核素时，应分别核查盒尺寸、格距、正则化和时间步长的影响。

**适用范围**　CUDA 需要匹配的 CuPy、NVIDIA 驱动和 CUDA 库。GPU 批处理和非中心碰撞仍处于实验阶段。双中心基底未通过角动量 Jy 守恒检查，碎片识别也受阈值和边界影响。使用结果前请阅读[验证范围与已知限制](RELEASE.md)。

## 来源与反馈

项目源自 [LISE-hpc 的 26992f0 提交](https://github.com/qia7767/LISE-hpc/commit/26992f0a5a8875198e8e07f2272ad6f0324d2be3)和 [LANL/LISE](https://github.com/lanl/LISE/tree/89dfb2ab8456179ad6b97fb6669571799b2bd4f4)。[三维 C/CUDA 求解器](https://github.com/qia7767/LISE-hpc)单独发布。版权声明和 BSD-3-Clause 条款见 [LICENSE](LICENSE)。本项目独立维护。

[提交问题](https://github.com/qia7767/LISE-Axial/issues)时请附输入卡、软件版本、硬件型号和收敛日志，分享前请去除主机名和私人路径。
