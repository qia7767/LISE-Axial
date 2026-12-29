# LISE-Axial v0.1.0-alpha.1

Independent research preview derived from [LISE-HPC](https://github.com/qia7767/lise-hpc) (base 26992f0) and [LANL/LISE](https://github.com/lanl/LISE/tree/89dfb2ab8456179ad6b97fb6669571799b2bd4f4). See LICENSE for copyright and BSD-3-Clause terms. No upstream endorsement is implied.

## Quick start · 二维快速验证

Linux CPU, Python 3, NumPy and SciPy. Use an isolated environment. Run from the extracted project root. Output directories must be new.

~~~bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python check.py
python LISE-Axial/run.py --input LISE-TESTS/O20/Axial/gpv.in --out runs/o20
python LISE-Axial/survey.py LISE-TESTS/survey/F18-multi.json runs/F18.json
~~~

The first run produces summary.json and time traces. The second ranks converged candidates in the supplied signed Ω list. A successful solve is not evidence of basis convergence. Use a separate process per input card. CUDA support requires a compatible CuPy installation, NVIDIA driver and CUDA libraries. CPU tests need no GPU.

## 发布范围

- 主入口 run.py 求解柱坐标轴对称 HFB 和小振幅含时响应。nr dr nz dz 定义径向点数、径向格距、轴向点数及轴向格距。半径 nr×dr，全长 nz×dz。径向外壁为硬壁，周期选项仅适用于轴向。默认 legacy 正则化。
- 快速卡 gpv.in 用于回归。static.in 是 ²⁰O 较细网格静态卡，计算成本较高。完整格距扫描与长时计算不属于默认测试。
- survey.py 的阻塞、等填充、近简并投影及轴对称四极扫描为研究功能。F18-multi.json 按给定分支试算，不能保证全局基态。impact.py 和 fragments.py 提供正碰与碎片候选分析。
- GPU 常驻计算、跨构型批处理和新积分器均为实验功能，显存受并发和内存池影响。不要将小算例计时外推为加速比。
- 非中心碰撞需要额外方位模式或三维完整壳层。dual.py 的双中心基底未通过 Jy 守恒。完整壳层仍有初态误差和步长限制。这些轨迹不能作为已收敛的物理截面预测。
- 不包含原三维 C/CUDA 工程和服务器环境。validation 中只带回归所需记录及双核示例源态。已知限制见 [RELEASE.md](RELEASE.md)。

Report problems with the input card, Python/NumPy/SciPy versions, CPU/GPU model and convergence log. Remove private paths before sharing logs.
