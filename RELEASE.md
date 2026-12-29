# LISE-Axial v0.1.0

The first regular release retains the solver, test suite and reference data from v0.1.0-alpha.1. It adds bilingual setup instructions and worked examples. The primary target is Linux CPU with FP64. The API may change. GPU acceleration, off-axis dynamics and new integrators remain experimental.

## 验证范围与已知限制

本次正式版沿用预览版的求解器、测试和参考数据，更新了中英文使用说明。主要验证平台为 Linux CPU、FP64。版本号不代表 API 已稳定或所有体系均已达到物理收敛。

|功能|证据和边界|
|---|---|
|轴对称静态 HFB、时变小振幅响应|提供 ²⁰O 快速测试、正交性和变分检查。有限盒与正则化仍需逐核验证。|
|奇核与双奇核、形变扫描|¹⁹O、¹⁸F 和偶偶氧核数值回归。限定构型及轴对称路径。|
|轴向正碰与碎片|包含归档回归样本。识别的是碎片候选，仍受阈值和边界影响。|
|GPU|¹⁶O、²⁰O、¹⁸F 指定算例通过 CPU 对照。依赖特定 CUDA 环境，资源消耗随网格显著变化。|
|旋转、涡旋、非中心碰撞|研究原型。双中心 Jy 失败，完整壳层 N≤7 在两例 240 fm/c 中数值守恒，N≤10 在 0.2 fm/c 出现过非有限值。|
|配对和形变结论|²⁰O 壳层配对隙尚未收敛。¹⁸F 包络仅在三个候选共同覆盖区间比较。|

本包分发 Python 研究代码和选定数据。上游版权及许可见 [LICENSE](LICENSE)。返回 [English](README.md) · [简体中文](README.zh-CN.md)。
