# 代码说明

所有脚本用 Python 3.11 运行（需要 numpy、scipy、numba），在 `src` 目录下执行。numba 的磁盘缓存不跟踪跨文件的依赖：修改 `relaxed_rigorous.py`、`poisson_core.py` 等被调用的模块之后，要先清除 `src/__pycache__` 中的缓存（或修改调用方文件）再运行，否则调用方仍会使用旧的编译结果（日志第 16 轮末）。数值结果写入 `../results/`。耗时按本机 16 核估计。表中的“轮次”指研究过程内部记录的轮次，仅供对照。

## 模型

全部计算都在 Robbins 问题的 Poisson 嵌入下进行，并换成缩放坐标 u = −ln(1−t)、y = (1−t)x：新点以强度 du dy 到达，过去的点按 dy/du = −y 衰减，在值为 y 的新点停下的条件期望名次为 1 + #{缩放值低于 y 的过去点} + y。模拟只精确跟踪缩放值低于 H 的"窗口"内的点，窗口上方的点在给定窗口历史时是强度 (e^u − 1) 的 Poisson 过程。

## 上界（规则 π₁ 及其变体）

| 文件 | 内容 | 轮次 |
|---|---|---|
| `poisson_core.py` | 窗口模拟器；无记忆规则的 A(b)、κ_b 及其积分；规则估值（无记忆规则、Meier–Sögner 规则、π₁ 及其参数化变体）；π₁ 与无记忆规则的配对估计 | 3–5 |
| `validate_rules.py` | 模拟器的验证：无记忆规则对照解析值、Meier–Sögner 规则、π₁ 随切换时刻 T 的变化（约 1 分钟） | 3–4 |
| `meier_sogner_exact.py` | Meier–Sögner 规则的半解析值、Tamaki 型规则的复算、该族的最优参数 | 3 |
| `finite_n_check.py` | 有限 n 个均匀观测、真实名次下 π₁ 与无记忆规则的配对比较（独立核对） | 4 |
| `run_upper_final.py` | π₁ 的最终运行（10⁹ 条路径，约 20 分钟） | 5 |
| `run_finite_n_final.py` | 有限 n 独立核对的加大版本（约 5 分钟） | 10 |
| `rollout.py` | π₁ 的滚动改进（内层模拟估计继续价值；结果是负面的） | 9 |

## 下界（对偶鞅方法）

| 文件 | 内容 | 轮次 |
|---|---|---|
| `a1_solver.py` | 一维截断问题 A₁ 与全截断问题的积分微分方程求解，给出 a₁ = 1.4624877 | 1、6 |
| `dual_bound.py` | 对偶鞅下界。最终结果来自 `dual_path_W`（T 处用松弛值 W 作终端项，`relaxed_value` 计算 W）与 `run_dual_W_paths`；`dual_path` 是前两次失败的尝试，其 mode 1 用于 A₁ 上的验证 | 6–10 |
| `dual_bound2.py` | 两分量近似值函数 φ = θ₁κ_b + θ₂κ_{b₂} 的试验版本（没有改进，不影响最终结果） | 11 |
| `test_dual_A1.py` | 对偶构造在 A₁ 上用精确值函数的验证 | 6 |
| `test_compensator.py` | 补偿项分段闭式公式与数值积分的对照 | 6 |
| `test_relaxed_value.py` | W 的常微分方程解与直接模拟的对照 | 7 |
| `dual_check_python.py` | 对偶下界的独立纯 Python 实现（原始坐标、直接计数、数值积分、solve_ivp），可多进程运行 | 7、8、10 |
| `test_dual_known_answer.py`、`test_dual_known_answer_fine.py` | 把所有计数截断为 min(·, m) 后，检验界不超过 a₁、a₂ | 8–9 |
| `scan_dual.py`（第一、二轮）、`scan_dual3.py`、`scan_dual4.py`、`scan_dual5.py`、`scan_dual6.py` | 试验种子上的参数扫描 | 7–11 |
| `stress_T.py` | 最终参数下对截断时刻 T = 3.5、4、4.5 的压力测试 | 11 |
| `run_lower_final.py`、`run_lower_final_all.sh` | 第 10 轮下界的最终运行：参数取自 `results/lower_final_params.json`；`python run_lower_final.py k` 运行第 k 批，`combine` 汇总；`.sh` 依次运行 20 批并汇总（约 50 分钟） | 10 |

第 12 轮起的第二版下界（终端项严格化、中点构形、新参数）：

| 文件 | 内容 | 轮次 |
|---|---|---|
| `fast_process.py` | 让当前进程不受 Windows 节能限速（EcoQoS）影响；所有新脚本开头调用 | 12 |
| `relaxed_rigorous.py` | 终端松弛问题值 w(0) 的严格下界：单步不等式 w(s_k) ≥ ∫₀^b exp(−h m_k(w)) dw 的闭式计算，对任何网格成立，无需余量 | 12 |
| `test_relaxed_rigorous.py` | 单步积分闭式与数值积分的对照；严格值随步长收敛到 RK4 值 | 12 |
| `dual_bound_v2.py` | 第二版对偶下界：T 之前与 `dual_bound.dual_path_W` 相同，终端项用三级网格的严格 W；可选的中点构形参数 λ 与随时刻变化的系数表 | 12–14 |
| `test_dual_v2_known_answer.py`、`test_dual_v2_known_answer_big.py`、`test_dual_v2_lam.py` | 新旧代码逐路径对照；截断问题 A₁、A₂ 的已知答案检验（含中点构形） | 12–13 |
| `scan_dual_v2.py`、`scan_paired.py` | 试验种子上的参数扫描（每组 20.48 万条路径）与配对差 | 13–14 |
| `scan_dual_tables.py` | 把回归得到的随时刻变化的系数表用于对偶鞅（三次尝试都不如常数系数） | 14 |
| `run_lower_final_v2.py`、`run_lower_final_v2_all.sh` | 第二版下界的最终运行：参数取自 `results/lower_final_v2_params.json`，第 k 批种子 9000011 + 1009k；`.sh` 依次运行 40 批并汇总，`combine` 给出批间 t 与批间自助法下界（约 2.5 小时） | 14 |
| `finite_n_dual.py` | 有限 n 原始问题上的对偶下界（独立实现，不用 Poisson 嵌入，终端为精确离散动态规划；Sonnet 子代理编写，经审读） | 15 |

## 第二版上界（近似策略迭代）

| 文件 | 内容 | 轮次 |
|---|---|---|
| `regress_pi1.py` | 沿规则的路径回归继续价值（以无记忆规则作控制变量的响应），按时段累加正规方程；可用于 π₁ 或任意表格规则 | 14 |
| `pi2_rule.py` | 表格规则"L < β₀(u) + β₁(u)·S_b(c ∪ {y}) 时停止"的模拟，同一路径上同时运行 π₁ 与无记忆规则 | 14 |
| `policy_iteration.py` | 近似策略迭代 π₁ → π₂ → π₃ → π₄，每步在试验种子上与 π₁ 配对比较（约 3 分钟） | 14 |
| `run_upper_final_v2.py` | π₄ 的最终评估：40 批、共 4.096×10⁹ 条路径，`combine` 汇总（约 15 分钟） | 14 |

## 其他

`oneoff_checks.py` 汇集日志中最初由临时脚本得到的几组数字（π₁ 的 δ 与 b 扫描、贪心规则、滚动改进、对偶的前两次尝试、第三次尝试的诊断），使用原来的种子和路径数；加 `--quick` 只运行 1% 的路径，用于检查脚本能否运行。

## 复现主要结论

第一版（凌晨）：

```
python validate_rules.py
python meier_sogner_exact.py
python run_upper_final.py
python test_dual_known_answer.py
bash run_lower_final_all.sh
```

第二版（白天）：

```
python test_relaxed_rigorous.py
python test_dual_v2_known_answer.py
python test_dual_v2_known_answer_big.py
python test_dual_v2_lam.py
python policy_iteration.py
for k in $(seq 0 39); do python run_upper_final_v2.py $k; done; python run_upper_final_v2.py combine
bash run_lower_final_v2_all.sh
python finite_n_dual.py
```
