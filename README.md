# HASGO Fig. 2a 风格的 Pd–O 表面优化

用同一个 MACE 势函数，比较不同搜索算法能把 **Pd–O 表面结构的能量降到多低**。输入是表面结构、势函数权重和一份 TOML 参数文件；输出是**能量曲线、最优结构和各算法的评价次数**。

这是参考 HASGO 论文 Fig. 2a 的独立复跑项目。它从新的初始种群开始实际计算，不使用原图数字描点，也不承诺逐点复现原图。

## 1. 先在 CPU 上跑出第一张图

需要 Git 和 Python 3.11 或以上。以下是 Linux 终端命令：

```bash
git clone https://github.com/nanoparticals/hasgo-fig2a.git
cd hasgo-fig2a
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python main.py --config examples/smoke.toml
```

完成后打开 **`runs/smoke/fig2a.png`**；作图数据在同目录的 `curves.csv`。这一步用合成目标函数确认 GA、PSO、ABC 和 ACOR 能跑通，不需要 GPU、MACE 权重或外部结构文件。纵轴是测试分数，不是物理能量。重跑时加 `--out runs/smoke-repeat`，程序不会覆盖已有结果目录。

## 2. 再运行真正的 MACE 能量计算

在 GPU 计算节点装好与 CUDA 驱动兼容的 PyTorch，然后用 **HS 和 GA 各跑 3 轮**做检查：

```bash
python -m pip install -e '.[mace]'
python main.py --config examples/fig2a.toml --epochs 3 --algorithms HS GA --out runs/mace-pilot
```

首次运行会按需下载公开的 Pd–O 示例结构、MACE-OMAT 权重和固定版本的 HASGO DevHS 源码。已有本地文件时，可分别用 `--structure`、`--model`、`--hs-source` 指定路径；DevHS 源码必须匹配下文的固定版本。没有 GPU 时，可以加 `--device cpu` 做短检查。默认不加 D3；如需启用，先安装 `.[mace,d3]`，再加 `--d3`。

短跑确认有通过结构检查的候选后，再启动完整对比：

```bash
python main.py --config examples/fig2a.toml
```

[正式配置](examples/fig2a.toml)启用 HS、BBO、GA、GWO、WOA、IGWO、PSO、MVO、ABC、ACOR，共 10 种算法。默认每种 **500 轮、20 个初始候选**，随机种子 **12345**，DevHS 带宽 **0.05**。命令行参数优先于配置文件。比如只想看 GA 和 ABC，就加 `--algorithms GA ABC`。

**怎么看图？** 每条曲线记录截至当前轮找到的最低能量，减去共享初始种群的最低合格能量。曲线从 0 开始，越往下代表找到的结构能量越低。**同样跑 500 轮，各算法调用评价器的次数未必相同**；比较搜索效率时也看 `calls`。如果 `failures.json` 提示初始种群没有合格结构，先查松弛是否收敛，不要用惩罚分数作对比。

## 3. 工作流与代码入口

```text
读取配置 → 建立表面和一批共享起点
          → 搜索算法提出新坐标 → ASE + MACE 松弛并打分
          → 更新最佳候选 → 下一轮
          → 保存结构、曲线和运行记录
```

| 想改什么 | 从哪里看 |
| --- | --- |
| 从命令行启动、串起工作流 | [main()](hasgo_fig2a/main.py)，也可直接运行根目录的 [main.py](main.py) |
| 轮数、种群大小、随机种子等参数 | [read_config()](hasgo_fig2a/config.py) |
| 表面、初始种群和 MACE 计算器 | [build_model() / build_calculator()](hasgo_fig2a/model.py) |
| 候选结构如何松弛、接受或拒绝 | [build_energy_evaluator()](hasgo_fig2a/evaluator.py) |
| MEALPY 如何提案和更新种群 | [build_optimizer() / run_evolution()](hasgo_fig2a/evolution.py) |
| 如何从结果画图 | [plot()](hasgo_fig2a/plotting.py) |

## 4. 输出文件与验证范围

| 文件 | 里面是什么 |
| --- | --- |
| `fig2a.png`、`fig2a.pdf`、`curves.csv` | 对比图与逐轮原始数据 |
| `<算法>_best.extxyz` | MACE 运行中找到的最低能量合格结构；CPU 小测试不写这个文件 |
| `<算法>_stats.json` | 评价次数、拒绝次数、严格收敛次数、实际轮数 |
| `run.json`、`starting_solutions.npy` | 运行参数、依赖版本、输入文件哈希、共享初始坐标 |
| `failures.json` | 配置准备或算法执行阶段记录到的失败 |

ASE 松弛的停止阈值默认是 **0.10 eV/Å**；为沿用先前脚本的接受标准，最终最大原子力不超过 **0.20 eV/Å** 的结构可通过力检查。因此，**通过评价器和严格收敛是两项不同的统计**。

已验证：固定起点和种子，10 种算法各跑 3 轮，新旧脚本的 40 条合成目标记录一致；真实 MACE 权重已在 Pd₆₄O₁₂ 上完成一次能量和力检查。**未运行完整的 500 轮物理计算。** 公开示例表面、独立初始种群及只用松弛后的能量打分，是本项目的设定；论文所用的完整初始种群和所有算法配置没有核验。

本地回归测试：`python -m unittest discover -s tests -v`。

## 参考与许可

- Chen & Cao, *Journal of Chemical Theory and Computation*，[论文 DOI：10.1021/acs.jctc.6c01917](https://doi.org/10.1021/acs.jctc.6c01917)；[原版 HASGO 固定提交](https://github.com/Fil-end/HASGO/tree/5ba3522dd0f90725a2b005188e21721b6360f0e4)。DevHS 的 0.05 带宽参照[作者预印本的算法说明](https://arxiv.org/html/2606.07396v1)。
- 其余算法来自 [MEALPY 3.0.3](https://github.com/thieu1995/mealpy/tree/v3.0.3)。ACOR 是连续蚁群实现；各类和默认参数未假定与论文一一对应。
- 本项目代码采用 [MIT 许可](LICENSE)。不随仓库分发第三方模型、数据和源码；使用时请遵守各自条款。
