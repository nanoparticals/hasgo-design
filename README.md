# HASGO Fig. 2a 风格的 Pd–O 表面优化

用同一批 Pd–O 表面起点、同一个能量评价器，对比 HS、GA、PSO、ABC 等 10 种搜索算法。默认输出能量曲线、最优结构和每种方法的评价次数。这个项目是独立实现，**不是论文原始脚本或 Fig. 2a 的逐点复现**。

## 先跑一个三轮小测试

Python 3.11 或以上。无需 GPU、模型权重或外部结构文件。

```bash
python -m pip install -e .
python main.py --config examples/smoke.toml
```

看 `runs/smoke/fig2a.png` 和 `curves.csv`。这是合成目标函数，数值不是 eV。重新运行时指定一个新输出目录，例如 `--out runs/smoke-repeat`，以免覆盖旧结果。

## 用 MACE 算真实模型的能量和力

在带 CUDA 的计算节点安装与显卡兼容的 PyTorch，再装额外依赖：

```bash
python -m pip install -e '.[mace]'
python main.py --config examples/fig2a.toml --epochs 3 --algorithms HS GA --out runs/mace-pilot
```

短测试通过再去掉 `--epochs 3 --algorithms HS GA`，使用配置中的 500 轮、每种算法 20 个初始候选。短测试的 `failures.json` 如果提示共享起点无合格结构，请先检查起点和松弛收敛，不要拿惩罚分数作图。

程序默认按需获取公开的 Pd–O 示例结构、MACE-OMAT 权重和固定提交的作者 DevHS 源码；项目不分发这些第三方文件。离线可传 `--structure`、`--model`、`--hs-source`。HS 源码需匹配 README 所链接的固定版本，程序会校验其哈希。默认不加 D3；如要复用既有脚本的可选 D3 路线，安装 `.[mace,d3]` 后显式传 `--d3`。

## 代码怎么走

```text
main.py / main()                  启动并组织任务
  → config.py / read_config()     从 TOML 和命令行读参数
  → model.py / build_model()      建表面、共享起点和 MACE 计算器
  → evaluator.py                  ASE 松弛候选并返回能量；不合格则计为拒绝
  → evolution.py / run_evolution()
                                  MEALPY 提案、打分、更新最佳候选
  → plotting.py                   输出 PNG、PDF 和对应的 CSV
```

命令行覆盖 TOML。同一轮各算法读取同一个初始坐标矩阵。正式运行的能量零点是共享初始种群中通过评价器的最低能量；每种算法的 `*_stats.json` 记录评价次数、拒绝次数、严格收敛次数和实际轮数。评价器保留旧脚本口径：`fmax` 是 ASE 停止标准，最终接受门槛是 `2 × fmax`，不是所有接受结构都达到了严格收敛。轮数相同不意味着评价次数相同，报告效率时请同时看 `calls`。

## 来源与复现范围

- Chen & Cao, *Journal of Chemical Theory and Computation*, DOI [10.1021/acs.jctc.6c01917](https://doi.org/10.1021/acs.jctc.6c01917)；[HASGO 固定提交和示例](https://github.com/Fil-end/HASGO/tree/5ba3522dd0f90725a2b005188e21721b6360f0e4)；HS 的 0.05 带宽来自[作者预印本补充说明](https://arxiv.org/html/2606.07396v1)。
- 其余算法从 [MEALPY 3.0.3](https://github.com/thieu1995/mealpy/tree/v3.0.3) 载入。ACOR 是连续蚁群实现；**不假定所有类和参数完全等同于论文**。
- 本项目使用公开示例表面和独立起点，并将松弛后能量作为评分，不把松弛后坐标写回演化种群。原论文的精确起点和完整算法配置未核验。代码许可见 LICENSE；第三方模型、源码及数据遵守各自条款。

本地测试：`python -m unittest discover -s tests -v`。
