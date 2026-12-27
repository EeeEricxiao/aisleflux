# AisleFlux

**让 296 个参数学会给仓库机器人选路。** 网络只负责为候选动作排序，实际移动由确定性的预约和回溯算法协调。模型的 296 个整数权重共占 592 字节。

[在线模拟器](https://eeeericxiao.github.io/aisleflux/) · [公开地图实测](https://eeeericxiao.github.io/aisleflux/#study) · [离线 HTML](https://github.com/EeeEricxiao/aisleflux/releases/latest/download/aisleflux.html) · [English](README.md)

[![96 台机器人在货架间运行，选中的 7 号机器人向东行驶，右侧同时显示候选动作得分和两种策略的交单量](docs/media/dispatch.png)](https://eeeericxiao.github.io/aisleflux/)

一台机器人交完一单就会接到下一个目的地。大家如果都走最短路，很容易在窄道里相向而行。AisleFlux 从闭环模拟中学习，综合前方占用、其他机器人的行进意图和近期流量来决定下一步。

## 用浏览器试一试

1. 暂停模拟，点选任意机器人。橙色虚线是一条忽略其他机器人的最短路，实线记录刚走过的轨迹。
2. 打开「查看得分明细」，切换候选方向，查看路径进度、线性项、8 个隐藏单元和所有输入。预约冲突和优先级可能使实际动作偏离最高分。
3. 打开「流量」，观察最近 32 步的占用率。用「编辑仓库」改动货架和站点。保留订单种子，比较修改前后的表现。
4. 下载回放，用下面的命令在 Python 中逐帧核验。网页在本机运行 WebAssembly，断网后也能使用，无需模型服务。

## 公开地图上的结果

训练使用 6 类合成地图，最大为 24 × 22。我们在测试前固定[评测方案](docs/protocol.md)和模型。在 8 张 [Moving AI 地图](https://www.movingai.com/benchmarks/mapf.html)上，每张设置 3 档机器人密度，每档使用 16 组配对订单，比较 8 种配置。

独立的 Python 检查器核验了 **3,072 条回放和 2,792,816,640 次机器人动作**。检查范围包括穿墙、跳格、重叠、对向交换、初始位置和每次订单续接。每次回放预热 256 步，之后统计 1,024 步。

| 完整神经策略的对照组 | 交单量变化中位数 | 配对 95% 区间 | 胜出的地图与密度组合 |
| --- | ---: | ---: | ---: |
| 使用相同尽头疏通规则的 PIBT | **+23.23%** | +20.92% 至 +28.40% | 24 / 24 |
| 交替车道规则 | +16.30% | +15.24% 至 +17.54% | 23 / 24 |
| 同等训练预算的线性模型 | +0.82% | +0.26% 至 +1.08% | 17 / 24 |
| 去掉 6 个交通场输入的同一网络 | +3.64% | +1.19% 至 +4.97% | 23 / 24 |

每个地图与密度组合先计算 16 组交单量均值，各加一单以处理完全堵塞，再计算相对变化。最终对 24 组变化取中位数。区间对订单种子进行 10,000 次配对重采样，适用于本次固定的地图和模型。

线性模型已能获得大部分收益。神经网络在 `warehouse-10-20-10-2-1` 的 40% 密度下比线性模型多交 23.56% 的订单，在 `room-32-32-4` 的 25% 密度下少交 2.11%。即便使用神经策略，平均仍有 0.60% 的机器人在统计窗口内没有交单。

**补充实验**使用其余四份验证集优胜权重，新增 1,536 条回放。训练种子为 41、97、173 时，神经策略相对带疏通的 PIBT 分别提升 18.83%、23.41%、23.23%，对线性模型分别提升 0.03%、0.49%、0.82%。第一组对线性模型的区间包含零。发布模型由验证集选出，补充实验没有改变选模。

[主实验逐条记录](results/trials.csv) · [统计汇总](results/summary.json) · [补充实验](results/replicas.csv) · [训练记录](results/training.json)

### 每一步的计算代价

以下为 Core Ultra 9 275HX、Windows x64、Zig CC 0.14.1、单调用线程的微秒数。每种配置测量 3,072 步，计入 Python 调用和原生规划。地图预处理、绘制、轨迹记录与独立核验单独计算。

| 机器人数量 | PIBT 加疏通中位数 | 线性模型中位数 | 神经模型中位数 | 神经模型 P95 |
| ---: | ---: | ---: | ---: | ---: |
| 102 | 6.0 | 12.7 | 23.0 | 25.5 |
| 818 | 59.5 | 107.5 | 168.9 | 193.1 |
| 1,425 | 71.3 | 133.0 | 219.9 | 266.3 |
| 3,910 | 261.7 | 494.7 | 775.3 | 1,061.0 |

神经策略提高了每个模拟步的交单量，也需要更多 CPU 时间。最大地图加载和距离预计算另需约 243 毫秒。[实测记录](results/timing.json)

## 本地运行

使用 Python 3.10 及以上和支持 C17 的编译器。从源码安装时，构建后端会按需安装 CMake 和 Ninja。运行时只依赖 NumPy。Windows x64 可直接下载 [Release 中的 wheel](https://github.com/EeeEricxiao/aisleflux/releases)。

```bash
git clone https://github.com/EeeEricxiao/aisleflux.git
cd aisleflux
python -m pip install .
aisleflux run --family racks --robots 96 --seed 17 --ticks 640 --save run.aflux
aisleflux audit run.aflux --reproduce
```

命令行与网页的地图预设各自独立。要重放网页中的场景，下载网页生成的文件并执行最后一行。基础检查只验证合法性，`--reproduce` 还会用安装的策略逐帧复算。

```python
from aisleflux import Layout
from aisleflux.audit import audit

# o 是站点，# 是墙，. 是可通行格
floor = Layout(["o....", ".#.#.", "....o"])
fleet = floor.start(4, seed=17, policy="neural")
fleet.watch(0)
trace = fleet.run(256, record=True)
print(audit(floor.rows, trace, seed=17))
print(fleet.inspect()[:, :4])  # 格子、能否预约、整数分数、是否执行
```

## 原理与边界

- **学习局部偏好**。32 维输入经过 8 个截断 ReLU 单元和线性捷径，输出相对最短路进度的修正项。使用镜像扰动的演化策略直接评估量化后的策略。两种学习模型用相同地图、订单和决策预算。
- **协调同时移动**。内核用显式栈实现带回溯的优先级继承算法（PIBT）。当目标格已有机器人，后者继承优先级，尝试为前者让路。对没有岔口的尽头支路，可优先疏通内部机器人。
- **复现实验**。Zig CC 和 MSVC 编译的规划器产出完全一致的主实验 CSV。换编译器和工作线程数重新训练入选种子后，两种模型的最佳权重与验证历史也逐字节一致。[算法细节](docs/methods.md) · [复现步骤](docs/reproduce.md)
- **适用范围**。模型假定点机器人、同步步进、到达后立刻换单。没有建模加速度、转弯时间、物理尺寸和通信延迟。算法不保证最优或一定交单。例如，两台机器人占满两个相邻格时无法交换位置。地图最多包含 16,384 格和 10,000 个可通行格，最多支持 4,096 台机器人和 65,535 步。距离表占用随可通行格数量平方增长。

本项目基于 [PIBT](https://arxiv.org/abs/1901.11282) 的协调思路，采用[演化策略](https://arxiv.org/abs/1703.03864)学习动作排序。公开地图来自 Nathan Sturtevant 等人的 [Moving AI Lab](https://www.movingai.com/benchmarks/mapf.html)，按 [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) 提供。仓库只包含地图校验值与实验结果，使用独立生成的持续订单。标准评测定义见 [Stern 等，SoCS 2019](https://arxiv.org/abs/1906.08291)。

原创代码、训练参数和演示采用 [MIT 许可证](LICENSE)。
