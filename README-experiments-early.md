# WidowX 课程项目期末实验

沿用期中的两个任务：T1 把勺子放到毛巾上，T2 把茄子放进篮子。基础模型是 OpenVLA-7B（revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`），期中 v3 是同一模型的 LoRA。期中 T1 成功数从 1/10 变成 0/10，T2 从 1/10 变成 5/10；每组 10 个回合实际分别覆盖 8 个和 7 个布局。这些记录用于提出假设，正式成绩用本轮独立布局另算。

执行对照包含整任务指令直推、固定先抓后放、基于夹爪命令的规则阶段切换，以及保守恢复 Agent。恢复 Agent 默认保留环境原始完整指令；仅在连续 28 步没有闭合命令或检测到动作停滞时，短暂使用抓取子指令，最多触发一次。Agent 只读自身已执行动作，不读取仿真器的抓取或成功标签。它是受 SayCan“技能选择”启发的规则原型，不含 SayCan 式语言模型可行性评分，也没有学习到的可供性函数。

期中日志提示两个可验证的问题：T1 的 v3 有 4 回合抓到过勺子，但只有 1 回合达到连续抓取，先检查抓取是否稳定以及 Agent 是否在空夹时切换。T2 的 Base 和 v3 分别有 4 和 5 回合达到连续抓取，其中最终成功分别为 1 和 5；除了抓取次数，还要检查抓稳后的搬运和放置。期中样本量和重复布局限制了这个观察的解释范围。

## 服务器运行

在服务器项目目录执行。基模、期中适配器、两个仿真源码包和 Linux wheels 都在项目目录下暂存。仿真代码固定 SimplerEnv `eddb5690749a1e34267807c0f7b5eede323918d7` 和 ManiSkill2_real2sim `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682`。

```bash
bash scripts/setup_server.sh model
bash scripts/setup_server.sh sim
CUDA_VISIBLE_DEVICES=0 bash scripts/run_eval.sh pilot-base - direct config/dev_layouts.json 2 18764
CUDA_VISIBLE_DEVICES=0 bash scripts/run_eval.sh pilot-v3 checkpoints/midterm-v3 direct,fixed,affordance,recover config/dev_layouts.json 2 18765
```

评测日志记录实际布局、官方成功标记、控制步数、单步动作、请求时间以及 Agent 切换与重试。接口或运行异常单列；存在异常的轮次不能拿来比较成功率。控制频率为 5 Hz、每回合最多 60 步。开发用和正式布局分别在 `config/dev_layouts.json` 与 `config/formal_layouts.json`，两个文件按实际环境布局 ID 互斥。先完成开发检验并冻结对照，正式评测使用每任务 10 个初始布局。

`scripts/run_server_pilot.sh eval` 将评测依次运行并汇总到 `results/pilot-comparison`。`scripts/run_server_pilot.sh train` 准备数据后依次训练两个先导版本。训练输出位于 `checkpoints/pilot-task_control`、`checkpoints/pilot-task_skills` 和 `logs/pilot-*.jsonl`。

本服务器的标准 NVIDIA GLX Vulkan ICD 无法在无显示模式下初始化 SAPIEN 2.2.2。评测脚本默认使用项目内的 EGL ICD（`config/nvidia_egl.json`），保持同一 NVIDIA 驱动、仿真器和场景资源。两项任务各两个开发布局均已通过真实渲染和单步动作检查。

## 数据对照

先导数据仅从期中清单列出的官方 BridgeData V2 分片取小型子集，保留官方 train、val 轨迹划分；实际指令与阶段覆盖以扫描结果为准。读原动作的夹爪开→持续闭合→再打开序列标注近似动作阶段。在相同步数、样本和起点下，比较一组重复原指令、一组将对应样本的重复指令改为阶段指令。Bridge 中放入锅或盘的茄子轨迹只允许贡献抓取子技能，不改写为放入篮子的示范。验证按独立 val 的整任务动作 token 损失选权重。

```bash
bash scripts/setup_server.sh train
.openvla/bin/python scripts/prepare_bridge_pilot.py
CUDA_VISIBLE_DEVICES=0 bash scripts/train_pilot.sh task_control
CUDA_VISIBLE_DEVICES=0 bash scripts/train_pilot.sh task_skills
```

先导训练使用相同的 40 次优化步、4 次梯度累积、3e-5 学习率和随机种子。消融对比需在同一检查点比较执行方式，在同一执行方式比较两种训练指令。成功率、抓取指标和运行效率以正式评测产生的日志为准。

## 前期的动作反馈恢复评测

正式评测冻结记录见 `artifacts/formal_protocol_freeze.md`，逐回合结果和视频在服务器 `results/formal-*`，本地已整理到 `artifacts/server_formal/`。B 类正式结果如下：

| 设置 | T1 勺子→毛巾 | T2 茄子→篮子 | B-SimplerScore |
|---|---:|---:|---:|
| Base / direct | 0/10 | 2/10 | 10% |
| v3 Final / direct | 0/10 | 2/10 | 10% |
| v3 Final + recover Agent | 1/10 | 3/10 | 20% |

正式 60 个 episode 全部有效。v3 相对 Base 在正式布局上的 B-SimplerScore 持平，说明期中观察到的 T2 提升没有在这组独立布局中重复出现。恢复 Agent 在 T1 和 T2 各增加 1 次成功，但样本量只有每任务 10 次，应作为本次固定布局上的执行策略观察。详细配对案例见 `artifacts/formal_results_summary.md` 和 `artifacts/server_formal/paired_cases.json`。

## 视觉反馈 Agent 对照

Agent 对照固定 OpenVLA-7B + v3 LoRA，在 T1、T2 各 10 个正式布局上比较直跑和各 Agent 策略，每个 Agent 分别与直跑配对。[视频反馈闭环对照](artifacts/vision_agent/video_agent_closed_loop.md)完成了 60 个回合：

| 执行策略 | T1 | T2 | B-SimplerScore |
|---|---:|---:|---:|
| v3 直跑 | 0/10 | 2/10 | 10% |
| v3 + RoboProgress Agent | 1/10 | 2/10 | 15% |
| v3 + RynnBrain Agent | 0/10 | 2/10 | 10% |

RoboProgress Agent 在 T1 增加 1 个成功回合；两种 Agent 都在 T2 布局 15 新增一次成功，在布局 6 丢失一次成功。[离线视频判断](artifacts/vision_agent/video_feedback_evaluation.md)分析视觉反馈的误判，作为闭环结果的补充。

[OpenVLA Base 同协议重跑](artifacts/vision_agent/video_agent_base_closed_loop.md)也完成了 60 个有效回合。Base 直跑为 T1 0/10、T2 2/10、总分 10%；两个 Agent 均为 T1 1/10、T2 3/10、总分 20%。六组在每个布局上的初始状态和首帧一致。

[Octo-Small 1.5 同协议对照](artifacts/vision_agent/video_agent_octo_closed_loop.md)完成了 60 个有效回合。Octo 直跑为 T1 0/10、T2 4/10、总分 20%；两个 Agent 均为 T1 0/10、T2 0/10、总分 0%。两组丢失了相同的四个 T2 成功布局，连续抓取回合均从 5/10 降到 2/10。

[Octo Agent 修正试验](artifacts/vision_agent/octo_agent_repair_results.md)恢复了四个 T2 成功布局，T1 仍为 0/10，T2 为 4/10，与直跑持平。补充组中，直跑与 RoboProgress 完整修正版都只完成了同一个 T2 布局。

此前四组在相同初始状态下配对评测，共 80 回合。v3 直跑与动作反馈恢复的 B-SimplerScore 均为 10%，时序 CNN + 规则 Agent 和时序 CNN + Qwen Agent 均为 15%。两种视觉 Agent 都在 T1 从 0/10 增至 1/10，T2 保持 2/10。

查看[正式结果与案例视频](artifacts/vision_agent/results.md)、[实验设计与工作流](artifacts/vision_agent/experiment.md)、[数据采集、训练与复现命令](artifacts/vision_agent/reproduce.md)和[后续模型选型](artifacts/vision_agent/model_selection.md)。
