# T1、T2 视频反馈模型离线分析

本文记录视频模型对已有轨迹的状态判断。项目主指标见[闭环执行对照](video_agent_closed_loop.md)。

## 实验设置

在同一台 NVIDIA RTX A6000 服务器上，先运行 RoboProgress-Qwen3VL-4B，再运行 RynnBrain 1.1 2B。两者回放同一批 OpenVLA-7B + v3 LoRA 轨迹。T1 把勺子放到毛巾上，T2 把茄子放进篮子；每项任务包含 10 个布局，分别用直跑、动作恢复、视觉规则 Agent 和视觉 Qwen Agent 各跑一次，共 80 个回合。

整任务判断使用完整回合，并以环境终止时的成败为标签。持物判断每回合至多抽取一个持物片段和一个闭合指令下的空夹片段：空夹用第一次出现闭合指令且持物标签为假的时刻；持物优先取当前持物且连续持物标签成立的第一个时刻，无此时刻则取首次持物。两种模型使用相同的视频、截止帧和仿真标签。画面缩放为 320×240，每次从第 0 帧到截止帧均匀抽取 8 帧；不足时复制末帧。RoboProgress 另对 80 个回合的终点运行抓取指令，原始记录保留这些分数。

RoboProgress 使用整任务指令的末帧完成概率判断成败，用抓取指令的末帧完成概率估计当前持物；两项阈值固定为 0.5。RynnBrain 询问截止帧中物体是否在目标位置、夹爪是否夹持物体，要求回答 `YES`、`NO` 或 `UNCLEAR`；139 次输出均为 `YES` 或 `NO`。

## 定量结果

每种策略在 T1、T2 仍各运行 10 个布局。原有仿真成绩如下：

| 执行策略 | T1 实际成功回合 | T2 实际成功回合 |
| --- | ---: | ---: |
| OpenVLA v3 直跑 | 0/10 | 2/10 |
| 动作反馈恢复 | 1/10 | 1/10 |
| 视觉规则 Agent | 1/10 | 2/10 |
| 视觉 Qwen Agent | 1/10 | 2/10 |
| 四组汇总 | 3/40 | 7/40 |

下表评估视频模型能否识别这些已经跑完的回合。每项任务的 40 个回合来自同一批 10 个布局上的四种策略。以 RoboProgress 的 T2 结果为例：环境记录 7 个成功、33 个失败，模型识别出 6 个成功，也把 3 个失败误判为成功。持物一栏按截取的片段统计：T1 有 12 个实际持物片段和 27 个空夹片段，T2 分别为 11 个和 9 个。

这张表衡量离线轨迹识别能力。`检出正例` 的分母是环境成功回合，`误报负例` 的分母是环境失败回合；因此 T2 RoboProgress 的 `6/7` 表示识别出 7 个成功回合中的 6 个。每种策略在在线闭环主实验中的任务分母仍为每项任务 10 个回合。持物表的分母则是抽取出的正、负片段数。

| 判断目标 | 任务 | 模型 | 检出正例 | 误报负例 | AUROC |
| --- | --- | --- | ---: | ---: | ---: |
| 整任务完成 | T1 | RoboProgress | 1/3 | 0/37 | 0.838 |
| 整任务完成 | T1 | RynnBrain | 0/3 | 0/37 | — |
| 整任务完成 | T2 | RoboProgress | 6/7 | 3/33 | 0.983 |
| 整任务完成 | T2 | RynnBrain | 0/7 | 0/33 | — |
| 当前持物 | T1 | RoboProgress | 8/12 | 16/27 | 0.509 |
| 当前持物 | T1 | RynnBrain | 12/12 | 27/27 | — |
| 当前持物 | T2 | RoboProgress | 11/11 | 5/9 | 0.889 |
| 当前持物 | T2 | RynnBrain | 6/11 | 4/9 | — |

| 模型 | 单次推理中位数 | P95 | PyTorch 峰值显存分配 |
| --- | ---: | ---: | ---: |
| RoboProgress | 373 ms | 381 ms | 8,982 MiB |
| RynnBrain | 84 ms | 88 ms | 4,534 MiB |

耗时排除预热、视频解码和加载权重，计入模型输入处理及推理。RoboProgress 统计 219 次调用，RynnBrain 统计 139 次调用。

## 案例与接入决定

- **T1：** RoboProgress 在布局 12 的动作恢复成功回合中，把末帧完成概率提高到 0.820。在布局 11 的视觉规则与视觉 Qwen 两个成功回合中，它只给末帧约 0.038。RynnBrain 把 39 个持物片段全部判断为持物，包括 27 个空夹片段。
- **T2：** 布局 15 的规则 Agent 成功回合中，RoboProgress 的估计进度从 0.00 上升到 0.93，末帧子任务为 `place`，完成概率为 0.992。同一布局的另外三条失败轨迹都越过了 0.5 完成阈值；其中视觉 Qwen 回合末帧进度为 0.47，子任务为 `pick`，完成概率却是 0.844。该案例适合展示进度、子任务和完成概率出现分歧。
- **闭环待验证现象：** 两种视觉模块在本批样本上都曾把空夹判断为持物。闭环实验另外统计这类误判是否触发放置，以及任务成功数如何变化。

原始文件：[RoboProgress 首轮结果](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/roboprogress-formal-20261209.json)、[RoboProgress 逐帧进度与子任务](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/roboprogress-curves-20261209.json)、[RynnBrain 逐样本问答](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/rynnbrain-formal-20261209.json)。[复现与评测口径](video_feedback_reproduce.md)
