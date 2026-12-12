# 具身 Agent 正式评测结果

本页先前记录时序 CNN + 规则/Qwen Agent 的一轮四策略配对实验，共 80 个在线闭环回合。随后完成的视频反馈实验固定 OpenVLA v3，分别接入 RoboProgress、RynnBrain，并与同权重直跑组比较，共 60 个在线闭环回合。后一轮的分母和新结果见[视频反馈 Agent 闭环对照](video_agent_closed_loop.md)。离线识别统计见[视频反馈模型离线分析](video_feedback_evaluation.md)，统计识别指标与视频片段。

在 OpenVLA-7B + 期中 v3 LoRA 上，视觉规则和视觉 Qwen 各完成 3/20 回合，直跑完成 2/20 回合。两种视觉 Agent 都在 T1 增加了 1 个成功回合，T2 的成功数均与直跑持平。Qwen 改变了重抓和继续整任务的选择，两个任务的总分与视觉规则相同。

| 设置 | T1：勺子放到毛巾上 | T2：茄子放进篮子 | B-SimplerScore |
|---|---:|---:|---:|
| v3 直跑 | 0/10 | 2/10 | 10% |
| v3 + 动作反馈恢复 | 1/10 | 1/10 | 10% |
| v3 + 视觉规则 | 1/10 | 2/10 | 15% |
| v3 + 视觉 Qwen | 1/10 | 2/10 | 15% |

B-SimplerScore 为两项任务成功率的平均值。80 个回合均有效；20 个正式布局在四组之间逐一配对，完整初始状态和首帧图像的哈希一致。各组均独立执行动作，采用 60 步上限。下表的持物真值来自仿真器，用于训练标注和事后评测。

## 工作流与训练数据

![视觉反馈 Agent 工作流](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/workflow.png)

Agent 每隔两步读取一次时序 CNN 的持物分数，根据连续两次判断更新持物状态。状态变化或长时间没有进展时，规则或 Qwen 在「继续整任务、重新抓取、专注放置」中选择当前可执行的技能，再把技能指令交给 OpenVLA。

训练数据来自与正式布局分开的 84 个开发回合，共 4,852 帧，其中 481 帧标注为持物。数据包括直跑和固定先抓后放轨迹。固定抓放贡献了 127 个持物帧和 95 个闭合命令下的空夹帧。时序 CNN 有 170,097 个可训练参数，训练损失从 0.603 降至 0.147。按布局分组的四折验证中，T1 的高置信空夹误报为 37/133，T2 为 3/42。此处的分母是夹爪收到闭合命令但实际未持物的采样帧数。数据和标注方法见[实验设计](experiment.md)。

## 技能切换与案例

| 切入放置时实际持物的次数 / 切入放置的总次数 | T1 勺子 | T2 茄子 |
|---|---:|---:|
| 视觉规则 | 0/5 | 1/2 |
| 视觉 Qwen | 0/4 | 4/5 |

两种视觉 Agent 在 T1 共 9 次空夹时切入放置。多候选决策中，视觉规则选择重抓 38 次、放置 7 次；Qwen 选择继续整任务 42 次、重抓 10 次、放置 9 次。两组在 T1 的成功布局相同。T2 上，Qwen 相对规则增加布局 6 的成功、减少布局 15 的成功；Qwen 与直跑均在布局 1 和 6 成功。

- [T1 布局 11：直跑与视觉规则](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/cases/T1_layout11_direct_vs_vision_rule.mp4)。直跑短暂抓到勺子，60 步未完成。视觉规则在动作索引 14 和 24 改用抓取指令；切换时视觉模块判断为空夹，仿真标签显示当时已持物。两种视觉 Agent 在这个布局的动作轨迹相同，均在维持持物后于第 50 步完成。
- [T2 布局 6：视觉 Qwen 与视觉规则](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/cases/T2_layout06_qwen_vs_vision_rule.mp4)。视觉规则在动作索引 18 和 36 改用抓取指令，60 步内未抓到茄子。Qwen 在索引 18 保留整任务指令，随后抓到茄子，在索引 40 确认持物后切入放置，于第 56 步完成。直跑也完成了这一布局，用时 59 步。

## 执行效率

| 测量项 | 本次评测 |
|---|---:|
| 每回合平均墙钟时间，各组及各任务 | 20.54–21.10 秒 |
| OpenVLA 单步请求平均耗时，各组及各任务 | 288–301 毫秒 |
| 视觉请求每回合累计平均耗时 | 0.23–0.25 秒 |
| Qwen 请求每回合累计平均耗时 | 0.056–0.064 秒 |
| Qwen 单次请求平均耗时 | 18.62–20.70 毫秒 |

OpenVLA 动作请求占用本轮主要执行时间。仿真控制频率为 5 Hz。测量口径、版本和复现说明见[复现记录](reproduce.md)；另附[正式指标](formal/metrics.csv)、[配对结果](formal/paired_cases.json)和[技能决策统计](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/formal/decisions.json)。
