# Octo-Small 1.5：视频反馈 Agent 闭环对照

Octo 直跑在 T1 成功 0/10，在 T2 成功 4/10。接入 RoboProgress 或 RynnBrain 1.1 2B 后，两项任务均为 0/10。两个 Agent 在 T2 丢失了相同的四个成功布局，没有新增成功。

| 执行策略 | T1 勺子放到毛巾 | T2 茄子放进篮子 | B-SimplerScore | 相对直跑 |
|---|---:|---:|---:|---:|
| Octo 直跑 | 0/10 | 4/10 | 20% | — |
| Octo + RoboProgress Agent | 0/10 | 0/10 | 0% | −20 个百分点 |
| Octo + RynnBrain Agent | 0/10 | 0/10 | 0% | −20 个百分点 |

三组固定期中的 `Octo-Small 1.5` 第 300000 步权重。Agent 读取近期画面和已发出的夹爪命令，按相同规则在整任务、抓取和放置指令之间切换，Octo 负责生成动作。每组使用 T1、T2 各 10 个正式布局，5 Hz、最多 60 步。60 个回合均有效；相同布局的初始状态、首帧和 Octo 扩散种子一致，三组在首次切换指令前的 Octo 输出也一致。成功率按仿真器的任务完成标记计算，两项成功率的平均值为 B-SimplerScore。

**T2：两种 Agent 打断了部分抓取过程。** 三组都有 6/10 回合至少抓住过茄子。直跑有 5/10 回合形成连续抓取，两个 Agent 各有 2/10。两组均在布局 2、6、13、18 从成功变为失败。在[布局 13 的并排视频](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/cases/octo_T2_layout13_three_way.mp4)中，三组都在第 18 步抓到茄子。两个 Agent 随后因反馈状态未更新切入抓取子指令，Octo 在下一步打开了夹爪；直跑保持夹持并在第 34 步完成。布局 6 中，直跑第 26 步抓到茄子，两个 Agent 要到第 52 步才抓到，均未在上限内完成。

[四个 T2 成功转失败案例](octo_T2_failure_cases.md)记录了每个布局的具体切换、持物变化和并排视频。

**T1：反馈把空夹误判为持物。** 两个 Agent 在 T1 都未抓到勺子。RoboProgress 组 8 次切换至放置时均为空夹，RynnBrain 组 15 次也均为空夹。[布局 12 的并排视频](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/cases/octo_T1_layout12_three_way.mp4)显示两组如何在空夹时切换到放置。

| 执行策略 | T1 平均步数 / 用时 | T2 平均步数 / 用时 | T1 / T2 每回合平均视频反馈耗时 |
|---|---:|---:|---:|
| 直跑 | 60.0 / 17.64 秒 | 54.7 / 15.93 秒 | — |
| RoboProgress Agent | 60.0 / 20.51 秒 | 60.0 / 16.78 秒 | 4.19 / 0.72 秒 |
| RynnBrain Agent | 60.0 / 16.83 秒 | 60.0 / 15.63 秒 | 1.15 / 0.19 秒 |

同一套 Agent 在 [OpenVLA Base](video_agent_base_closed_loop.md) 上将 T1 从 0/10 提升到 1/10、T2 从 2/10 提升到 3/10。Octo 的结果显示，调整切换时机比直接更换视频反馈模型更有针对性：下一轮可在夹爪刚闭合时给原指令保留一段观察窗口，并单独消融第 18 步触发的抓取重试。

逐回合记录：[直跑](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/direct/summary.json)、[RoboProgress](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/vision-roboprogress/summary.json)、[RynnBrain](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/vision-rynnbrain/summary.json)。另附[汇总指标](video_octo_closed_loop/comparison/metrics.csv)、[布局配对](video_octo_closed_loop/comparison/paired_cases.json)、[轨迹与反馈统计](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/comparison/task_diagnostics.json)、[校验值](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/comparison/protocol.sha256)和[复现说明](video_agent_octo_reproduce.md)。完整视频在服务器 `results/octo-agent-20261210-*`。
