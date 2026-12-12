# OpenVLA 修正版 Agent 配对评测

服务器完成 120 个有效回合。OpenVLA Base 加入修正版 RoboProgress 或 RynnBrain 后均与直跑持平。OpenVLA v3 LoRA 的 RoboProgress 组在 T1 多完成 1 个布局，RynnBrain 组在 T2 多完成 1 个布局，两组的 B-SimplerScore 各增加 5 个百分点。

| OpenVLA 权重 | 执行策略 | T1 勺子放到毛巾上 | T2 茄子放进篮子 | B-SimplerScore | 相对同权重直跑 |
|---|---|---:|---:|---:|---:|
| Base | 直跑 | 0/10 | 2/10 | 10% | — |
| Base | 修正版 RoboProgress Agent | 0/10 | 2/10 | 10% | 0 个百分点 |
| Base | 修正版 RynnBrain Agent | 0/10 | 2/10 | 10% | 0 个百分点 |
| v3 LoRA | 直跑 | 0/10 | 2/10 | 10% | — |
| v3 LoRA | 修正版 RoboProgress Agent | 1/10 | 2/10 | 15% | +5 个百分点 |
| v3 LoRA | 修正版 RynnBrain Agent | 0/10 | 3/10 | 15% | +5 个百分点 |

## 布局变化

- **v3，T1 布局 11。** 直跑第 12 步抓到过勺子，未形成连续持物。修正版 RoboProgress 在第 17、27 步确认空夹后切入抓取，第 54 步完成任务。旧版也完成了这个布局，用了 56 步。修正版两次切入抓取时均为空夹，旧版两次切入时均仍持物。
- **v3，T2 布局 6。** 旧版两组在第 19 步触发固定重试，最终都未抓到茄子。两组修正版持续执行完整任务指令，第 28 步抓到茄子，第 59 步完成。两组的动作序列与直跑逐步相同。
- **v3，T2 布局 15。** 直跑第 27 步形成连续持物，60 步内仍未完成。旧版两组都在第 27 步切入放置，第 42 步完成。修正版 RoboProgress 全程保持完整任务指令，结果与直跑一致。修正版 RynnBrain 在第 29 步将仍持物误判为空夹并切入抓取，动作轨迹随之改变，第 52 步完成。
- **Base，T1 布局 10 和 T2 布局 1。** 旧版两组都在第 19 步切入抓取并完成这两个布局。取消固定重试后，修正版在 T1 仅 RoboProgress 于第 37 步切入抓取，在 T2 仅 RynnBrain 于第 41 步切入抓取，两项任务均未完成。两组修正版仍保留了直跑的 T2 布局 6、8。与旧版各自的 20% 相比，修正版 Base 两组均降至 10%。

## 执行效率

| 执行方式 | T1 平均回合耗时 | T2 平均回合耗时 | T1 / T2 平均反馈耗时 |
|---|---:|---:|---:|
| Base 直跑 | 22.21 秒 | 21.49 秒 | — |
| Base + 修正版 RoboProgress | 25.96 秒 | 23.50 秒 | 3.11 / 2.42 秒 |
| Base + 修正版 RynnBrain | 23.85 秒 | 22.11 秒 | 0.96 / 0.62 秒 |
| v3 直跑 | 22.10 秒 | 22.13 秒 | — |
| v3 + 修正版 RoboProgress | 26.20 秒 | 23.22 秒 | 3.13 / 1.73 秒 |
| v3 + 修正版 RynnBrain | 23.73 秒 | 22.13 秒 | 0.95 / 0.41 秒 |

回合耗时包含初始化、推理和仿真推进，排除写出视频。修正版 RoboProgress 在 Base 的 20 个布局中切换了 3 个，RynnBrain 也切换了 3 个。v3 上两组各在 1 个布局切换，两个布局均完成了直跑失败的任务。

## 评测配置与记录

六组均使用期末正式布局 `config/formal_layouts.json`，T1、T2 各 10 个，每回合重建场景，以 5 Hz 执行最多 60 步。B-SimplerScore 为两项任务成功率的平均值。配对脚本逐回合匹配布局编号、环境种子、初始状态哈希和首帧哈希。两组重测直跑的动作序列与各自上一轮直跑逐步一致。v3 LoRA 文件与上一轮 v3 Agent 对照的 SHA-256 一致。

Agent 组使用 `VISION_SCHEDULE=guarded`，分别由 RoboProgress 与 RynnBrain 1.1 2B 提供视频反馈，动作均由对应 OpenVLA 权重生成。服务器项目路径为 `/path/to/existing-widowx-project`。完整轨迹和视频位于 `results/openvla-agent-repair-20261210-*`，批次目录为 `results/openvla-agent-repair-20261210`。

[各组指标](openvla_agent_repair_20261210/comparison/metrics.csv) · [成败变化](openvla_agent_repair_20261210/comparison/paired_cases.json) · [逐布局轨迹诊断](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/openvla_agent_repair_20261210/diagnostics.json) · [启动配置](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/openvla_agent_repair_20261210/jobs.tsv) · [输入校验值](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/openvla_agent_repair_20261210/input_sha256.txt)
