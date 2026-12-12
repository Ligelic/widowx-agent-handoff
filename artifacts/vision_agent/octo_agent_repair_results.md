# Octo Agent 修正后的闭环结果

完整修正规则恢复了旧版 Agent 丢失的全部四个 T2 成功布局。T1 仍是 0/10，T2 回到与 Octo 直跑相同的 4/10。补充布局也未出现新增成功。服务器共完成 124 个有效对照回合，其中正式组 100 个、补充组 24 个。下表中的旧版结果来自上一轮相同布局和种子的记录。

| 执行方式 | T1 | T2 | T2 成功布局 | B-SimplerScore |
|---|---:|---:|---|---:|
| Octo 直跑重测 | 0/10 | 4/10 | 2、6、13、18 | 20% |
| 旧版 RoboProgress / RynnBrain Agent（各组） | 0/10 | 0/10 | — | 0% |
| RoboProgress，只取消固定重试 | 0/10 | 2/10 | 6、18 | 10% |
| RoboProgress，修正规则 | 0/10 | 4/10 | 2、6、13、18 | 20% |
| RoboProgress，修正规则并保留历史 | 0/10 | 4/10 | 2、6、13、18 | 20% |
| RynnBrain，修正规则并保留历史 | 0/10 | 4/10 | 2、6、13、18 | 20% |

只取消固定重试后，布局 2 和 13 分别在第 45、22 步仍因闭爪后被判空而切换到抓取，最终失败。布局 6 和 18 则分别在第 39、50 步成功，比直跑的第 40、57 步更早。完整修正规则在正式 T2 的 10 个回合里都维持完整任务指令，逐步动作与直跑一致。布局 2、6、13、18 分别在第 56、40、34、57 步完成。RoboProgress 在清空历史和保留历史两种设置下都恢复了这四个布局。[布局 13 修正前后视频](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/octo_agent_repair_20261210/cases/t2_layout13_recovered.mp4)

正式 T1 中，RoboProgress 在保留历史时让布局 5 首次形成连续抓取。它在第 31 步切换到抓取，第 39 步抓到勺子，第 43 步形成连续抓取，到第 60 步仍未完成。直跑和只修正规则的组在这一布局都未抓到勺子。补充组各跑 T1、T2 各 6 回合。直跑和 RoboProgress 完整修正版均为 T1 0/6、T2 1/6，都在同一个 T2 布局（5）第 33 步完成。

| 执行方式 | T1 平均回合耗时 | T2 平均回合耗时 | T1 / T2 平均反馈耗时 |
|---|---:|---:|---:|
| 直跑 | 17.92 秒 | 15.82 秒 | — |
| RoboProgress，修正规则并保留历史 | 22.09 秒 | 16.20 秒 | 5.15 / 1.30 秒 |
| RynnBrain，修正规则并保留历史 | 19.28 秒 | 15.56 秒 | 2.06 / 0.34 秒 |

正式组、补充组的同布局初始状态和首帧均通过配对校验。四个已知失败案例来自正式组，补充组选自期中使用过的布局池。[修正规则与复现配置](octo_agent_repair_protocol.md) · [正式组指标](octo_agent_repair_20261210/formal/metrics.csv) · [补充组指标](octo_agent_repair_20261210/supplement/metrics.csv) · [逐布局动作诊断](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/octo_agent_repair_20261210/diagnostics.json)
