# 期末正式评测结果摘要

评测日期：2026-12-08。项目类别按 B 类执行：T1、T2，各模型各 10 个正式 episode。

## 结果

| 设置 | T1 勺子→毛巾 | T2 茄子→篮子 | B-SimplerScore |
|---|---:|---:|---:|
| Base / direct | 0/10（0%） | 2/10（20%） | 10% |
| v3 Final / direct | 0/10（0%） | 2/10（20%） | 10% |
| v3 Final + recover Agent | 1/10（10%） | 3/10（30%） | 20% |

所有 60 个回合均有效，异常数为 0。Base、v3 Final 和 v3 + Agent 使用同一正式布局清单、环境 seed、控制频率（5 Hz）、步数上限（60）和 greedy 解码。

## 配对观察

- v3 相对 Base：T2 有 2 个布局从失败变成功（布局 1、13），也有 2 个布局从成功变失败（布局 2、8）；T1 没有成败翻转。因此在本组正式布局上，微调没有改变两个任务的平均 B-SimplerScore。
- Agent 相对 v3：T1 布局 12 从失败变成功；T2 布局 18 从失败变成功，没有正式回合从成功变失败。Agent 平均增加约 0.0015 秒内部决策时间/回合，模型请求时延基本相同。
- Agent 的成功不能解释为“读取了仿真器抓取状态”：实现只使用已执行动作的夹爪命令、动作幅度和停滞计数，不读取 `info` 中的抓取或成功字段。

## 代表回合

- `representative/T1_v3_direct_layout12_fail.mp4` 与 `representative/T1_agent_layout12_success.mp4`：同一 T1 正式布局，Agent 条件成功。
- `representative/T2_v3_direct_layout18_fail.mp4` 与 `representative/T2_agent_layout18_success.mp4`：同一 T2 正式布局，Agent 条件成功。
- `representative/T2_base_layout2_success.mp4` 与 `representative/T2_v3_layout2_fail.mp4`：同一 T2 正式布局，Base 成功而 v3 失败，说明微调收益并非所有布局一致。

## 限制

每个任务只有 10 个正式 episode，每个训练和 Agent 方案只有一次固定随机种子运行；因此应报告为本次固定正式布局上的观察结果，不能据此证明稳定泛化。T1 的主要瓶颈仍是放置阶段，单纯的动作反馈恢复 Agent 尚未解决这一问题。
