# Inner Monologue 适配实验结果

服务器上的源码适配已经完成并通过两个开发布局试跑。适配采用 InterPreT 仓库中 Inner Monologue 基线的 LLMPlanAgent.act、LLMPlanner._prepare_planning_prompt、LLMPlanner.plan_actions 与原始规划提示模板。上游方法的 Python 语法树逐项校验一致，MIT 许可证和固定提交校验值保存在本目录。

## 正式结果

| OpenVLA 权重 | 执行方式 | T1 | T2 | B-SimplerScore | 平均回合耗时 |
|---|---|---:|---:|---:|---:|
| Base | 直跑 | 0/10 | 2/10 | 10% | 19.08 / 18.87 秒 |
| Base | Inner Monologue 适配 | 0/10 | 2/10 | 10% | 21.67 / 21.05 秒 |
| v3 LoRA | 直跑 | 0/10 | 2/10 | 10% | 19.24 / 19.45 秒 |
| v3 LoRA | Inner Monologue 适配 | 0/10 | 2/10 | 10% | 21.78 / 21.34 秒 |

列出的耗时顺序为 T1 / T2。四组各 20 个回合均无异常。

## 关键诊断

- Base T1：50 次重规划，10 次允许多个技能选择，7 次选择 place，其中 3 次发生在仿真器持物标签为假的时刻。成功数没有增加。
- v3 T1：50 次重规划，8 次允许多个技能选择，4 次选择 place，其中 1 次发生在空夹时。成功数没有增加。
- Base T2：48 次重规划，所有回合都维持 full，结果与直跑相同。
- v3 T2：49 次重规划，2 次选择 place，都发生在已持物时。T2 成功数与直跑相同。
- v3 T2 布局 6：直跑第 59 步成功，适配组第 60 步成功，规划在第 45 步切换到 place，没有提升成功率。
- v3 T2 布局 15：适配组在第 29 步选择 place，但 60 步内未完成，直跑也未完成。

Inner Monologue 适配版只增加了规划层，没有改变 OpenVLA 动作模型、环境状态估计模型或技能文本接口。当前结果说明，规划层可以改变少量技能切换时机，但当前视频反馈、动作模型和任务终止条件仍是主要瓶颈。

## 代码位置

- [适配控制器](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/inner_monologue_20261210/source/widowx_inner_monologue.py)
- [上游规划方法移植](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/inner_monologue_20261210/source/interpret_widowx/planner.py)
- [上游 MIT 许可证](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/inner_monologue_20261210/source/interpret_widowx/LICENSE)
- [评测接口补丁](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/inner_monologue_20261210/widowx-integration.patch)
- [适配说明](README.md)

服务器结果目录：/path/to/existing-widowx-project/results/inner-monologue-20261210。
