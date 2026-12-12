# Inner Monologue 第三方源码的 WidowX 适配

Inner Monologue 原作者的项目页提供论文、实验说明与演示。公开项目仓库提供网页文件。本实验使用 RSS 2024 InterPreT 仓库在 `f0754ff8834ef991d07ccb873cb0350a128764b9` 提供的 Inner Monologue 基线代码，保留原 MIT 许可。

InterPreT 保留代码的入口是 `LLMPlanAgent.act`，它将近期动作记录交给规划器并取出下一项计划动作。`LLMPlanner._prepare_planning_prompt` 负责组装场景、目标、动作历史和示例，`LLMPlanner.plan_actions` 负责调用语言模型并解析 JSON。适配版中这三个方法与上游的 Python 语法树一致，提示模板也逐字节保留。原版的 Kitchen2D、PDDL 谓词和云端模型接口由 WidowX 适配层替换。

```mermaid
flowchart LR
    A["WidowX 相机和近期动作"] --> B["RynnBrain 判断持物与目标位置"]
    B --> C["InterPreT 组装场景、任务和最近动作记录"]
    C --> D["本地 Qwen2.5-1.5B-Instruct 输出 JSON 计划"]
    D --> E["InterPreT 解析下一项技能"]
    E --> F["OpenVLA 按整任务、抓取或放置指令生成动作"]
    F --> G["WidowX 执行动作"]
    G --> A
```

每个回合先执行完整任务指令。第 13 个控制步首次规划，之后每执行约 8 步完整任务或 10 步子技能重新观察和规划，放置过程中确认掉落时也可重新规划。规划器接收最近 8 帧推断的持物状态和目标关系、最多五条近期技能及持物反馈、夹爪命令与剩余预算。JSON 生成限于当前允许的技能序列，包含抓取和放置的计划也只执行当前第一项，然后根据新观测重规划。

允许抓取需要连续两次判空，并满足连续闭爪至少 4 步或连续小动作至少 6 步。允许放置需要连续两次判断持物，并连续闭爪至少 4 步。目标位置判断作为规划提示，仿真的任务成功标记负责终止与评分。

OpenVLA Base 和期中 v3 LoRA 各跑直跑及源码适配组。四组均使用 `config/formal_layouts.json`，T1、T2 各 10 个布局，5 Hz、最多 60 步。每回合重新配置场景并核对初始状态和首帧。对照指标同时纳入上一轮 RynnBrain 规则 Agent 的对应结果。它与本轮共用视觉模型，但取帧、反馈内容、切换条件和技能窗口均有差异。

源码位于 [适配控制器](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/inner_monologue_20261210/source/widowx_inner_monologue.py) 和 [上游规划方法移植](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/inner_monologue_20261210/source/interpret_widowx/planner.py)。[评测接口补丁](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/inner_monologue_20261210/widowx-integration.patch) 仅包含仿真脚本、视频服务和启动脚本的接入变更。[上游校验值](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/inner_monologue_20261210/upstream.sha256) · [本轮配置校验值](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/inner_monologue_20261210/protocol.sha256) · [MIT 许可](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/inner_monologue_20261210/source/interpret_widowx/LICENSE)。

服务器项目根目录为 `/path/to/existing-widowx-project`。例如，使用空闲 GPU、端口与新标签重跑 v3 LoRA 适配组。

```bash
CUDA_VISIBLE_DEVICES=3 RECONFIGURE_EACH_EPISODE=1 bash scripts/run_eval.sh \
  inner-monologue-v3-replay checkpoints/midterm-v3 inner-monologue config/formal_layouts.json 10 18653
```

原论文及作者资料见 [Inner Monologue](https://innermonologue.github.io/) 与 [CoRL 论文](https://proceedings.mlr.press/v205/huang23c.html)。第三方实现见 [InterPreT 固定提交](https://github.com/hmz-15/Interactive-Predicate-Learning/tree/f0754ff8834ef991d07ccb873cb0350a128764b9)。
