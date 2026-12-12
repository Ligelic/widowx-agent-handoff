# 框架、接口与策略索引

动作模型接收当前相机图像和一条自然语言指令，输出下一步机器人动作。Agent 在动作模型外层观察进展、选择继续整任务或临时换子指令；仿真器仍负责执行、终止和评分。

```mermaid
flowchart LR
  W[WidowX 相机与任务] --> V[反馈：夹爪命令、时序 CNN 或视频模型]
  V --> P[选择：规则、本地模型或 GPT]
  P --> I[整任务 / 抓取 / 放置指令]
  I --> A[OpenVLA 或 Octo]
  W --> A
  A --> S[仿真推进一步]
  S --> W
  S --> E[官方成功标记与离线诊断]
```

## 四个主要入口

| 模块 | 文件 | 责任 |
| --- | --- | --- |
| 调度 | [run_eval.sh](../scripts/run_eval.sh) | 启动动作服务，可选视频、视觉计划、GPT 服务；等待就绪、执行评测、退出时清理自己的服务 |
| 仿真和记账 | [evaluate_openvla_widowx.py](../scripts/evaluate_openvla_widowx.py) | 读取固定布局、桥接动作、执行回合、首帧/状态哈希、输出逐步轨迹和视频 |
| 动作 | [serve_openvla.py](../scripts/serve_openvla.py)、[serve_octo.py](../scripts/serve_octo.py) | 本地 HTTP 动作服务；OpenVLA 使用 `bridge_orig` 反归一化和 greedy 解码；Octo 使用独立动作适配器 |
| 反馈和决策 | [widowx_skill_agent.py](../scripts/widowx_skill_agent.py)、[widowx_vision_agent.py](../scripts/widowx_vision_agent.py)、[widowx_inner_monologue.py](../scripts/widowx_inner_monologue.py) | 动作规则、视觉反馈 Agent、Inner Monologue 适配，维护技能和短时历史 |
| 支持模块 | [serve_video_feedback.py](../scripts/serve_video_feedback.py)、[visual_skill_planning.py](../scripts/visual_skill_planning.py)、[inner_visual_planning.py](../scripts/inner_visual_planning.py)、[openai_compat_planner.py](../scripts/openai_compat_planner.py) | 视频反馈与视觉计划接口、文本 GPT 规划器 |
| 汇总 | [compare_rollouts.py](../scripts/compare_rollouts.py) | 核对配对条件、逐布局翻转、成功率与实际耗时 |

在线 Agent 使用相机和自己执行过的动作，不读取仿真器的抓取真值。仿真真值在 `stage_trace` 标注 `grasp_now_label`、`continuous_grasp_label`，供离线看误报和失败阶段。`agent_events` 能看到切换步数、原因、候选集合和技能；技能不是固定坐标脚本，送给低层模型的指令改变后，低层仍会重新从图像预测动作。

## 策略选择

以下策略名是 `run_eval.sh` 第三个参数。默认 `ACTION_BACKEND=openvla`、`VISION_SCHEDULE=legacy`；每组使用新标签。

| 策略 | 在线反馈 | 选择方式与开关 |
| --- | --- | --- |
| `direct` | 无 | 始终给完整任务指令；每个动作权重都需要这一组 |
| `fixed`、`affordance`、`recover` | 夹爪命令和动作历史 | 早期的固定阶段、动作规则与短时恢复；研究演进用 |
| `vision-rule` | 时序 CNN、夹爪动作 | 规则；需要 `GRASP_MODEL` |
| `vision-llm` | 同一时序 CNN | 默认 Qwen2.5-1.5B-Instruct 对候选技能打分，需 `PLANNER_MODEL`；`GPT_PLANNER=1` 改为兼容 API 的文本规划 |
| `vision-roboprogress`、`vision-rynnbrain` | RoboProgress 抓取分数或 RynnBrain 视频问答 | 默认旧规则；`VISION_SCHEDULE=guarded` 为修正规则；`model-plan` 为模型规划；`no-timer` 用于定时重试消融 |
| `inner-monologue` | RynnBrain 的持物和目标位置判断 | 默认独立的 Qwen2.5-1.5B-Instruct，受限 JSON 生成；`GPT_PLANNER=1` 使用同一适配框架和 GPT 文本规划 |
| `inner-monologue-roboprogress`、`inner-monologue-rynnbrain` | RynnBrain 的持物和目标位置判断 | 适配框架保留候选与历史，分别使用 RoboProgress 或 RynnBrain 做规划。RoboProgress 根据分数映射技能，RynnBrain 从允许计划中选；无需 `VISION_SCHEDULE=model-plan` |

自建 Agent 的核心是“反馈→候选→下一项技能→执行→复查”。它参考 Inner Monologue 的闭环反馈，也借鉴 SayCan 的候选技能思路。它没有使用 SayCan 的语言分数乘学习可供性分数。早期视频规则在状态不变 18 步时会干预，Octo 还会在指令变化时丢掉历史。修正版依靠连续判空、闭爪/停滞和剩余预算作触发，顺利运行时保持完整指令；Octo 加 `OCTO_KEEP_HISTORY=1` 保持图像和动作集成历史。

Inner Monologue 源码适配使用 **InterPreT 第三方基线**，提交 `f0754ff8834ef991d07ccb873cb0350a128764b9`。当前版本保留上游提示模板、`LLMPlanAgent.act` 和 `LLMPlanner` 的提示组装/解析，再以 WidowX 场景谓词、RynnBrain 反馈和本地技能替换原 Kitchen2D 适配。回合先跑整任务，首次第 13 个控制步规划；一般每约 8 步整任务或 10 步子技能重新规划。只执行计划当前第一项；连续两次状态反馈、夹爪记录以及剩余步数约束候选。详见[适配记录](../artifacts/vision_agent/inner_monologue_20261210/README.md)与[上游许可](../scripts/interpret_widowx/LICENSE)。归档目录的历史补丁用于追溯，当前 `scripts/` 已集成，无需再应用。

GPT 接入只改变技能选择，CNN/RynnBrain 和低层 OpenVLA 继续独立运行。自建模式把持物状态、执行预算与允许技能送给 GPT；源码适配送提示和全部允许 JSON 计划。不可解析或越界的输出回退到允许的 `full`（适用时）。API 用量日志只记录有非空内容的成功返回，不能单用它统计错误和回退次数；还要核对回合异常、规划事件和服务日志。

## 已观察到的不适配点

- 这两项任务的子技能很短，很多动作一直沿完整指令更稳定。频繁换指令可能打断已经形成的动作序列，而提高模型语言规划能力无法直接修复夹取精度。
- RoboProgress 的抓取完成分数来自短视频和子指令，分数高与“此刻稳定持物”有差异；RynnBrain 的 YES/NO 也可能把接近、遮挡或已放下当作持物。反馈模型适合先作可供性或诊断，再验证是否值得直接规划。
- `model-plan` 同时改变了规划周期和技能选择；它和规则版的成绩差衡量整个接法。若想判断仅替换规划器的作用，应固定反馈、触发和候选条件，只换选择函数。
