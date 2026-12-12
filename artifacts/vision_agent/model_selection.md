# 后续具身 Agent 模型选型

核对日期：2026 年 12 月 9 日。现有 Qwen2.5-1.5B-Instruct 读取 CNN 给出的持物状态，在允许的技能之间选择。两种视觉 Agent 总分相同，且 T1 的 9 次放置切换均发生在未持物时。下一轮优先改进进入放置前的视觉复核，沿用 OpenVLA 执行低层动作。

| 优先级 | 模型 | 在项目中的角色 | 本地部署依据 |
|---|---|---|---|
| 1 | [RoboProgress-Qwen3VL-4B](https://huggingface.co/paulpacaud/RoboProgress-Qwen3VL-4B) | 用任务指令和一段时序图像估计进度、当前子任务、目标框和完成概率。默认沿输入序列均匀抽取 8 帧。可用来核对抓取到放置之间的进度是否发生变化。 | [作者仓库](https://github.com/paulpacaud/roboprogress)于 2026 年 12 月 7 日开放推理代码与 BF16 权重。作者估计推理需要约 10 GB 显存。论文见 [arXiv](https://arxiv.org/abs/2612.10013)。 |
| 2 | [RynnBrain 1.1 2B](https://huggingface.co/Alibaba-DAMO-Academy/RynnBrain1.1-2B) | 用短视频回答「勺子是否被提起并随夹爪移动」，直接输出持物、空夹或无法判断。适合和原 CNN 比较持物判断。 | [官方权重文件](https://huggingface.co/Alibaba-DAMO-Academy/RynnBrain1.1-2B/tree/main)约 4.43 GB，有本地推理示例。 |
| 3 | [RynnValue-4B](https://huggingface.co/Alibaba-DAMO-Academy/RynnValue-4B) | 用视频和指令估计完成所需时间，并分析轨迹成败。适合离线分析停滞和放置失败。 | [官方权重仓库](https://huggingface.co/Alibaba-DAMO-Academy/RynnValue-4B/tree/main)约 10.3 GB，模型卡提供本地推理流程。 |

[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)也适合做通用多模态对照。若只替换文本选技能模块，则保持 CNN 输出、候选集和触发规则不变。这个对照回答的是更换规划器能否改善决策。

## 验证方案

1. **离线回放。** 复用已有的 84 条开发轨迹和按布局划分的四折，截取闭合后空夹、抓住后抬起、搬运掉落和正常放置的前缀。模型只看决策时刻及之前的图像；优先读取源视频以保留勺子细节，按已有步号与标签对齐。在开发折确定规则与阈值，在留出折与 CNN 比较空夹误报率、持物召回率、状态变化检测延迟和单次推理耗时。RoboProgress 的原生输出是进度、子任务和完成概率；先核对这些信号能否在 T1 区分抓空与真持物，再决定能否用来复核切换。
2. **接入闭环。** 如果短视频反馈减少空夹误报，先让 CNN 保持原频率，只在准备进入放置时触发复核。复核确认后进入放置，空夹时继续抓取，无法判断时保留当前技能。使用同一 v3 权重、同一份正式布局、同一个规则规划器，比对放置门控变化前后的成功率、实际持物切换比例和回合墙钟耗时。
3. **服务器运行。** 在 RTX A6000 48 GB 上用独立 Python 环境和独立 GPU 试跑，沿用 OpenVLA 环境。RoboProgress 使用作者仓库的 `RoboProgress.from_pretrained` 和 `model.predict(task, frames)`，先运行自带示例，再输入 T1 回合前缀。先记录峰值显存及预热后的请求延迟，再跑仿真。

[T1 开发布局试验](roboprogress_pilot/README.md)中，RoboProgress 误报了 11/13 个空夹片段，与 CNN 联合判断也未消除其空夹误报。[T1、T2 正式回放](video_feedback_evaluation.md)中，RoboProgress 在 T2 整任务成败排序中取得 0.983 AUROC，RynnBrain 漏判了两项任务的全部成功回合。两种模型接入规则 Agent 后，按[闭环执行对照](video_agent_closed_loop.md)评价任务表现。
