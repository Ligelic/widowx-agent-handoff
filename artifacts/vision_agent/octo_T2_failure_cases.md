# Octo T2：四个成功转失败的配对案例

Octo 直跑成功的四个 T2 布局为 **2、6、13、18**，两个 Agent 都在这四个布局失败。三组在同一布局使用相同权重、初始状态、首帧和扩散种子。第 1–18 步，三组的 Octo 动作一致。第 19 步，两个 Agent 都因 `feedback_unchanged` 将完整任务指令切成抓取指令。虽然两种视觉模型的反馈分数不同，但在这四个布局，两个 Agent 整回合的指令序列、动作和抓取标签均一致。

下文按第 1 步开始计数，每回合最多 60 步。持物与连续抓取来自仿真器；反馈分数用于 Agent 在线切换，夹爪开合命令和实际持物分别记录。

| 布局 | 直跑第几步成功 | Agent 的失败环节 | 三组并排视频 |
|---|---:|---|---|
| 2 | 56 | 抓稳晚了 10 步，超时时仍夹着茄子 | [布局 2](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/case_review/t2_layout2.mp4) |
| 6 | 40 | 首次抓住晚了 26 步，后续将开爪指令当作失去持物 | [布局 6](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/case_review/t2_layout6.mp4) |
| 13 | 34 | 刚抓到便切回抓取，下一步开爪丢失茄子 | [布局 13](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/case_review/t2_layout13.mp4) |
| 18 | 57 | 抓取尚未稳定即切到放置，之后未能维持夹持 | [布局 18](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_octo_closed_loop/case_review/t2_layout18.mp4) |

**布局 2（种子 3102）：最后抓稳了，来不及放下。** 直跑第 41 步抓住、第 45 步形成连续抓取，第 56 步在篮中松开并成功。两个 Agent 在第 19 和第 37 步重试抓取；第 40–41 步短暂持物，第 42 步失去持物。它们第 51 步重新抓住，第 55 步形成连续抓取并切入放置，只剩第 55–60 步六次动作。结束时夹爪仍夹着篮子上方的茄子，仿真器未判定物体到达目标。

**布局 6（种子 3106）：抓取推迟，放置流程中途退出。** 直跑第 26 步抓住、第 30 步抓稳，第 40 步达到目标位置。两个 Agent 第 19 和第 37 步重试，第 52 步才首次抓住；第 55 步切到放置后，Octo 输出开爪命令。仿真器到第 60 步仍记录持物，但 Agent 在第 57、59 步依据开爪命令把反馈直接置零，于第 59 步判为失去持物并返回完整指令。结束时茄子仍在水槽区域，未到篮子。

**布局 13（种子 3113）：重试打断了刚形成的抓取。** 三组第 18 步均已抓住茄子。第 19 步，RoboProgress 的持物分数为 0.162，RynnBrain 为 0，两组都沿用空夹状态并启动重试。此时直跑继续给出闭爪命令，两个 Agent 切换后给出开爪命令，同一步失去持物，此后未再次抓到。直跑第 22 步形成连续抓取，第 34 步完成。

**布局 18（种子 3118）：看到短暂持物后过早切到放置。** 直跑第 41 步抓住、第 45 步抓稳，第 57 步成功。两个 Agent 第 37 步在抓取子指令下抓住茄子，第 39 和第 41 步连续得到高分，于第 41 步切到放置；切换前连续持物四步，尚未达到本回合的连续抓取标记。第 41 步短暂失去持物，第 42–44 步重新持物，第 45 步再次失去，期间夹爪命令始终为闭合。之后未再次抓住，茄子最终留在水槽中。

下一轮最直接的对照是分别取消固定时点的重试、延后刚闭爪后的切换，再单独测试保留 Octo 的图像和动作历史。实验设计及适用范围见[复现说明](video_agent_octo_reproduce.md)。
