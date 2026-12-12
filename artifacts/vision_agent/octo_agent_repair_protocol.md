# Octo Agent 修正试验：设计与复现

这轮固定期中的 Octo-Small 1.5 第 300000 步权重。各条件继续使用 WidowX Visual Matching、5 Hz、最多 60 步和每回合重建场景；同布局的仿真种子和扩散种子相同。正式布局用 `config/formal_layouts.json`。另外从开发池按原顺序取每任务 6 个布局，跳过本轮试跑用的第一个布局，并分配新的配对种子，列表在 `config/octo_repair_supplement.json`。这些布局曾在期中使用，补充组用于检查改动在另一批场景上的表现。

| 运行条件 | 反馈 | 策略 | Octo 指令切换时的历史 |
|---|---|---|---|
| 直跑 | 无 | 完整任务指令 | 不切换 |
| 旧版 Agent | RoboProgress / RynnBrain | 原规则；状态不变满 18 步会重新选择技能 | 重置 |
| 只去掉固定重试 | RoboProgress | 只移除状态不变满 18 步的触发 | 重置 |
| 修正规则 | RoboProgress | 只在失败证据或动作停滞时干预 | 重置 |
| 修正规则并保留历史 | RoboProgress / RynnBrain | 同上一行 | 保留图像历史与动作集成 |

修正规则使用 Octo 的夹爪命令与视频反馈：连续闭爪至少 6 步、且连续两个反馈判空，才启动闭爪后的抓取重试；若夹爪打开，也要连续 6 步动作停滞且反馈判空才重试。抓取和搬运顺利时保留完整任务指令；只有连续闭爪至少 6 步、连续两个反馈判持物且动作停滞，才切到放置。从完整任务指令切入子技能前须预留 10 步执行预算。系统已判持物时，即使发出开爪命令，也用视频确认是否失去持物。Agent 在线不读取仿真器的抓取标签。

`OCTO_KEEP_HISTORY=1` 时，切换指令只替换语言输入，图像历史和时序动作集成继续推进。每个新回合仍清空历史并重新设种子。`VISION_SCHEDULE=no-timer` 只移除固定触发，`VISION_SCHEDULE=guarded` 使用完整修正规则；两者均用原来的反馈模型和阈值。保持默认值可复跑旧版。

先在开发池的 T1、T2 各跑 1 回合，验证真实 Octo 推理、仿真和反馈链路。然后以新标签运行 5 个正式条件，每组两项各 10 回合；旧版两组引用原记录。补充组只比较直跑与 RoboProgress 完整修正版，各跑 12 回合。按仿真器环境成功标记计分。正式布局曾用于诊断四个失败，正式数据用于验证能否恢复这些案例；补充组结果单独列出。本文将“正提升”定义为相对同布局直跑净增加成功回合。

在服务器 `/path/to/existing-widowx-project` 中，用可用 GPU、空闲端口和新标签复跑。例如：

```bash
ACTION_BACKEND=octo OCTO_JAX_PLATFORM=cpu RECONFIGURE_EACH_EPISODE=1 \
  VISION_SCHEDULE=guarded OCTO_KEEP_HISTORY=1 CUDA_VISIBLE_DEVICES=3 \
  taskset -c 48-63 bash scripts/run_eval.sh octo-repair-replay - \
  vision-roboprogress config/formal_layouts.json 10 18953
```

首次起服务与编译会增加首回合用时；比较执行效率时同时看控制步数、视觉请求耗时和回合总用时。更换服务器或 GPU 时也应保留同协议的直跑基线。
