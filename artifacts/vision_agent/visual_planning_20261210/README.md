# 自建 Agent 视觉规划配对评测

在服务器上完成 120 个新增回合。RoboProgress 视觉规划给 OpenVLA Base 增加 1 个成功布局，给 v3 LoRA 减少 1 个成功布局，Octo 的成功布局保持一致。RynnBrain 1.1 2B 直接选择技能时，三种动作模型的成绩均低于各自的修正规则版。

| 动作模型 | 整句直跑 T1 / T2 | RoboProgress 规则版 | RoboProgress 视觉规划 | RynnBrain 规则版 | RynnBrain 视觉规划 |
|---|---:|---:|---:|---:|---:|
| OpenVLA Base | 0/10、2/10 | 0/10、2/10 | **1/10、2/10** | 0/10、2/10 | 0/10、0/10 |
| OpenVLA v3 LoRA | 0/10、2/10 | 1/10、2/10 | 0/10、1/10 | 0/10、3/10 | 0/10、0/10 |
| Octo-Small 1.5 | 0/10、4/10 | 0/10、4/10 | 0/10、4/10 | 0/10、4/10 | 0/10、1/10 |

T1 是把勺子放到毛巾上。T2 是把茄子放进篮子里。按照两项任务成功率的平均值计算 B-SimplerScore，RoboProgress 视觉规划相对同权重直跑的变化依次为 +5、−5、0 个百分点，相对其规则版的变化依次为 +5、−10、0 个百分点。RynnBrain 视觉规划相对同权重直跑的变化依次为 −10、−10、−15 个百分点，相对其规则版的变化依次为 −10、−15、−15 个百分点。

## 工作流

~~~mermaid
flowchart LR
    A["执行 10 步，保留近期视频"] --> B["抽取 8 帧"]
    B --> C["RoboProgress 分别评估抓取和整任务"]
    B --> D["RynnBrain 直接选择技能"]
    C --> E["分数映射到整任务、抓取或放置"]
    D --> F["读取模型选择的整任务、抓取或放置"]
    E --> G["OpenVLA 或 Octo 执行技能"]
    F --> G
    G --> A
~~~

两组从完整任务指令开始，每累计 10 个控制步，从最近最多 16 帧中等距采样 8 帧并规划一次。RoboProgress 接收同一段视频和两条指令，分别评估抓取和整任务。代码结合抓取成功概率、整任务进度变化和近期夹爪动作选择技能。整任务成功分数达到 0.8 时继续完整任务指令。否则，当抓取分数至少为 0.7 且连续闭爪至少 2 步时选择放置。当抓取分数至多为 0.3、进度变化至多为 0.08，且连续闭爪至少 4 步或动作停滞至少 6 步时选择抓取。其余情况继续完整任务指令。RoboProgress 子任务标签只用于分析。RynnBrain 接收视频、任务目标和上一项技能，直接输出 FULL、GRASP 或 PLACE。两组都使用仿真器的任务成功标记结束和评分。

上一轮规则版每两步检查反馈，按持物变化、闭爪和动作停滞触发干预。这轮将触发方式和技能选择一起替换为每十步规划。因此表格比较的是两套完整的 Agent 接法。

## 轨迹分析

- **OpenVLA Base，T1 布局 18。** 直跑与 RoboProgress 规则版都未抓到勺子。视觉规划在完成 20 步后读取到抓取成功分数 0.050、进度变化 0.018，切到抓取。完成 30 步后切回整任务，第 42 步首次抓住勺子。完成 50 步后，抓取分数升至 0.945，切到放置，第 58 步成功。T2 保留了直跑成功的布局 6 和 8。
- **OpenVLA v3，T2 布局 6。** 直跑和 RoboProgress 规则版在第 59 步完成。视觉规划组已在第 28 步抓住茄子，完成 30 步后的抓取分数为 0.973，随即切到放置。完成 40 步后夹爪仍持物，模型的抓取分数降至 0.189，进度变化为 −0.012，Agent 切回抓取，最终超时。v3 的 T1 布局 11 也由规则版成功变为视觉规划超时。
- **RynnBrain。** 299 次规划中，297 次选择抓取，2 次选择放置。60 个回合在首次规划时均切到抓取。用两段成功的 T2 直跑视频复查，在各自任务尚未完成、夹爪已经持物的时刻，RynnBrain 的持物问答均返回 YES，技能规划均返回 GRASP。闭环实验里，OpenVLA Base 的 T2 布局 6 第 26 步就已抓住茄子，但接下来三次规划都维持抓取指令，最终超时。[直跑片段复核](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/visual_planning_20261210/rynnbrain_replay.json)
- **Octo-Small 1.5。** RoboProgress 视觉规划保留了 T2 的 2、6、13、18 四个成功布局。RynnBrain 视觉规划只完成布局 6，丢失其余三项。

## 耗时和复现

| 动作模型 | RoboProgress 平均规划耗时 T1 / T2 | RynnBrain 平均规划耗时 T1 / T2 |
|---|---:|---:|
| OpenVLA Base | 4.02 / 3.71 秒 | 0.79 / 0.72 秒 |
| OpenVLA v3 LoRA | 4.07 / 3.85 秒 | 0.79 / 0.73 秒 |
| Octo-Small 1.5 | 3.86 / 3.53 秒 | 0.82 / 0.75 秒 |

表中统计每回合累计规划请求耗时，包含视频传输、模型推理和决策。完整回合时间记录在指标文件中。两轮 Octo 的 CPU 绑定和并行负载不同，回合墙钟时间包含这部分差异。

所有组都使用正式配置 T1、T2 各 10 个布局，5 Hz，每回合最多 60 步。和旧记录按任务、布局和种子配对，并逐项校验初始状态及第一帧的哈希。v3 沿用期中 LoRA，Octo 沿用第 300000 步权重，切换技能时保持图像和动作历史。

服务器根目录为 /path/to/existing-widowx-project。120 段视频和完整逐步轨迹位于 results/visual-planning-20261210-*，批次文件位于 results/visual-planning-20261210。从服务器项目根目录用新标签和空闲端口可使用以下命令复跑。

~~~bash
CUDA_VISIBLE_DEVICES=0 VISION_SCHEDULE=model-plan RECONFIGURE_EACH_EPISODE=1 \
  bash scripts/run_eval.sh visual-planning-base-rp-replay - \
  vision-roboprogress config/formal_layouts.json 10 18870
~~~

[各组指标](metrics.csv) · [逐布局记录](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/visual_planning_20261210/cases.json) · [规划代码](../../../scripts/visual_skill_planning.py) · [启动配置](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/visual_planning_20261210/jobs.tsv) · [配置与权重校验值](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/visual_planning_20261210/protocol.sha256)
