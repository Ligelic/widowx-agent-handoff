# 视频反馈 Agent：T1、T2 闭环对照

三组都使用 OpenVLA-7B + 期中 v3 LoRA。直跑组始终使用环境任务指令；另两组分别加入 RoboProgress 或 RynnBrain 视觉反馈，由同一规则 Agent 选择「继续整任务、重新抓取、执行放置」。仿真器的任务成功标记用于计分，当前持物标签用于事后分析。

本实验衡量在固定动作模型上加入 Agent 的效果。两种 Agent 各自与 v3 直跑配对，报告 T1（勺子放到毛巾上）、T2（茄子放进篮子）各 10 个独立布局的成功数、成功率变化和 B-SimplerScore（两项成功率的平均值）。课程要求的 Base 与 Final 对照单独衡量 LoRA 微调效果。

## 闭环结果

| 执行策略 | T1 成功数 | 相对直跑 | T2 成功数 | 相对直跑 | B-SimplerScore |
|---|---:|---:|---:|---:|---:|
| OpenVLA v3 直跑 | 0/10 | — | 2/10 | — | 10% |
| OpenVLA v3 + RoboProgress Agent | 1/10 | +10 个百分点 | 2/10 | 0 个百分点 | 15%（+5 个百分点） |
| OpenVLA v3 + RynnBrain Agent | 0/10 | 0 个百分点 | 2/10 | 0 个百分点 | 10%（持平） |

60 个回合全部有效。同一任务的布局编号、环境种子、初始状态与首帧哈希在三组间逐一匹配。RoboProgress Agent 在 T1 增加 1 个成功回合；RynnBrain Agent 在两项任务的成功数均与直跑相同。两种 Agent 都在 T2 布局 15 把失败变成成功，同时在布局 6 丢失了直跑的成功。

## 配对案例

- **T1 布局 11。** 直跑和两种 Agent 都曾抓到勺子。直跑未形成连续持物，60 步内未完成。RoboProgress 组在动作索引 14 和 24 判断为空夹并切入抓取，两次切换时仿真标签均显示已持物。该组在索引 15 达到连续持物，在第 56 步完成。RynnBrain 组在索引 14 选择放置，最终未完成。[直跑与 RoboProgress 同屏视频](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/cases/T1_layout11_direct_vs_roboprogress.mp4)
- **[T2 布局 15](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/cases/T2_layout15_direct_vs_roboprogress.mp4)：** 三组均抓稳茄子。两种 Agent 在索引 26 确认持物并切入放置，均在第 42 步完成。直跑在 60 步内未完成放置。
- **[T2 布局 6](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/cases/T2_layout6_direct_vs_roboprogress.mp4)：** 两种 Agent 在索引 18 和 36 以反馈长时间未改变为由切入抓取，均未抓到茄子。直跑在第 59 步成功。这两个布局体现了技能切换带来的收益和损失。配对视频已留在服务器 `results/video-agent-closed-loop/cases/`。

## 反馈与执行效率

| 设置 | T1 平均步数 | T1 平均用时 / 秒 | T2 平均步数 | T2 平均用时 / 秒 |
|---|---:|---:|---:|---:|
| 直跑 | 60.0 | 22.88 | 57.7 | 19.06 |
| RoboProgress Agent | 59.6 | 25.50 | 56.6 | 19.29 |
| RynnBrain Agent | 60.0 | 23.92 | 56.3 | 18.66 |

计时覆盖每回合初始化、推理请求和仿真推进。RoboProgress 的反馈累计每回合平均耗时为 T1 2.64 秒、T2 0.73 秒；RynnBrain 分别为 0.75 秒和 0.22 秒。T2 的均值混合了完成与超时回合；共同完成的布局 1 中，直跑、RoboProgress Agent、RynnBrain Agent 分别用 38、44、41 步。

T1 在闭合命令后，RoboProgress 把 34/47 次实际空夹打到 0.7 以上（含 0.7），RynnBrain 把 42/42 次空夹答成 YES。两组分别有 7/7、9/11 次切入放置时实际为空夹。T2 空夹切入放置分别为 1/2、0/2。这里按在线采样和切换次数计数；任务成功率仍按回合计数。

逐回合记录：[直跑](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_closed_loop/direct/summary.json)、[RoboProgress](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_closed_loop/vision-roboprogress/summary.json)、[RynnBrain](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_closed_loop/vision-rynnbrain/summary.json)。另附[指标表](video_closed_loop/comparison/metrics.csv)、[配对结果](video_closed_loop/comparison/paired_cases.json)、[在线反馈统计](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_closed_loop/comparison/video_feedback_diagnostics.json)和[权重与布局校验值](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_closed_loop/comparison/layout_and_adapter.sha256)。

## 工作流与复现

```mermaid
flowchart LR
    A["任务指令、当前画面与历史帧"] --> B["视频模型判断当前持物"]
    B --> C["规则 Agent：连续两次确认状态"]
    C --> D["继续整任务 / 重抓 / 放置"]
    D --> E["OpenVLA v3 生成机械臂动作"]
    E --> F["WidowX 仿真执行"]
    F --> A
    F --> G["记录任务成败、步数与耗时"]
```

视频组每两步更新一次反馈。若上一条夹爪命令是打开，直接记录低分；若是闭合，则在当前回合前缀均匀取 8 帧（不足时复制末帧）。RoboProgress 以抓取指令的末帧完成概率作为持物分数；RynnBrain 对「当前是否夹持物体」作答，YES/NO 转为 1/0，无法判断时不计入连续确认。沿用原规则 Agent 的 0.7／0.3 阈值、连续两次确认和技能窗口。两组分别在服务器独立运行，各执行 T1、T2 各 10 回合，每回合最多 60 步。

[离线视频判断](video_feedback_evaluation.md)用同一批已录制轨迹分析持物识别和可能的误切换。离线回放的分母可能是四种旧策略合计的 40 条轨迹，也可能是符合筛选条件的片段数。主结果的分母始终是每种执行策略、每项任务各 10 个闭环回合。

[结论适用范围](video_agent_closed_loop_notes.md)

复现命令（服务器项目根目录，使用三张同型号 GPU 并行评测）：

```bash
pids=()
for pair in direct:0:18920 vision-roboprogress:1:18921 vision-rynnbrain:2:18922; do
  IFS=: read -r mode gpu port <<< "$pair"
  CUDA_VISIBLE_DEVICES="$gpu" RECONFIGURE_EACH_EPISODE=1 bash scripts/run_eval.sh \
    "video-agent-closed-loop-$mode" checkpoints/midterm-v3 "$mode" config/formal_layouts.json 10 "$port" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then exit "$status"; fi

.openvla/bin/python scripts/compare_rollouts.py \
  results/video-agent-closed-loop-direct/direct/summary.json \
  results/video-agent-closed-loop-vision-roboprogress/vision-roboprogress/summary.json \
  results/video-agent-closed-loop-vision-rynnbrain/vision-rynnbrain/summary.json \
  --output-dir results/video-agent-closed-loop/comparison
```
