# OpenVLA Base：T1、T2 视频反馈 Agent 对照

本轮在服务器上使用原始 OpenVLA-7B（`models/openvla-7b`，revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`），不加载期中 v3 LoRA。分别运行整任务指令直跑、RoboProgress + 规则 Agent、RynnBrain 1.1 2B + 同一规则 Agent。每组在 T1（勺子放到毛巾上）和 T2（茄子放进篮子）各运行 10 个布局，共 60 个回合。另用[上一轮 v3 闭环记录](video_agent_closed_loop.md)比较相同执行策略在两套权重上的表现。

三组采用 `config/formal_layouts.json`，每回合重新初始化场景，仿真控制频率为 5 Hz，最多执行 60 步。Agent 的视觉输入、反馈频率、持物阈值与技能切换规则沿用上一轮。仿真器的原生成功标记用于计分，持物标签用于事后分析。B-SimplerScore 等于两项任务成功率的平均值。

## 闭环结果

| 动作权重 | 执行策略 | T1 成功数 | T2 成功数 | B-SimplerScore | 相对同权重直跑 |
|---|---|---:|---:|---:|---:|
| Base | 直跑 | 0/10 | 2/10 | 10% | — |
| Base | RoboProgress Agent | 1/10 | 3/10 | 20% | +10 个百分点 |
| Base | RynnBrain Agent | 1/10 | 3/10 | 20% | +10 个百分点 |
| v3 LoRA | 直跑 | 0/10 | 2/10 | 10% | — |
| v3 LoRA | RoboProgress Agent | 1/10 | 2/10 | 15% | +5 个百分点 |
| v3 LoRA | RynnBrain Agent | 0/10 | 2/10 | 10% | 0 个百分点 |

Base 的 60 个新回合均有效。六组共 120 个回合，在每个正式布局上具有相同的环境种子、初始状态和首帧哈希。Base 上两种 Agent 都新增 T1 布局 10、T2 布局 1 的成功，并保留了直跑时 T2 布局 6、8 的成功。v3 上两种 Agent 的 T2 净收益为 0，且只有 RoboProgress 在 T1 新增一个成功布局。两套权重的 Agent 收益集中在不同布局。

## 代表案例

- [T1 布局 10](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_base_closed_loop/cases/base_T1_layout10_three_way.mp4)：直跑一度抓到勺子，未形成连续持物，60 步内未完成。两个 Agent 在动作索引 18 切入抓取，在索引 20 空夹时提前切入放置，随后分别于索引 23 首次抓到勺子、索引 27 达到连续持物，均在第 51 步完成。该回合显示指令切换改变了动作轨迹，也暴露了持物判断的误报。
- [T2 布局 1](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_base_closed_loop/cases/base_T2_layout1_three_way.mp4)：直跑全程未抓到茄子。两个 Agent 都在索引 18 切入抓取，索引 26 抓到茄子。RoboProgress 在索引 30 切入放置，第 44 步完成；RynnBrain 组在索引 38 切入放置，第 49 步完成。

## 执行效率与反馈

| Base 执行策略 | T1 平均步数 | T1 回合平均用时 | T2 平均步数 | T2 回合平均用时 |
|---|---:|---:|---:|---:|
| 直跑 | 60.0 | 18.59 秒 | 56.5 | 17.93 秒 |
| RoboProgress Agent | 59.1 | 22.19 秒 | 56.5 | 20.48 秒 |
| RynnBrain Agent | 59.1 | 19.74 秒 | 57.0 | 18.95 秒 |

两个 Agent 的成功布局相同。RynnBrain 的视觉请求累计耗时更少：T1、T2 每回合分别为 1.01、0.56 秒，RoboProgress 分别为 3.39、2.21 秒。T1 中 RoboProgress 有 4/7 次、RynnBrain 有 10/13 次切入放置时实际为空夹；T2 两组分别为 1/8、1/6。这里按切换次数计数，任务成功按回合计数。耗时覆盖场景初始化、推理和仿真推进，排除视频编码。

逐回合记录：[Base 直跑](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_base_closed_loop/direct/summary.json)、[Base + RoboProgress](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_base_closed_loop/vision-roboprogress/summary.json)、[Base + RynnBrain](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_base_closed_loop/vision-rynnbrain/summary.json)。另附[六组指标](video_base_closed_loop/comparison/metrics.csv)、[布局配对结果](video_base_closed_loop/comparison/paired_cases.json)、[在线反馈统计](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_base_closed_loop/comparison/task_diagnostics.json)和[评测配置与脚本校验值](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/video_base_closed_loop/comparison/protocol.sha256)。完整回合视频存放在服务器 `results/video-agent-base-20261210-*`。实验结论的适用范围见[附注](video_agent_closed_loop_notes.md)。

## 复现命令

在服务器项目根目录运行，每组使用一张同型号 GPU。启动命令中的 `-` 表示不加载 LoRA。重跑时使用新的实验标签以保留已有结果。

```bash
run=video-agent-base-20261210
pids=()
for pair in direct:0:18930 vision-roboprogress:1:18931 vision-rynnbrain:2:18932; do
  IFS=: read -r mode gpu port <<< "$pair"
  CUDA_VISIBLE_DEVICES="$gpu" RECONFIGURE_EACH_EPISODE=1 COLLECT_GRASP=0 bash scripts/run_eval.sh \
    "$run-$mode" - "$mode" config/formal_layouts.json 10 "$port" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then exit "$status"; fi

.openvla/bin/python scripts/compare_rollouts.py \
  "results/$run-direct/direct/summary.json" \
  "results/$run-vision-roboprogress/vision-roboprogress/summary.json" \
  "results/$run-vision-rynnbrain/vision-rynnbrain/summary.json" \
  results/video-agent-closed-loop-direct/direct/summary.json \
  results/video-agent-closed-loop-vision-roboprogress/vision-roboprogress/summary.json \
  results/video-agent-closed-loop-vision-rynnbrain/vision-rynnbrain/summary.json \
  --output-dir "results/$run/comparison"
```
