# WidowX 视觉反馈 Agent 复现

在服务器项目目录 `/path/to/existing-widowx-project` 运行。沿用期末项目的 `.openvla` 和 `.sim` 环境。动作推理用 `models/openvla-7b`，期中 LoRA 用 `checkpoints/midterm-v3`，Bridge 动作归一化键为 `bridge_orig`。仿真采用 SimplerEnv `eddb5690749a1e34267807c0f7b5eede323918d7`、ManiSkill2_real2sim `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682` 和项目 NVIDIA EGL 配置。

## 采集与训练

```bash
CUDA_VISIBLE_DEVICES=0 COLLECT_GRASP=1 bash scripts/run_eval.sh \
  vision-agent-collect-base - direct config/dev_layouts.json 14 18834
CUDA_VISIBLE_DEVICES=1 COLLECT_GRASP=1 bash scripts/run_eval.sh \
  vision-agent-collect-v3 checkpoints/midterm-v3 direct,fixed config/dev_layouts.json 14 18835

CUDA_VISIBLE_DEVICES=0 .openvla/bin/python scripts/train_grasp.py \
  results/vision-agent-collect-base/direct/summary.json \
  results/vision-agent-collect-v3/direct/summary.json \
  results/vision-agent-collect-v3/fixed/summary.json \
  --output-dir results/vision-agent-dev
```

开发轨迹的压缩文件与视频同名，扩展名为 `.npz`。里面包括分辨率为 128×96 的 RGB 序列、执行后的夹爪命令和逐步持物标签。第 0 帧为 reset，标签数组的第 0 项对应第 1 帧。夹爪命令 −1 表示关闭，+1 表示打开。

## 运行对照

Qwen 使用 `Qwen/Qwen2.5-1.5B-Instruct` revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。将该版本的 `config.json`、`tokenizer.json`、`tokenizer_config.json` 和 `model.safetensors` 放入 `models/qwen25-15b-instruct-989aa79`。四组运行可各用一张同型号 GPU，也可按下方命令顺序运行。

```bash
export GRASP_MODEL=results/vision-agent-dev/grasp_model.pt
export PLANNER_MODEL=models/qwen25-15b-instruct-989aa79
export RECONFIGURE_EACH_EPISODE=1
for pair in direct:2 recover:3 vision-rule:0 vision-llm:4; do
  mode="${pair%:*}"
  gpu="${pair#*:}"
  CUDA_VISIBLE_DEVICES="$gpu" bash scripts/run_eval.sh \
    "vision-agent-matched-$mode" checkpoints/midterm-v3 "$mode" config/formal_layouts.json 10 18838
done

.openvla/bin/python scripts/compare_rollouts.py \
  results/vision-agent-matched-direct/direct/summary.json \
  results/vision-agent-matched-recover/recover/summary.json \
  results/vision-agent-matched-vision-rule/vision-rule/summary.json \
  results/vision-agent-matched-vision-llm/vision-llm/summary.json \
  --output-dir results/vision-agent-matched/comparison
```

`stage_trace[k].grasp_probability` 对应执行第 `k` 个动作前的图像。用 `stage_trace[k-1].grasp_now_label` 校验该概率。每回合的 `rollout_seconds` 含环境初始化、模型请求和仿真推进时间，视频编码在计时结束后执行。视觉耗时和 Qwen 耗时包含各自的本地 HTTP 请求，均包含在 Agent 总耗时内。

## 指标的适用范围

按固定布局作配对比较，每任务 10 回合。四折验证的阈值统计按单帧计算，实际 Agent 还会要求连续两次越过阈值。视觉模块和 Qwen 的性能结论对应当前 v3 动作权重。若组员更换期末 checkpoint，使用同一新权重再比较直跑与所选 Agent。

首轮使用原评测脚本复用场景。同一布局和种子下，部分回合的物体初始位姿有差异。例如 T2 布局 18 的直跑和 recover 都用完整任务指令，两者从第 3 个动作开始分叉。改为每回合重建场景后重新执行四组，比较脚本按布局核对初始仿真状态和首帧图像的 SHA-256。原试跑记录保留在服务器的 `results/vision-agent-formal-*`。

期末 Agent 汇报使用重建场景后的 `vision-agent-matched-*` 结果。项目首页另列的前期动作反馈恢复评测来自旧的 `results/formal-*`。本地 `formal/` 归档了四组逐步日志、正式汇总和权重与布局校验值。用归档日志重新生成的四份汇总文件与服务器导出一致。

截至 2026 年 12 月 9 日，项目目录仍使用期中 v3 权重进行 Agent 对照。RoboProgress 权重通过客户端暂存、上传并校验后，在 RTX A6000 上离线完成 T1 试验。见 [RoboProgress 试验与复现命令](roboprogress_pilot/README.md)。
