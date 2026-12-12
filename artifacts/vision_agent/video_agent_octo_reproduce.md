# Octo 闭环对照：复现配置

在服务器 `/path/to/existing-widowx-project` 运行。模型和依赖均在服务器下载。`models/octo-small-1.5` 为 `rail-berkeley/octo-small-1.5` 的 `dc9aa3019f764726c770814b27e4ab0fc6e32a58` 版本，使用 `300000/default/checkpoint`。源代码为 Octo `241fb3514b7c40957a86d869fecb7c7fc353f540`，期中项目的 `octo_bridge_policy.py` 位于 `external/octo-course-source/scripts/`。沿用适配器的图像预处理、动作缩放 0.8、夹爪阈值 0.5、反归一化掩码和时序动作集成。`models/t5-base` 提供 T5 配置和分词器。

`.octo` 环境使用 JAX/JAXLIB 0.4.30、Flax 0.8.5、Orbax 0.5.23、TensorFlow CPU 2.15.0 和 TensorStore 0.1.64。Octo 源码的一处 `PRNGKey` 类型别名改用 `jax.Array`，补丁和实际版本记录见本轮实验附件。Octo 在 CPU 推理，仿真渲染和视频反馈用 RTX A6000。三个条件各用 16 个 CPU 核和一张同型号 GPU。视频反馈模型与 OpenVLA Base 评测使用相同的服务器模型目录，规则仍在 `scripts/widowx_vision_agent.py` 中。

```bash
run=octo-agent-replay
export ACTION_BACKEND=octo OCTO_JAX_PLATFORM=cpu RECONFIGURE_EACH_EPISODE=1 COLLECT_GRASP=0
pids=()
summaries=()
for spec in direct:0:18941:0-15 vision-roboprogress:1:18942:16-31 vision-rynnbrain:2:18943:32-47; do
  IFS=: read -r mode gpu port cores <<< "$spec"
  label="$run-$mode"
  CUDA_VISIBLE_DEVICES="$gpu" taskset -c "$cores" bash scripts/run_eval.sh \
    "$label" - "$mode" config/formal_layouts.json 10 "$port" &
  pids+=("$!")
  summaries+=("results/$label/$mode/summary.json")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then exit "$status"; fi
.openvla/bin/python scripts/compare_rollouts.py "${summaries[@]}" --output-dir "results/$run/comparison"
```

三组使用相同的正式布局、环境种子和每回合扩散种子。每个布局只运行一个扩散种子。指令变化时，期中适配器按原设计重置图像历史和动作集成队列，扩散随机数流继续推进。本轮测量的是整套 Agent 接入的效果，未单独消融历史重置。成功由仿真器标记；持物标签只用于事后分析。执行时间含场景重置、推理及仿真步进，排除视频编码。两种反馈模型的耗时可以在 Octo 三组间对照；OpenVLA 动作推理走 GPU，跨基模耗时需结合设备差异解读。

期中 Octo 的 T2 上限为 120 步，且使用期中评测布局；本轮两项任务都用 60 步，以同协议重跑的 Octo 直跑作为基线。
