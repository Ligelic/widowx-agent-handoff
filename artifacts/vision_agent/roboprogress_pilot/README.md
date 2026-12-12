# RoboProgress 的 T1 离线试验

RoboProgress 已在 RTX A6000 上完成 T1 离线试验。它对真实持物的召回较高，同时将 11/13 个空夹片段判为持物；两种原生分数的 AUROC 也都低于现有 CNN。本轮保留原来的放置切换逻辑。

本试验检查 RoboProgress 能否在放置前提供持物反馈。取三种采集策略的 T1 开发轨迹，在 Agent 每两步一次的采样时点上，按轨迹选取第一个持续闭合且空夹的片段，以及第一个持续闭合且实际持物的片段；轨迹出现其中一种状态就贡献一种片段。每种状态要求当前及前两帧一致。得到 13 个布局的 26 个片段，其中两类各 13 个。

CNN 使用原来的 0.7 持物阈值。四折划分沿用原试验，同一个布局的所有策略留在同一折，每个片段用留出其布局的模型预测。RoboProgress 从原始相机视频读取截至判定时刻的图像，按作者的建议缩放为 320×240，任务指令为 `pick up the spoon`。用末帧的抓取任务完成概率作为持物分数，阈值先固定为 0.5，同时记录 AUROC、延迟和峰值显存。

| 模型 | 持物确认 | 空夹误报 | AUROC |
|---|---:|---:|---:|
| 时序 CNN（阈值 0.7） | 9/13 | 4/13 | 0.763 |
| RoboProgress 抓取完成概率（阈值 0.5） | 12/13 | 11/13 | 0.642 |

同时要求 CNN 和 RoboProgress 过阈值，持物确认和空夹误报仍为 9/13 和 4/13，两个模型都放行了 CNN 的全部 4 个空夹误报。直接用进度分数排序的 AUROC 为 0.639；所有片段的末帧子任务均为 `pick`。RoboProgress 在 BF16、SDPA、320×240 图像输入下，预热后的单次推理中位数为 367 毫秒，P95 为 376 毫秒，PyTorch 峰值分配显存为 8,981 MiB。

[正式对照的逐片段结果](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/roboprogress_pilot/t1.json)包含同一批片段的两个模型分数。[独立 CNN 试跑](https://github.com/Ligelic/widowx-agent-handoff/blob/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/artifacts/vision_agent/roboprogress_pilot/t1_cnn_baseline.json)使用相同片段和布局留出规则，在另一环境重训时得到 8/13 持物确认、2/13 空夹误报、AUROC 0.769。上表采用同次评测的 CNN 基线；两次 CNN 执行均优于 RoboProgress 单独使用时的空夹误报率。这个小样本试验用于筛选持物信号，正式成功率仍见[配对评测](../results.md)。

模型代码使用 [RoboProgress 官方实现](https://github.com/paulpacaud/roboprogress/tree/94a5d9415b05efc96b52bc4a20b05fab98e57f7f)。RoboProgress 权重 revision 为 `816303059f91f8dbc107e0bc948282c3b8610acf`，Qwen3-VL 处理器 revision 为 `ebb281ec70b05090aa6165b016eac8ec08e71b17`。在服务器项目根目录运行：

```bash
CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=external/roboprogress-94a5d9415b05efc96b52bc4a20b05fab98e57f7f \
.roboprogress/bin/python scripts/evaluate_roboprogress.py \
  --model models/roboprogress-8163030 --processor models/qwen3-vl-4b-processor \
  --output results/roboprogress-pilot/t1.json
```
