# 视频反馈模型复现与评测口径

从服务器项目根目录执行。使用现有的四组 `results/vision-agent-matched-*` 仿真视频与日志。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=external/roboprogress-94a5d9415b05efc96b52bc4a20b05fab98e57f7f
CUDA_VISIBLE_DEVICES=2 .roboprogress/bin/python scripts/evaluate_roboprogress_formal.py \
  --root . --model models/roboprogress-8163030 \
  --processor models/qwen3-vl-4b-processor \
  --output results/roboprogress-curves-20261209.json

CUDA_VISIBLE_DEVICES=2 .rynnbrain52/bin/python scripts/evaluate_rynnbrain_formal.py \
  --root . --reference results/roboprogress-curves-20261209.json \
  --model models/rynnbrain11-2b --output results/rynnbrain-formal-20261209.json
```

- RoboProgress 使用 Transformers 4.57.6；RynnBrain 使用模型卡推荐的 Transformers 5.2.0。两边使用 PyTorch 2.13.0、BF16 和 SDPA；RynnBrain 的线性注意力使用 PyTorch 实现。
- RynnBrain 使用 [Hugging Face 官方模型](https://huggingface.co/Alibaba-DAMO-Academy/RynnBrain1.1-2B/tree/36069aa841fc58f500d307316cbfdf379777ce8a) 的配置与分词器，以及 [ModelScope 官方镜像](https://modelscope.cn/models/DAMO_Academy/RynnBrain1.1-2B) 的同字节权重。服务器权重大小为 4,426,558,864 字节，SHA-256 为 `2819d84441c27c18c403c1302f60ff1ba2c9cfcdc989657bf6589e8cd11a7e6d`。
- 整任务指标衡量对已有回合的识别结果；本轮没有运行接入新模型后的闭环。T1 的 3 个成功回合分布在 2 个布局，T2 的 7 个成功回合分布在 3 个布局。相同布局下不同策略有时生成相同轨迹，报告以回合为统计单位。
- 空夹片段使用闭合指令与仿真持物标签定义。夹爪的可见开合、接触和物体位置可能存在时间差。RoboProgress 的抓取完成概率是当前持物的代理；RynnBrain 的最终位置问答与仿真完成条件也可能存在语义差异。
- RynnBrain 原始结果仅保留离散回答，未计算 AUROC。RoboProgress 逐帧曲线取自完整回合调用，供事后复盘；在线复核使用当时可见的前缀。原 CNN 的先导实验和本批正式回放使用不同样本，不能直接用先导数值比较。
