# 期中布局复测报告

复测日期：2026-12-08。模型推理与仿真均在原实验服务器 执行。

**结论：本次使用期中 v3 模型配置完成复测，未复现期中测试成绩。** 期中 v3 在 T2 成功 5/10，本次成功 1/10；期中 v3 在 T1 成功 0/10，本次成功 1/10。本次加载 OpenVLA-7B Base（revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`）和 v3 LoRA（step 300、rank 8，目标层 `q_proj`、`v_proj`）。

## 评测设置

- 从期中 `b_unified` 的历史 summary 提取 20 个环境 seed 和布局 ID，按 seed 重置环境并核对布局。Base、v3 direct、v3 recover 共 60 回合，布局 ID 全部匹配；异常回合 0。
- 输入分辨率 256×256，Lanczos 缩放，控制频率 5 Hz，每回合最多 60 步，greedy 解码。成功条件读取环境 `info.success`。
- v3 adapter SHA256：`cbb158dfffa313aa470e3d71536c34c2a33a4305778c776a4c23cd1fa023c144`。

## 成功回合

| 设置 | 期中 T1 | 期中 T2 | 本次 T1 | 本次 T2 |
| --- | ---: | ---: | ---: | ---: |
| Base | 1/10 | 1/10 | 2/10 | 2/10 |
| v3 direct | 0/10 | 5/10 | 1/10 | 1/10 |
| v3 recover | — | — | 0/10 | 1/10 |

期中 v3 在 T2 成功的 seed 为 `2210、2211、2213、2218、2219`。本次 v3 direct 在 T2 仅 seed `2215` 成功；期中这五个成功 seed 本次均未成功。Base 成功数也从期中 2/20 变为本次 4/20。

复现限制见[复现限制说明](reproduction_limitations.md)。逐回合结果见 [episode_comparison.csv](episode_comparison.csv)，解包后的复测记录见 [raw/](raw/)。
