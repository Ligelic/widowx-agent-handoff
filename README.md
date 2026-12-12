# WidowX 具身 Agent：期末实验交接（轻量版）

这个分支面向已持有 v3 权重的组员。保留实验运行脚本、开发和正式布局、交接文档、结果摘要和时序 CNN。完整轨迹、视频和参考 LoRA 置于[完整归档](https://github.com/Ligelic/widowx-agent-handoff/tree/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449)，可按需取用。基础模型和仿真环境请复用 GPU 服务器上的现有安装。

```bash
git clone --depth 1 --single-branch --branch codex/handoff-lite https://github.com/Ligelic/widowx-agent-handoff.git
cd widowx-agent-handoff
```

也可下载 [轻量 ZIP](https://github.com/Ligelic/widowx-agent-handoff/archive/refs/heads/codex/handoff-lite.zip)，解压后直接阅读交接手册。先用训练组员自己的 v3 做直跑和 Agent 配对。如需同仓库历史参考 LoRA，单独下载 [adapter_config.json](https://raw.githubusercontent.com/Ligelic/widowx-agent-handoff/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/assets/reference-v3/adapter_config.json) 和 [adapter_model.safetensors](https://raw.githubusercontent.com/Ligelic/widowx-agent-handoff/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/assets/reference-v3/adapter_model.safetensors)，放到同一目录，按[资产说明](docs/ASSETS.md)核对哈希。该 adapter 对应我们后续实验的参考权重。

本仓库将期末实际运行的代码、实验配置、结果和操作记录交给负责训练 OpenVLA v3 的组员。下一轮要回答的问题是：**固定同一套 v3 动作模型和同一批起始场景，加入 Agent 后，T1 和 T2 分别有多少改善或退化？**

- T1：把勺子放到毛巾上；T2：把茄子放进篮子。
- 期中记录：Base 为 1/10、1/10；v3 为 0/10、5/10。
- 按历史 seed / 布局复测：Base 为 2/10、2/10；仓库参考 v3 为 1/10、1/10，**未复现期中成绩**。
- 独立期末正式布局：仓库参考 v3 直跑为 0/10、2/10；自建 Agent + GPT 为 1/10、2/10；Inner Monologue 适配 + GPT 为 0/10、2/10。期末的结果只用于对应动作权重和协议。

| 从哪里开始 | 内容 |
| --- | --- |
| [详细交接与运行手册](docs/HANDOFF.md) | GPU 服务器准备、期中权重核对、开发试跑、正式矩阵、比较、故障定位 |
| [架构与策略索引](docs/ARCHITECTURE.md) | 工作流、各组件接口、各后端区别、修改入口 |
| [结果与展示素材](docs/RESULTS.md) | 期中复现、正式结果矩阵、正反例、耗时、原始数据入口 |
| [环境与资产](docs/ASSETS.md) | 服务器现有路径、已测软件栈、基模和资产哈希及来源 |
| [AGENTS.md](AGENTS.md) | 给在此仓库工作的 AI 的接手说明 |
| [早期实验记录](README-experiments-early.md) | 数据设计、LoRA 先导和早期结果；后续批次按结果页区分 |

运行在 **Linux GPU 服务器**。代码与配置位于 `scripts/`、`config/`；项目自有的小型资产位于 `assets/`；结果摘要、配对表和部分逐回合 CSV 在 `artifacts/`。本次新运行输出写到 `results/`（Git 忽略）。
