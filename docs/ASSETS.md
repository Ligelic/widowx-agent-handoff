# 环境、权重和资产清单

## 现成服务器目录

公开版用 `/path/to/existing-widowx-project` 表示原实验部署目录。该目录已有 `external/`（仿真和上游代码）、`downloads/`（离线 wheels/源码包）、`models/`（低层与视频模型）、`checkpoints/`、`results/`。优先按[交接手册](HANDOFF.md)复用；原服务器上权限不足时，请组员按下列版本在自己可读的目录准备。运行脚本假定目录布局一致，且多数模型加载禁用联网，下载应在跑前在服务器完成。

| 项 | 路径或固定版本 |
| --- | --- |
| OpenVLA Base | `models/openvla-7b`；`openvla/openvla-7b` revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`。下载完整 snapshot（含 processor、remote code、权重索引与分片） |
| 本轮参考 v3 | [完整归档的参考 LoRA](https://github.com/Ligelic/widowx-agent-handoff/tree/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/assets/reference-v3)；原服务器 `checkpoints/midterm-v3/`。权重 SHA256 `cbb158dfffa313aa470e3d71536c34c2a33a4305778c776a4c23cd1fa023c144`。训练方应优先用历史实测权重 |
| 时序 CNN | `assets/grasp_model.pt`；原服务器 `results/vision-agent-dev/grasp_model.pt`。SHA256 `0cf088cb977677fb071db1ab791905d85a41a5bcc53faf74b2438e6f7725450a`。从原运行目录导出 |
| SimplerEnv | `external/SimplerEnv`；`simpler-env/SimplerEnv` 提交 `eddb5690749a1e34267807c0f7b5eede323918d7` |
| ManiSkill2_real2sim | `external/ManiSkill2_real2sim`；`simpler-env/ManiSkill2_real2sim` 提交 `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682`，含场景资源 |
| Qwen 文本规划 | `models/qwen25-15b-instruct-989aa79`；`Qwen/Qwen2.5-1.5B-Instruct` revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| RoboProgress | `external/roboprogress-94a5d9415b05efc96b52bc4a20b05fab98e57f7f`；`paulpacaud/RoboProgress-Qwen3VL-4B` revision `816303059f91f8dbc107e0bc948282c3b8610acf` 放在 `models/roboprogress-8163030`；Qwen3-VL 处理器 `ebb281ec70b05090aa6165b016eac8ec08e71b17` 放在 `models/qwen3-vl-4b-processor` |
| RynnBrain | `models/rynnbrain11-2b`；`Alibaba-DAMO-Academy/RynnBrain1.1-2B` revision `36069aa841fc58f500d307316cbfdf379777ce8a`；权重核对见[复现记录](../artifacts/vision_agent/video_feedback_reproduce.md) |
| Octo | `models/octo-small-1.5`；`rail-berkeley/octo-small-1.5` revision `dc9aa3019f764726c770814b27e4ab0fc6e32a58`，用 `300000/default/checkpoint`；源码提交 `241fb3514b7c40957a86d869fecb7c7fc353f540` 放 `external/octo-241fb35`；还需要 `models/t5-base` 和课程仓库的 Octo adapter，见 [Octo 配置](../artifacts/vision_agent/video_agent_octo_reproduce.md) |
| 组员训练项目 | [CS60013.01ML-VLATask](https://github.com/Iridescentttttt/CS60013.01ML-VLATask)；请训练者提供期中实际使用的 commit 与模型入口，避免用后续训练默认配置替换 |

`assets/SHA256SUMS` 同时固定正式、开发、历史复测以及 Octo 补充布局配置。较早批次的权重和配置哈希保留在各自 `protocol.sha256`；这些文件部分路径指向原服务器。全量基模、训练数据、下载缓存、离线 wheels、完整训练模型与大量早期视频留在服务器。仓库内 `artifacts/server_formal/final_adapter` 和 `artifacts/server_pilot/*/best_adapter` 的小型配置用于追溯，不构成完整 checkpoint。

## 软件环境

版本来自现有服务器 2026-12-12 实查。它们用于识别和复用已运行的环境；在不同驱动或 CUDA 上请先完成开发试跑。

| 环境 | 作用 | 已测关键版本 |
| --- | --- | --- |
| `.openvla` | OpenVLA、CNN、本地 Qwen | Python 3.10.21，torch 2.13.0，torchvision 0.28.0，transformers 4.40.1，timm 0.9.10，PEFT 0.11.1 |
| `.sim` | SAPIEN、场景和轨迹记录 | Python 3.10.21，SAPIEN 2.2.2，gymnasium 0.29.1，NumPy 1.26.4，TensorFlow CPU 2.15.0，OpenCV 4.10.0.84 |
| `.roboprogress` | 视频进度模型 | Python 3.10.21，transformers 4.57.6，torch 2.13.0，qwen-vl-utils 0.0.14 |
| `.rynnbrain52` | RynnBrain、本地 Inner Monologue Qwen | Python 3.10.21，transformers 5.2.0，torch 2.13.0，qwen-vl-utils 0.0.14 |
| `.octo` | Octo CPU 推理 | Python 3.10.12，JAX/JAXLIB 0.4.30，Flax 0.8.5，Orbax 0.5.23，TensorStore 0.1.64 |

`scripts/setup_server.sh model|sim|train` 是**原服务器离线安装脚本**，用 `$HOME/anaconda3/envs/vis_mem` 和 `hf` 作为现成 Python 父环境，并要求 `downloads/wheels`、`simpler.tar.gz`、`maniskill.tar.gz`。不要在已符号链接的环境上重新安装。另一台服务器需用其可用的 Python 3.10、兼容 CUDA 的 PyTorch、`config/*_deps.txt`、固定评测源码和资源重建；反馈模型需要各自的独立环境，不能复用 OpenVLA 的旧版 transformers。可用 `OPENVLA_PYTHON`、`SIMPLER_PYTHON` 为主模型与仿真显式指定解释器。其他服务默认找仓库根下指定目录。选择空闲 GPU；历史 GPT 批量版使用 34,000 MiB 空闲显存作为启动条件。安装或链接环境后检查 `libEGL_nvidia.so.0` 实际路径，必要时以新的 ICD 文件设置 `VK_ICD_FILENAMES`。
