# OpenVLA v20：期末 Agent 三轮复测

12 月 13 日在服务器完成 **180 个有效回合**。Inner Monologue 源码适配版在每轮将 T1 从 **6/10 提到 7/10**、T2 从 **1/10 提到 2/10**，总成功率从 35% 提到 45%。RoboProgress 自建 Agent 的成绩和逐步动作与直跑一致。

## 实验设置和结果

- 动作模型固定为同一份 OpenVLA v20 合并权重。动作使用 `bridge_orig` 反归一化，贪心解码，每轮三组用同一份 [even10 布局](../../config/v20_even10_layouts.json)。T1、T2 各使用布局 `0, 6, 8, 10, 12, 14, 16, 18, 20, 22`；每局重建场景，输入图像 256×256，5 Hz，最多 60 步。
- 自建版：RoboProgress 提供抓取反馈，`guarded` 规则选择何时切换指令。源码适配版：复用 InterPreT 的 Inner Monologue 规划器代码，RynnBrain 1.1 2B 提供视频反馈，Qwen2.5-1.5B-Instruct 在允许的子指令中规划。两版共同使用 v20 生成低层动作。
- 三轮依次使用环境 seed 0、17、42，并轮换执行顺序。各策略跨轮的初始状态及首帧哈希、执行动作与成败均一致。180 是评测回合数，实际只有 T1、T2 各 10 个独立场景。

| 方案 | seed 0：T1 / T2 | seed 17：T1 / T2 | seed 42：T1 / T2 | 三轮合计 | 平均控制步 | 平均每局墙钟时间 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| v20 直跑 | 6/10 · 1/10 | 6/10 · 1/10 | 6/10 · 1/10 | 21/60 | 50.30 | 20.37 秒 |
| v20 + 自建 Agent | 6/10 · 1/10 | 6/10 · 1/10 | 6/10 · 1/10 | 21/60 | 50.30 | 23.26 秒 |
| v20 + 源码适配 Agent | **7/10 · 2/10** | **7/10 · 2/10** | **7/10 · 2/10** | **27/60** | 49.15 | 22.15 秒 |

源码适配版每轮规划 84 次，其中 19 次有整任务以外的候选，9 局切换了技能。每轮有 8 局的动作序列与直跑不同，两局从失败转为成功，没有成功转失败。平均每局增加 **1.79 秒**。自建版没有触发规划或技能切换，仍要运行视频反馈，平均每局增加 **2.89 秒**。

组员原仓库记录为 T1 **7/10**、T2 **4/10**；在当前服务器按原仓库入口复跑得到 **4/10、1/10**。本页的 Agent 收益使用本批次同入口、同权重的直跑结果 **6/10、1/10** 作为对照。三种口径的明细都保存在归档中。

## 两个成功翻转案例

| 回合 | 直跑 | 源码适配版 | 展示视频 |
| --- | --- | --- | --- |
| T1 · 布局 12 | 60 步超时，勺子未到毛巾上 | 执行 28 步后切换为放置指令，51 步成功 | [下载并排 MP4](cases/t1_layout12_side_by_side.mp4) |
| T2 · 布局 0 | 60 步超时，茄子未进入篮子 | 执行 28 步后切换为放置指令，36 步成功 | [下载并排 MP4](cases/t2_layout0_side_by_side.mp4) |

视频使用 seed 0 的实录。每个视频左列为 v20 直跑，右列为源码适配版；两侧按控制步对齐，标出首次切换并保留结束画面。两例在最初的 28 个控制动作完全一致，从日志索引 `step=28` 开始出现动作差异。切换时 Agent 只改送给 v20 的语言指令，仿真仍使用 v20 的动作。回放停在仿真首次判定成功的画面：两例此时都已满足目标区域判定，夹爪仍被记录为持物。

## 数据和复核

| 文件 | 内容 |
| --- | --- |
| [repeats_report.md](repeats_report.md) | 逐轮成绩、同轮配对、跨 seed 对比 |
| [repeats_episodes.csv](repeats_episodes.csv) | 180 局标签、步数、计时、初始状态及首帧哈希 |
| [repeats_summary.json](repeats_summary.json) | 配对翻转、历史 seed 0 核对和策略汇总 |
| [rollouts.tar.gz](rollouts.tar.gz) | 九组逐步轨迹和 Agent 事件、每轮配置与配对结果、原仓库成绩和独立复跑记录 |
| [provenance.txt](provenance.txt)、[timeline.txt](timeline.txt) | 版本、模型和关键脚本哈希、各组执行顺序 |
| [cases/source/](cases/source/) | 两个案例的四段未经剪辑的仿真视频 |

在仓库根目录运行以下命令可以从逐步轨迹重算三轮汇总。它不加载任何模型：

```bash
archive=artifacts/v20_agent_20261213
work=results/v20-archive-review
mkdir -p "$work"
python3 -m tarfile -e "$archive/rollouts.tar.gz" "$work"
python3 scripts/summarize_v20_repeats.py "$work" --historical "$work/history/seed0-pair"
```

重制视频时，将归档的 `cases/source` 放到 `$work/cases/source`，安装 Pillow、imageio 和 imageio-ffmpeg，再运行：

```bash
python3 scripts/render_v20_comparison.py "$work" "$work/cases" \
  --font /path/to/chinese-font.ttc --bold-font /path/to/bold-chinese-font.ttc
```

## 复跑 v20

按[环境与资产](../../docs/ASSETS.md)准备 `.sim`、`.openvla`、`.roboprogress`、`.rynnbrain52`、仿真资产和三个反馈/规划模型。下面的四个参数依次为合并权重目录、全新输出目录、动作模型 GPU、视频反馈 GPU。GPU 编号按服务器实际空闲卡填写，历史运行用两张 RTX A6000。

```bash
bash scripts/run_v20_agent_repeat.sh \
  /path/to/openvla-7b-bridge-lora-v20-release-merged \
  "results/v20-repeat-$(date +%Y%m%d-%H%M%S)" 0 1
```

v20 来自[原训练仓库固定提交](https://github.com/Iridescentttttt/CS60013.01ML-VLATask/tree/07ab55319cd3f8a8f03126988d481ecd65d5d291)。原仓库的 [even10-final Release](https://github.com/Iridescentttttt/CS60013.01ML-VLATask/releases/tag/even10-final) 提供 adapter 权重，SHA-256 为 `63e05836a243ee87efc76d773cabcef32028de7d434e6f4634a3850db46b63ef`。该权重按训练动作 token 准确率选取，rank 32，覆盖全线性层，对应优化器第 2652 步。若服务器没有合并权重，将 Release 权重放进固定提交的 `checkpoints/openvla_bridge_lora_v20/best_train_acc_adapter/`，保留目录内的 adapter 配置和 processor 文件，并在服务器执行：

```bash
.openvla/bin/python scripts/merge_v20_release.py \
  /path/to/openvla-7b /path/to/v20-adapter /path/to/v20-merged
```

运行脚本直接加载合并权重，不需要再次加载 adapter。此处归档只保存评测产物和四段示例源视频。
