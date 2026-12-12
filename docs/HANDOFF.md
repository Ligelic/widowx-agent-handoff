# 交接与实验操作手册

先拿组员当时评测用的 v3 和评测入口跑一遍直跑。拿到新的逐布局直跑后，再启动 Agent。这样可以把“同一个 v3 能否复现期中成绩”和“Agent 能否提高这个 v3 的成绩”分开回答。

## 1. 明确权重、入口和评测口径

1. 请训练组员记录期中 `b_unified` 实际使用的模型目录、Base revision、权重形式和评测脚本版本。期中 v3 记录为 300 步、rank 8、`q_proj` / `v_proj`。本仓库的 [参考 adapter](https://github.com/Ligelic/widowx-agent-handoff/tree/2ab21b343ba17a495ac5e7f02c0f30e6e3af2449/assets/reference-v3) 在完整归档中保留本次运行用的文件，SHA256 见[资产说明](ASSETS.md)，不能据此认定期中运行时的合并权重相同。
2. PEFT LoRA 目录需有 `adapter_config.json`、`adapter_model.safetensors`，并与对应的 Base 一起加载；`serve_openvla.py` 通过 PEFT 合并后推理。已经合并的模型应放到本次独立目录下的 `models/openvla-7b`，`ADAPTER_OR_-` 填 `-`，确认 processor 文件与 `config.json` 的动作统计存在。若组员的模型格式、控制量或 `unnorm_key` 不同，先适配推理服务、核对至少一个动作，再重新建立同模型直跑对照。
3. 优先用组员自己的历史评测环境原样跑一次期中，逐一比对 `b_unified` 的历史 20 个回合。随后可用本仓库的历史 seed 配置对照。历史 10 回合中可能重复布局，按原列表和 seed 保留，勿去重。检查对应的任务、指令、实际布局 ID、种子、动作预处理、夹爪符号和成功判定；有条件时保存首帧和实际执行动作。记录新旧成功 seed，不能只对比总数。
4. 期末公平比较使用独立的 `config/formal_layouts.json`，每项 10 个固定且不重复的布局。各组保持相同权重、图像预处理、`RECONFIGURE_EACH_EPISODE=1`、5 Hz、最多 60 步、任务种子和动作解码方式。另跑 Base 与训练组员的 v3 直跑才回答微调效果；加 Agent 的影响只看同权重差。

## 2. 准备服务器目录

优先复用已有项目的大资产和 Python 环境。在可读原目录的账号下创建自己的 Git 工作目录。已有路径、外部模型与备选安装方法详见[环境与资产](ASSETS.md)。请用课程组分配的账号连接，密钥和授权由组员自行管理。

```bash
git clone --depth 1 --single-branch --branch codex/handoff-lite https://github.com/Ligelic/widowx-agent-handoff.git
cd widowx-agent-handoff
old=/path/to/existing-widowx-project  # 改成你有权使用的服务器部署目录
# 以下路径需能读取；目标必须是这份新 clone 中尚不存在的路径。
ln -s "$old/external" external
ln -s "$old/downloads" downloads
for env_dir in .openvla .sim .octo .roboprogress .rynnbrain52; do
  ln -s "$old/$env_dir" "$env_dir"
done
mkdir -p models results
for name in openvla-7b qwen25-15b-instruct-989aa79 roboprogress-8163030 \
  qwen3-vl-4b-processor rynnbrain11-2b octo-small-1.5 t5-base; do
  ln -s "$old/models/$name" "models/$name"
done
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
sha256sum -c assets/SHA256SUMS
```

若使用合并 v3，请单独建一份 clone，创建 `models/openvla-7b` 时指向组员的合并模型目录。复用环境前确认对目录和模型有授权，找不到目录或无权限时按环境说明准备同版本。启动脚本会将模型加载到所选卡的 `cuda:0`；`CUDA_VISIBLE_DEVICES` 填服务器物理卡号，别误用容器内编号。不要与其他实验抢卡。不同视频服务会额外占用显存。

## 3. 开发试跑与历史重放

以下以 Linux Bash 为例。运行前替换 `V3` 和 GPU，确保端口未被占用（例如 `ss -ltn`）。相同主端口的派生端口必须空闲：视频 +100、独立视觉规划 +200、GPT +300。使用六个位置参数：`标签 adapter路径或- 策略 配置 每任务回合数 主端口`。一次一个策略最容易核对，条件之间可复用独立 GPU。

```bash
export CUDA_VISIBLE_DEVICES=0 RECONFIGURE_EACH_EPISODE=1
export V3=/absolute/path/to/verified-v3-adapter   # 已合并时填 -
export GRASP_MODEL="$PWD/assets/grasp_model.pt"
export PLANNER_MODEL="$PWD/models/qwen25-15b-instruct-989aa79"
batch="team-v3-$(date +%Y%m%d-%H%M%S)"
bash scripts/run_eval.sh "$batch-dev-direct" "$V3" direct config/dev_layouts.json 1 18764
bash scripts/run_eval.sh "$batch-dev-rp" "$V3" vision-roboprogress config/dev_layouts.json 1 18765
bash scripts/run_eval.sh "$batch-historical-direct" "$V3" direct config/midterm_replay_layouts.json 10 18766
```

开发组各生成两回合，确认 `summary.json` 中 `invalid_episodes=0`、相机视频正常、模型日志确实加载了指定权重。仓库历史重放设置有 `seed_only` 的特例：按 seed 构造场景，再用历史摘要核对生成的布局。它用于诊断，不能替代组员使用原历史评测入口的结果。

## 4. 优先完成的期末矩阵

先跑直跑、两个修正后的本地反馈 Agent。若还有可用计算时间，再加源码版 Qwen、自建 GPT 和源码版 GPT。下面使用固定协议；不需要为每个条件重跑训练。评测开始后不要沿用上次的标签。

```bash
cfg=config/formal_layouts.json
bash scripts/run_eval.sh "$batch-direct" "$V3" direct "$cfg" 10 18800
VISION_SCHEDULE=guarded bash scripts/run_eval.sh "$batch-rp" "$V3" vision-roboprogress "$cfg" 10 18801
VISION_SCHEDULE=guarded bash scripts/run_eval.sh "$batch-rb" "$V3" vision-rynnbrain "$cfg" 10 18802
bash scripts/run_eval.sh "$batch-inner-qwen" "$V3" inner-monologue "$cfg" 10 18803
```

`VISION_SCHEDULE=guarded` 只给视频规则策略；不要全局 export，其他策略使用评测脚本默认值。想复跑初版用 `legacy`；RoboProgress / RynnBrain 的模型规划独立比较见[策略索引](ARCHITECTURE.md)。做 Octo 对照时使用 `ACTION_BACKEND=octo OCTO_JAX_PLATFORM=cpu`、适配器填 `-`；修正版额外加 `OCTO_KEEP_HISTORY=1 VISION_SCHEDULE=guarded`。不要用 OpenVLA 的分数作为 Octo 基线。

GPT 可选。先从安全渠道取得自己的凭据，在交互终端执行 `read -rsp 'Planner API key: ' GETOKEN_API_KEY; export GETOKEN_API_KEY; echo`，也可由服务器秘密管理器注入。先将 `GETOKEN_API_URL` 设置为你有权使用的 Chat Completions 兼容端点（此项必填），再按需通过 `GETOKEN_MODEL` 指定模型。这里的 GPT 只读取文本状态和候选技能；模型推理在 API 端，WidowX 和低层动作仍在服务器。

```bash
GPT_PLANNER=1 GETOKEN_MODEL=gpt-6.1-sol \
  bash scripts/run_eval.sh "$batch-custom-gpt" "$V3" vision-llm "$cfg" 10 18804
GPT_PLANNER=1 GETOKEN_MODEL=gpt-6.1-sol \
  bash scripts/run_eval.sh "$batch-inner-gpt" "$V3" inner-monologue "$cfg" 10 18805
unset GETOKEN_API_KEY
```

GPT 第一次跑可把 `"$cfg" 10` 换成 `config/dev_layouts.json 1`、加后缀 `-smoke`。服务 GET 检查只证明本地 HTTP 就绪；看实际回合和 `gpt-api-usage.jsonl` 才能确认远端请求成功。历史批量脚本 `scripts/launch_gpt.sh` 固定旧标签、参考 adapter 路径，并等待多张卡；建议组员用上面的单组命令。长任务可以在服务器 `tmux` 里运行，或使用 `nohup bash <本轮脚本> > <本轮日志> 2>&1 &`，保存 shell PID；退出后查看日志与各组 summary。

## 5. 汇总并交回数据

```bash
python3 scripts/compare_rollouts.py --output-dir "results/$batch-compare" \
  "results/$batch-direct/direct/summary.json" \
  "results/$batch-rp/vision-roboprogress/summary.json" \
  "results/$batch-rb/vision-rynnbrain/summary.json"
```

比较工具按 task / layout / env_seed 对齐，核对正式设置和每回合重建时的初始状态及首帧哈希，遇到运行异常退出。新批次保留四个输出：`metrics.csv`（成功、抓取、耗时等）、`paired_cases.json`（成功翻转）、`scores.json`（总分）、`decisions.json`（技能统计）。确认各组 20 回合，另附 `summary.json`、`episodes.csv`、关键视频、权重和配置的 SHA256、实际命令和环境，以及 GPT 的 API 用量日志（如有）。组员可另建 Git 分支提交小型归档结果。实际测试条件与旧批次不同时，给出新基线。

回传表至少有每个条件 T1/T2 成功数、对同权重直跑的变化、每任务成功变失败/失败变成功的布局、平均控制步数和实际回合用时。B-SimplerScore = 两任务成功率平均，加一成功约 +5 个百分点。效率看 `rollout_seconds`、`inference_seconds`、`vision_seconds` 和 `planner_seconds`，部分字段有包含关系，不直接相加；5 Hz 是仿真控制频率。

## 6. 排错与有限结论

| 现象 | 先检查 |
| --- | --- |
| 模型加载失败 | `results/<label>/model.log`：模型目录是否是可读完整 snapshot，PEFT 与 Base 是否匹配，显存是否足够 |
| 视频服务或规划失败 | 对应的 `*-service.log`、`gpt-planner.log`、本地端口；检查反馈模型环境、API 401/429/超时、模型名称 |
| SAPIEN Vulkan/EGL 错误 | NVIDIA 驱动、`VK_ICD_FILENAMES`、`config/nvidia_egl.json`，先跑 `.sim/bin/python scripts/smoke_sim.py` 时同时设置 `PYTHONPATH` 和 ICD |
| 回合存在 `exception` | 按同样设置重新跑新标签，保留失败日志；不要把执行异常计为模型失败或从分母静默删除 |
| 成功率一样但感觉行为变了 | 看 `paired_cases.json` 的布局替换；按 `agent_events`、`stage_trace` 和视频关联切换、实际持物、控制步数与超时 |
| 期中仍对不上 | 区分历史环境/评测入口、完整模型与 adapter、实际画面/初始状态、动作接口和成功判定；资料缺口见[复现限制](../artifacts/midterm_layout_replay_20261208/reproduction_limitations.md) |

汇报时分别讲清动作模型与调用方式、在线反馈和技能选取、配对结果、效率和失败轨迹。组员重新训练后的分数应另列，期中 v3 5/10 和当前参考 v3 的结果都保留原口径。
