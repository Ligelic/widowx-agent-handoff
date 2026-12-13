# 结果与报告素材

这里按实验问题组织结果。T1/T2 分别是勺子→毛巾、茄子→篮子。除注明外，每组各测 10 个正式布局，总分为两项成功率的平均值。多一个成功回合对应 +5 个总分百分点。核心指标和代表视频可直接用于期末汇报；报告时保留每项分母和权重名称。

## v20：三轮配对复测

| 方案 | 每轮 T1 | 每轮 T2 | 三轮合计 | 平均每局耗时 |
| --- | ---: | ---: | ---: | ---: |
| v20 直跑 | 6/10 | 1/10 | 21/60 | 20.37 秒 |
| v20 + RoboProgress 自建版 | 6/10 | 1/10 | 21/60 | 23.26 秒 |
| v20 + Inner Monologue 源码适配版 | **7/10** | **2/10** | **27/60** | 22.15 秒 |

seed 0、17、42 使用同一批初始布局，每个策略的初始状态、首帧、动作序列和成败跨轮一致。源码适配版每轮净增两局：T1 布局 12、T2 布局 0，均在执行 28 步后切换为放置指令；没有成功局变为失败。自建版没有切换技能，动作序列与直跑一致。

[详细记录与复跑命令](../artifacts/v20_agent_20261213/README.md) · [逐局 CSV](../artifacts/v20_agent_20261213/repeats_episodes.csv) · [T1 并排视频](../artifacts/v20_agent_20261213/cases/t1_layout12_side_by_side.mp4) · [T2 并排视频](../artifacts/v20_agent_20261213/cases/t2_layout0_side_by_side.mp4)

## 期中的成绩与复现

| 记录 | Base T1 | Base T2 | v3 T1 | v3 T2 |
| --- | ---: | ---: | ---: | ---: |
| 期中 `b_unified` 历史记录（每任务 10 回合，含重复布局） | 1/10 | 1/10 | 0/10 | 5/10 |
| 12 月 8 日期中 seed / 布局重放 | 2/10 | 2/10 | 1/10 | 1/10 |
| 12 月 10 日独立期末正式配置，直跑 | 0/10 | 2/10 | 0/10 | 2/10 |

重放核对了历史环境 seed 和实际布局，v3 T2 的历史成功 seed 为 2210、2211、2213、2218、2219；重放只有 2215 成功。现有材料无法将本次参考 adapter 加载后的完整模型与期中运行时的模型做逐字节比较。由 v3 训练者补跑时应保留他自己的原始入口和同权重新建立的直跑结果。见[复测报告](../artifacts/midterm_layout_replay_20261208/midterm_layout_replay_report.md)、[逐回合记录](../artifacts/midterm_layout_replay_20261208/episode_comparison.csv)、[复现限制](../artifacts/midterm_layout_replay_20261208/reproduction_limitations.md)。

## 固定动作模型，测加 Agent 的影响

| 期末执行条件 | OpenVLA Base T1 / T2 | 参考 v3 T1 / T2 | Octo-Small T1 / T2 |
| --- | --- | --- | --- |
| 直跑 | 0/10、2/10 | 0/10、2/10 | 0/10、4/10 |
| 修正版 RoboProgress 反馈 + 规则 | 0/10、2/10 | **1/10、2/10** | 0/10、4/10 |
| 修正版 RynnBrain 反馈 + 规则 | 0/10、2/10 | **0/10、3/10** | 0/10、4/10 |
| 自建 RoboProgress 视觉规划 | **1/10、2/10** | 0/10、1/10 | 0/10、4/10 |
| 自建 RynnBrain 视觉规划 | 0/10、0/10 | 0/10、0/10 | 0/10、1/10 |
| Inner Monologue 适配 + Qwen | 0/10、2/10 | 0/10、2/10 | — |
| Inner Monologue 适配 + RoboProgress 规划 | 0/10、2/10 | 0/10、2/10 | — |
| Inner Monologue 适配 + RynnBrain 规划 | 0/10、1/10 | 0/10、2/10 | — |
| 自建 Agent + GPT | 0/10、2/10 | **1/10、2/10** | — |
| Inner Monologue 适配 + GPT | 0/10、1/10 | 0/10、2/10 | — |

这张表使用正式 GPU 批次，含不同日期的同布局记录。Octo 修正版保留时序历史，不能与只换一个触发条件混称。早期动作规则、旧版视频规则、离线视频判断、CPU 试验和补充布局均另外列。旧版的视频规则在 Base 的批次中曾为 1/10、3/10；修正版在对应正式批次为 0/10、2/10。报告如引用此结果，需标出策略版本。早期恢复策略的结果见 [12 月 8 日正式摘要](../artifacts/formal_results_summary.md)，后来匹配批次见[时序 CNN 结果](../artifacts/vision_agent/results.md)。

## GPT 四组结果与效率

四组在 12 月 11 日完成，共 80 个有效回合。与 12 月 10 日各自直跑和源码 Qwen 对照使用相同的正式布局，20/20 初始状态与首帧哈希相同。配对表和动作效率 CSV 可从原始 summary 重算。

| 权重 / Agent | T1 | T2 | 总分变化 vs. 同权重直跑 | API 记录次数 | 平均单次 API 耗时 | 平均每回合累计规划 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base / 自建 | 0/10 | 2/10 | 0 pp | 52 | 12.71 s | 33.06 s |
| Base / 源码适配 | 0/10 | 1/10 | −5 pp | 99 | 12.05 s | 59.66 s |
| v3 / 自建 | 1/10 | 2/10 | +5 pp | 45 | 14.22 s | 32.01 s |
| v3 / 源码适配 | 0/10 | 2/10 | 0 pp | 99 | 13.45 s | 66.58 s |

usage 日志中共有 295 条成功返回，服务商报告 113,305 个 token；各回合无运行异常。日志没有逐条记录 JSON 回退，无法从 usage 得出语义合法率。平均累计规划显著增加了回合墙钟时间：v3 自建约 49.6 秒/回合、源码适配约 85.5 秒/回合、直跑约 19.3 秒/回合（两个任务等权平均，跨批次）。不同服务器上的耗时需重测。

- **T1 v3，自建 GPT**：新增布局 11（seed 3011），50 步成功。[成功视频](../artifacts/server_runs/gpt-planner-20261211-v3-vision-llm/vision-llm/widowx_spoon_on_towel_layout_11_seed_3011_success_True.mp4)。它与修正后的 RoboProgress 规则版新增的是同一个布局。
- **T2 Base，自建 GPT**：布局 1 替换原本成功的布局 6，布局 8 留存；成功总数持平。源码 GPT 保留布局 8、丢失布局 6。
- **T2 v3，两组 GPT**：布局 15 替换直跑成功的布局 6，两组保留布局 1。因此 T2 总数持平，轨迹与成功布局有变化。
- **Octo 旧版失败**：两个视频 Agent 都在第 19 步因定时切换打断原指令，丢失 T2 的 2、6、13、18；修正版恢复四个成功，补充布局没有新增。详见[四例并排视频与诊断](../artifacts/vision_agent/octo_T2_failure_cases.md)、[修正消融](../artifacts/vision_agent/octo_agent_repair_results.md)。

本轮最适合先移交低成本的修正版反馈 Agent，再验证 GPT。当前证据支持“部分布局出现改善或退化”，不足以证明对 v3 或不同模型存在稳定、普遍的提升。保持原完整指令、用连续证据决定是否干预，是下一轮优先验证的策略；如需改模型或规则，先在开发集上做。

## 结果文件地图

| 入口 | 内容 |
| --- | --- |
| [GPT Base 配对](../artifacts/comparisons/gpt-base/metrics.csv)、[逐例变化](../artifacts/comparisons/gpt-base/paired_cases.json) | 直跑、Qwen 源码适配、自建 GPT 和源码 GPT |
| [GPT v3 配对](../artifacts/comparisons/gpt-v3/metrics.csv)、[逐例变化](../artifacts/comparisons/gpt-v3/paired_cases.json) | 同上，固定参考 v3 |
| [服务器结果目录](../artifacts/server_runs/)、[可检索索引](../artifacts/server-run-index.csv) | 69 个批次目录中保留了主要对照的逐回合数据，以及 GPT 80 段视频和 API 日志。按 `<run>/<policy>/summary.json` 读取 |
| [OpenVLA 修正版](../artifacts/vision_agent/openvla_agent_repair_results.md)、[自建视觉规划](../artifacts/vision_agent/visual_planning_20261210/README.md) | 学习到的反馈、闭环控制及失败轨迹 |
| [源码适配结果](../artifacts/vision_agent/inner_monologue_20261210/results.md) | Qwen 适配与直跑配对；视觉规划新结果见服务器目录 `inner-monologue-visual-20261210-gpu-*` |
| [离线反馈评估](../artifacts/vision_agent/video_feedback_evaluation.md)、[训练/数据](../README-experiments-early.md) | 与主表不同分母；数据筛选、技能阶段标注、LoRA 先导 |
| [口径与边界](../artifacts/vision_agent/video_agent_closed_loop_notes.md) | 样本、计时和视觉反馈的解释范围 |

JSON 内 `video` 字段使用通用部署目录占位路径，保留原批次目录和文件名。对 GPT，取文件名在同一个 summary 的目录找视频；其他归档若没有视频，可在原项目 `results/<run>/<policy>/` 按原文件名取用。不要以文件名中的成功字段代替 summary 的官方标记。
