# 正式评测冻结记录

冻结日期：2026-12-08（Asia/Shanghai）

## 评测范围

- 项目类别：B 类，两项期中任务。
- Base：OpenVLA-7B revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`，无本项目 adapter。
- Final：期中训练的 v3 LoRA adapter `checkpoints/midterm-v3`。本轮两个新 LoRA 先导模型在开发集不优于 v3，因此选择 v3 作为 Final；正式布局未用于 checkpoint 选择。
- Agent 对照：Final + `recover` 规则。默认保留环境原始完整任务指令；连续 28 步没有夹爪闭合命令或连续 6 步动作幅度低于停滞阈值时，最多一次切换到抓取指令 10 步，再恢复原始完整指令。Agent 只读取已执行的 7D 动作，不读取仿真器的抓取、成功或失败标签。
- 该 Agent 是受 SayCan 技能选择思想启发的规则原型，不含 SayCan 的语言模型可行性评分或学习到的 affordance 函数。
- 每条件每任务 10 回合，T1 `widowx_spoon_on_towel`、T2 `widowx_put_eggplant_in_basket`；同一任务的 Base、Final、Final + Agent 使用相同正式布局和环境 seed。
- 固定控制频率 5 Hz、每回合最多 60 步、greedy 解码，成功以环境原生 `info['success']` 为准。
- SimplerEnv commit `eddb5690749a1e34267807c0f7b5eede323918d7`；ManiSkill2_real2sim commit `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682`；使用 `config/nvidia_egl.json`。

## 隔离和校验

- 开发布局来自 `config/dev_layouts.json`，正式布局来自 `config/formal_layouts.json`，两个任务的正式布局 ID 各 10 个且唯一；正式布局未参与训练、调参或策略筛选。
- 正式布局清单 SHA256：`d905fb422814fdf68756194040427b094675c54051533d5d7a6d08aae81279bd`。
- Final adapter 权重 SHA256：`cbb158dfffa313aa470e3d71536c34c2a33a4305778c776a4c23cd1fa023c144`。
- 正式运行标签：`formal-base-v1`、`formal-v3-final`、`formal-v3-agent`。汇总和逐回合记录分别由服务器 `results/<标签>/.../summary.json` 与 `episodes.csv` 保存。

## 开发集 checkpoint 选择依据

使用同一组 10 个开发布局直接评测：Base T1/T2 为 2/10、1/10；v3 为 0/10、3/10；`task_control` 与 `task_skills` 两个 LoRA adapter 均为 0/10、2/10。因此选择 v3 作为本轮 Final 候选。两个新 adapter 的训练只覆盖先导数据（23 条训练轨迹、743 样本；22 条验证轨迹、684 样本），其中与两个任务最接近的训练轨迹各仅 1 条，故这两次训练不作为提升能力的证据。

在同一开发布局上，修正为保留原始任务指令后的 v3 + Agent 与 v3 direct 都是 T1 0/10、T2 3/10；T2 的成功布局一致。Agent 只作为执行策略研究对照，不作为 Final checkpoint 选择依据。
