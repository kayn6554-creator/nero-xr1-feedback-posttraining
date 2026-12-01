# 审计：已证实、风险与验收

本次只进行了归档静态审查、语法与配置文本检查；没有 GPU 训练、合并 checkpoint 或真机实验。保留用户实际代码，不替换其算法。

|优先|问题|当前证据与验收|
|---|---|---|
|P0|Phase2 无起点|日志明确 merged.ckpt 不存在。先检查并导出 Phase1；不要直接启动 Phase2。|
|P0|导出器|`scripts/export_merged_ckpt.py` 读取 train-dir/config.py 与 last.ckpt；合并 VLM/DiT，重新加 model. prefix；若原始参考权重不存在会跳过键检查。必须确保原模型真实存在、键/shape/finite、数值输出对照；原 config.py 与 config.yaml 拷贝用于推理，实际路径仍需检查。|
|P0|实际保存步数|完成1900 不证明保存1900；每500步 checkpoint + last link，查 last 指向和 global_step。若无最后步记录，注明使用哪一个。|
|P1|Reference 固定性|当前 config 冻结非 adapter 模块；源码缺 disable_adapter 时 fallback nullcontext，不应默默接受。验证两 wrapper API、关闭 adapter 后连续输出以及训练前后基础权重。参考前向整批、并非零额外显存。|
|P1|负样本 mask|异步 prefix 最长6；有效步数<=prefix 可能让 KTO 分母 clamp 后的无效项计入平均。检查每负样本有效 suffix、全负 rank 和全正 rank；同一噪声与 t 下损失符号与梯度。|
|P1|DDP|本地 rank 分别计算加权均值，不能假设等于全球加权均值；全负/全正 rank 与 unused parameter、重复采样比例需 smoke test。|
|P1|执行证据|转换用 executed_chunks 计数前缀，未使用 feedback 实际 chunk/k 或安全拒绝记录。确认保存与执行索引，实际执行长度，边界是预测还是人工；不要把未执行 suffix 当示范。|
|P1|Prompt|转换用 summary.prompt + dataset step_index；非原 prompt_used，M4/EF4 merge23 和旧模型无 step 情况存在差异。逐条比对并记录有意重标注，不宣称原样一致。|
|P1|动作空间|EF4 保存 joint-space IK target 并不自动证明运动正确；核查单位 rad、绝对夹爪米、关节顺序、采样10Hz、反馈/边界及 state 对齐。|
|P1|数据独立性|训练 rollout 与后续真机评估必须按新 run/场景划分；重复95次不产生新独立样本。成功率按任务报告分子分母，不能把小样本当稳定改进。|
|P2|输入校验|valid_frames/repeat/effective_steps 缺严格范围/有限值检查；缺 step_index 的 M5 默认负旗标；repeat 比例是估计，实际以 sampler 日志为准。|
|P2|归一化与基线|Phase1/2 mean/std/q01/q99 与原 resolved 配置核对，保留 gripper_absolute、step_prompt、freq_excluded_dims。训练与部署 prompt 格式及视觉 patch 数值分别验收。|
|P2|可恢复性|本次未归档实际 checkpoint（仅 M5 inventory）；resume 要核对 Lightning ckpt 完整性与 adapter 初始化顺序，不能把新 full 起点训练与 resume 混淆。|

Phase2 最小验收：可信小 batch 含正负、不同 effective_steps；同一输入关闭 adapter 输出与冻结 Phase1 合并基座一致；正样本独立加权正确；负样本四项监督为零、KTO 对坏动作误差的梯度为负；确认有限梯度/显存/分布式同步；保存加载恢复后再进行1000步。全部尚待执行。

真机验收：同场景随机交替 M5、Phase1、Phase2；分任务记录完成率、各步 done/fail、错误类型、超时、动作异常和人工干预。先 dry，确认动作边界、夹爪及 Step Flag，再由操作者持急停执行 live；不自动控制机器人。重点 weigh/ph/ircup，其他任务检查遗忘。每个版本保留模型、配置、端口、run id 和数据划分。
