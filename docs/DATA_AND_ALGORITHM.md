# 数据与算法（源码实录）

## 102 → 113
`data-preparation/prepare_posttrain_data.py` 从 `/data/panhe/lerobot_data`、`vla_runs`、`vla_eval` 读数据，输出 `/data/panhe/xr1_posttrain_202611`。JSON 内 media 绝对路径预先指向 113 `/data/hep/panhe/datasets/xr1_posttrain_202611`。八个任务为 weigh/temp/wind/noise/ircup/tds/ph/stemp，429 episode、130413 帧。脚本以 episode dataset_from/to_index 切分 parquet，front/wrist 视频 start=round(from_timestamp*10)，任务 prompt 为 `<image>\n<image>\n` 加 task；FPS 硬编码10。state/action 前7关节、后1夹爪。

Rollout 读取 summary.prompt、steps、chunks.npz，按 `min(executed_chunks, len(actions))` 取前缀，并要求对应 front/wrist JPG。每条文件为30帧、valid_frames=[0]，state 重复30次，action 为保存的绝对命令。`step_index` 使用当前 step 和 `step_boundary_index` 合成；done 跨入 fail 截断到 boundary（小于6丢弃），抓握累积失败特定条件下丢弃 step1 末尾，成功1.2、done 0.8、fail 1.0；fail trajectory_type=ongoing。使用 `summary.prompt` 重建而非原 `chunks[].prompt_used`。M4/EF4 merge23 prompt 不会原样重现。

|类型|JSON 数|原始 anchors|repeat 后 anchors|
|---|---:|---:|---:|
|人类|429|130413|130413（dwell 前）|
|成功|154|154|14630|
|done|70|70|6650|
|负|52|52|4940|
|合计|705|130689|156633|

repeat=95（正负合算），来源于估计 human*0.5 *0.4 /276。Phase1 653 JSON，训练日志实际 finite 120843；在没有其它筛选的前提下人类 99563 anchors、正 rollout 21280（17.61%），不是先前29%估计。Phase2 若数据不变、dwell 同样，则预估125783，负占3.93%，未实测。279 已执行 chunks 属历史复盘；276 最终文件与差额3的具体排除原因尚无逐条审计，不可猜测。

## Dataset
`xr1-posttrain/mibot/data/datasets/json_dataset.py` 支持 JPG/PNG 直读、valid_frames、repeat、effective_steps、sample_weight（也支持 sample_weights[frame]）、is_negative；返回原 action/state、mask、choice target。M5 `nero_joint_sb` 60维张量，0:7 相对于 chunk 起始关节的目标增量，7绝对夹爪，8 step flag；state 前8有效，归一化来自原 M5 已用统计；本次逐值检查 Phase1/2 的 mean/std（30×60）及 q01/q99（1×60）均与归档原 M5 config.yaml 完全一致。第9维不是机器人执行量。Dataset 追加 step_text、/no_cot 与 cot assistant，再追加 state/action/score token。无 step_index 的 nero_joint_sb 仍按0 flag，当前未 mask；本数据合成了标签但不等于人工真实边界。图片增强为随机；旧样本无图不进入转换。

## 双 LoRA 与 Weighted Flow Matching
模型 `xr1.py` `prepare_for_checkpoint_load` 在 stage2 + posttrain_from_full_ckpt=true + load_before_checkpoint=false 时冻结整个模型但不预挂 LoRA，BaseRunner 加载全参后 `prepare_posttrain_adaptation` 注入 VLM 与 DiT。stage2_full_trainable_modules=[]；实际统计与此一致。R16/alpha32/dropout0.05，两类 adapter；训练时 CUDA patch 将 VisionPatchEmbed kernel=stride 无 padding groups=1 Conv3d 改为 F.linear（训练版本未执行数值测试，推理版有相对误差阈值0.02）。

正样本采用 per-sample MSE / frequency / choice / score 加权归一化，原有 prefix difficulty weight 仍按 valid 元素均值归一并 clamp(0.5,5)。外层 sample_weight 不受该 clamp。`training_repeat=4` 使用 repeat_interleave，与标签同步。Frequency loss 只对完整有效 suffix 计算；choice loss 按 packed action lengths 定位并跳过负样本。总损失=0.5*MSE+freq+0.5*choice+0.5*score+kto_weight*KTO。Phase1 配置 kto_weight=0，排除负数据路径。外层加权与原版逐元素全局平均并不严格等价。

## Phase 2 实际实现
参考 VLM 关闭 adapter、no_grad，整批 forward+unpad；参考 DiT 关闭 adapter、no_grad，**整批**使用同一个 prefix/noisy_action/timestep/state_embed/attn_mask；损失只选负样本。负样本 loss = weighted mean sigmoid(-beta*(MSE_policy-MSE_ref))，beta=2，系数0.2；不直接参与正样本四项损失。它是基于 flow-error 的有界偏好 surrogate（项目中称 Flow-KTO），未证明等价于论文标准 KTO 或精确 log probability；共享基础权重不等于零额外显存。需验证 adapter 真正被禁用、基座保持不变、参考输出稳定及 DDP 跨 rank 的实际归一方式。


## 2026-12-01 Phase 2 实际训练补充

本节以 2026-12-03 导出的训练证据更新早期静态审查状态。

- 正式运行完成 1000/1000 optimizer steps；4×RTX 4090，BF16 mixed，DDP/NCCL，约 1h11m。
- 数据日志确认 705 JSON、125,783 finite-epoch anchors。
- 参数统计：5.526B total、24.183M trainable；VLM LoRA 11.796M、DiT LoRA 12.386M。
- 保存 step500、step1000 checkpoint；last.ckpt 指向 step1000。
- KTO 配置为 weight=0.2、beta=2.0。metrics.csv 20 个记录中 3 个非零，但日志没有 sync_dist/global numerator-denominator，因此这些记录不能作为全局 KTO 曲线。
- 当前算法是 reference-relative Flow error surrogate，不是标准 KTO。负样本使用 action_layout=nero_joint_sb 的 mask，包含 Step Flag index 8。
- 训练已完成，但没有 holdout、导出部署或真机 A/B 结果。

完整训练分析见 [PHASE2_TRAINING_ANALYSIS.md](PHASE2_TRAINING_ANALYSIS.md)，算法与代码审查见 [PHASE2_ALGORITHM_REVIEW.md](PHASE2_ALGORITHM_REVIEW.md) 和 [PHASE2_IMPLEMENTATION_AUDIT.md](PHASE2_IMPLEMENTATION_AUDIT.md)。

## 本次训练配置与历史状态更正

实际 resolved config 中 data action_layout=nero_joint_sb，model action_layout=nero_joint；freq_excluded_dims 显式设置为空列表，因此当前源码下没有证据表明这个名称差异改变了 KTO mask，但建议统一配置名称。两次因 merged.ckpt 不存在的启动失败是历史尝试；后续运行已成功并达到 1000 steps。
