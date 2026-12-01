# 当前交接：2026-12-01 14:24:50 +08

|事项|状态与依据|
|---|---|
|102 数据集|705 JSON，429 人类 episode、224 正 chunk、52 负 chunk；统计无解析错误|
|Phase 1|日志 1900/1900 完成；CSV 到 step=1899（零基），38 条每50步记录|
|参数|5,526,361,600 总参数，24,182,784 可训；VLM 11,796,480，AE 12,386,304|
|实际训练池|653 文件，120,843 anchors（日志）；按 21,280 rollout 重复 anchors 推算占 17.61%，不是估计的29%|
|Phase 2|14:24:03 前后启动失败：FileNotFoundError: pretrained checkpoint does not exist: /data/hep/panhe/models/m5-posttrain-phase1/merged.ckpt|
|GPU|归档 0/3/4/5 显存 733/16/16/15 MiB；1/2/6/7 约 11GiB 在用；不能据此推定现在空闲|
|导出|脚本存在，未提供实际合并成功日志/产物清单|
|真机|尚无 Phase 1/2 新模型评测记录|

## 下一项任务（不要重新训练）
在 113 检查输出目录里的 last.ckpt（可能是软链）及 epoch*-step*.ckpt，确认 1900 真实 global_step；检查 config.py 与原 M5 config.py 是否存在、磁盘/内存是否足够。详见 docs/OPERATIONS。若 last.ckpt 只到1500，不能宣称1900 checkpoint 已保存，需选择实际可用 checkpoint 并记录。

导出到新路径或确认目标不存在；成功后先核对参考键名、shape、dtype、finite、Adapter 合并前后数值与固定输入输出，再用独立端口部署。Phase2 仅在 Phase1 合并权重已存在且完成审计后启动。若当前机器已经进展到更新状态，以实时命令结果更新本文件。
