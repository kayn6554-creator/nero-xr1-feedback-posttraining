import json, glob, os, shutil
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

LEROBOT_ROOT = Path("/data/panhe/lerobot_data")
RUNS_DIR = Path("/data/panhe/vla_runs")
EVAL_DIR = Path("/data/panhe/vla_eval")

# 102 本地临时输出目录，以及传到 113 后的目标根路径
OUT_DIR = Path("/data/panhe/xr1_posttrain_202611")
TARGET_ON_113 = Path("/data/hep/panhe/datasets/xr1_posttrain_202611")

# 作为 SFT 锚点的人类遥操作数据集（与 M5 训练任务对齐）
HUMAN_DATASETS = [
    "nero_weigh_v1", "nero_temp_v1", "nero_wind_v1",
    "nero_noise_v1", "nero_ircup_v1", "nero_tds_v1",
    "nero_ph_v1", "nero_stemp_v1",
]
# 客户端任务名 -> nero_steps.py 中的标准 key
CLIENT_TO_KEY = {
    "weigh": "weigh", "task2": "temp", "task3": "wind",
    "noise": "noise", "soil": "soil", "ircup": "ircup",
    "irobj": "irobj", "tds": "tds", "ph": "ph", "stemp": "stemp",
}
GRASP_CUMULATIVE_FAILS = {"夹偏", "没夹住", "途中掉落"}

def build_human_anchor():
    total_frames = 0
    for name in HUMAN_DATASETS:
        root = LEROBOT_ROOT / name
        if not root.exists():
            print(f"[跳过] 未找到 {root}")
            continue
        info = json.loads((root / "meta/info.json").read_text())
        episodes = [e for p in sorted((root / "meta/episodes").rglob("*.parquet")) for e in pq.read_table(p).to_pylist()]
        episodes.sort(key=lambda e: e["episode_index"])
        rows = [r for p in sorted((root / "data").rglob("*.parquet")) for r in pq.read_table(p).to_pylist()]
        rows.sort(key=lambda r: r["index"])

        out_json_dir = OUT_DIR / "data" / "human" / name
        out_json_dir.mkdir(parents=True, exist_ok=True)
        copied_videos = set()

        for ep in episodes:
            ei, n = int(ep["episode_index"]), int(ep["length"])
            d = rows[int(ep["dataset_from_index"]):int(ep["dataset_to_index"])]
            state = np.asarray([r["observation.state"] for r in d], dtype=np.float32)
            action = np.asarray([r["action"] for r in d], dtype=np.float32)
            images = {}
            for cam in ("front", "wrist"):
                key = "observation.images." + cam
                stem = "videos/" + key + "/"
                rel = Path(name) / info["video_path"].format(
                    video_key=key, chunk_index=int(ep[stem + "chunk_index"]), file_index=int(ep[stem + "file_index"])
                )
                src = LEROBOT_ROOT / rel
                dst = OUT_DIR / "media" / rel
                if str(src) not in copied_videos:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists():
                        shutil.copy2(src, dst)
                    copied_videos.add(str(src))
                start = round(float(ep[stem + "from_timestamp"]) * 10)
                images[cam] = [{"path": str(TARGET_ON_113 / "media" / rel), "start": start}]

            tasks = ep["tasks"]
            traj = {
                "time": f"{name}/episode_{ei:06d}",
                "num_frames": n,
                "fps": 10,
                "trajectory_type": "success",
                "sample_weight": 1.0,
                "is_negative": False,
                "instruction": {"general": [{"images": ["images.front", "images.wrist"], "conversations": [
                    {"from": "human", "value": "<image>\n<image>\n" + t},
                    {"from": "gpt", "value": ""},
                ]} for t in tasks]},
                "images": images,
                "proprios": {"arm_joint": state[:, :7].tolist(), "gripper_pos": state[:, 7:].tolist()},
                "actions": {"arm_joint": action[:, :7].tolist(), "gripper_pos": action[:, 7:].tolist()},
                "source": {"dataset": name, "episode_index": ei, "step_index": [int(r["step_index"]) for r in d]},
            }
            (out_json_dir / f"episode_{ei:06d}.json").write_text(json.dumps(traj, ensure_ascii=False, separators=(",", ":")))
            total_frames += n
        print(f"[Human] {name}: {len(episodes)} episodes, {sum(int(e['length']) for e in episodes)} frames")
    return total_frames

def build_rollout_data(human_frames: int):
    pos_dir = OUT_DIR / "data" / "rollout_pos"
    neg_dir = OUT_DIR / "data" / "rollout_neg"
    pos_dir.mkdir(parents=True, exist_ok=True)
    neg_dir.mkdir(parents=True, exist_ok=True)

    pos_records, neg_records = [], []
    for jf in sorted(glob.glob(str(EVAL_DIR / "*.jsonl"))):
        for line in open(jf, encoding="utf-8"):
            if not line.strip():
                continue
            ev = json.loads(line)
            rid = str(ev["run"])
            live = RUNS_DIR / rid / "live"
            img_dir = live / "images"
            if not (img_dir.is_dir() and any(img_dir.iterdir())):
                continue
            summ = json.loads((live / "summary.json").read_text())
            c = np.load(live / "chunks.npz", allow_pickle=True)
            if "step" not in c.files:
                continue

            exec_n = min(int(summ.get("executed_chunks", 0)), len(c["actions"]))
            if exec_n <= 0:
                continue

            task_raw = str(ev.get("task") or (summ.get("args") or {}).get("task") or "")
            tkey = CLIENT_TO_KEY.get(task_raw)
            if not tkey:
                continue
            base_prompt = str(summ.get("prompt") or "").strip()
            if not base_prompt:
                continue

            eval_steps = ev.get("steps", {})
            is_succ = bool(ev.get("success", False))
            fail_kind = str(ev.get("fail_kind", ""))
            # 找到首次失败的 step 编号
            fail_step_nums = [int(k) for k, v in eval_steps.items() if v == "fail"]
            first_fail_step = min(fail_step_nums) if fail_step_nums else None

            steps_arr = [int(x) for x in c["step"][:exec_n]]
            b_arr = [int(x) for x in c["step_boundary_index"][:exec_n]] if "step_boundary_index" in c.files else [-1] * exec_n

            for ci in range(exec_n):
                f_img = img_dir / f"{ci:03d}_front.jpg"
                w_img = img_dir / f"{ci:03d}_wrist.jpg"
                if not (f_img.is_file() and w_img.is_file()):
                    continue

                s_cur = steps_arr[ci]
                b_idx = b_arr[ci]
                st_outcome = eval_steps.get(str(s_cur), "unknown")

                # 构建 30 帧的 step_index（用于 M5 计算第 9 维 step_flag）
                if 0 <= b_idx < 30 and s_cur < 4:
                    step_idx_30 = [s_cur] * b_idx + [s_cur + 1] * (30 - b_idx)
                else:
                    step_idx_30 = [s_cur] * 30

                # 判断正负样本及安全截断
                eff_steps = 30
                if is_succ:
                    is_neg, sw = False, 1.2
                elif st_outcome == "done":
                    # 若是抓握失败，丢弃第 1 阶段末尾的 chunk（防延迟归因）
                    if fail_kind in GRASP_CUMULATIVE_FAILS and first_fail_step and first_fail_step >= 2 and s_cur == 1:
                        if ci + 1 < exec_n and steps_arr[ci + 1] >= 2:
                            continue
                    # 如果当前 chunk 跨越到了 fail 阶段，截断到 b_idx（保留边界前动作）
                    if 0 <= b_idx < 30 and eval_steps.get(str(s_cur + 1)) == "fail":
                        if b_idx < 6:
                            continue
                        eff_steps = b_idx
                    # 对紧贴 fail 阶段前的最后 1 个 done chunk 略微降权或保留安全余量
                    is_neg, sw = False, 0.8
                elif st_outcome == "fail":
                    is_neg, sw = True, 1.0
                else:
                    continue

                # 复制 jpg 到目标媒体目录
                rel_f = Path("rollout_imgs") / rid / f"{ci:03d}_front.jpg"
                rel_w = Path("rollout_imgs") / rid / f"{ci:03d}_wrist.jpg"
                (OUT_DIR / "media" / rel_f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f_img, OUT_DIR / "media" / rel_f)
                shutil.copy2(w_img, OUT_DIR / "media" / rel_w)

                state_c = np.asarray(c["state"][ci], dtype=np.float32)
                act_c = np.asarray(c["actions"][ci], dtype=np.float32)
                if not (np.isfinite(state_c).all() and np.isfinite(act_c).all()):
                    continue

                traj = {
                    "time": f"rollout_{rid}_chunk_{ci:03d}",
                    "num_frames": 30,
                    "valid_frames": [0],
                    "effective_steps": int(eff_steps),
                    "fps": 10,
                    "trajectory_type": "success" if not is_neg else "ongoing",
                    "sample_weight": float(sw),
                    "is_negative": bool(is_neg),
                    "instruction": {"general": [{"images": ["images.front", "images.wrist"], "conversations": [
                        {"from": "human", "value": "<image>\n<image>\n" + base_prompt},
                        {"from": "gpt", "value": ""},
                    ]}]},
                    "images": {
                        "front": [{"path": str(TARGET_ON_113 / "media" / rel_f), "start": 0}],
                        "wrist": [{"path": str(TARGET_ON_113 / "media" / rel_w), "start": 0}],
                    },
                    "proprios": {
                        "arm_joint": np.repeat(state_c[:7][None], 30, axis=0).tolist(),
                        "gripper_pos": np.repeat(state_c[7:8][None], 30, axis=0).tolist(),
                    },
                    "actions": {
                        "arm_joint": act_c[:, :7].tolist(),
                        "gripper_pos": act_c[:, 7:8].tolist(),
                    },
                    "source": {
                        "dataset": f"nero_{tkey}_rollout_v1",
                        "run": rid, "chunk": ci, "variant": ev.get("variant"),
                        "fail_kind": fail_kind, "step_index": step_idx_30,
                    },
                }
                rec = (traj, (pos_dir if not is_neg else neg_dir) / f"{rid}_c{ci:03d}.json")
                (neg_records if is_neg else pos_records).append(rec)

    # 自动设置 sample_repeat，使 Rollout 正负样本总体在训练池中占 ~30% 左右（人类帧约在 dwell 后减半）
    approx_human_samples = max(human_frames * 0.5, 1000)
    total_ro = max(len(pos_records) + len(neg_records), 1)
    rep = int(np.clip(round((approx_human_samples * 0.4) / total_ro), 10, 120))
    for traj, path in pos_records + neg_records:
        traj["sample_repeat"] = rep
        path.write_text(json.dumps(traj, ensure_ascii=False, separators=(",", ":")))

    print(f"[Rollout] 正样本 chunks={len(pos_records)}, 负样本 chunks={len(neg_records)}, sample_repeat={rep}")

if __name__ == "__main__":
    if OUT_DIR.exists():
        print(f"目录已存在: {OUT_DIR}，请先确认或删除后再运行")
    else:
        hf = build_human_anchor()
        build_rollout_data(hf)
        print(f"完成！请将 {OUT_DIR} 传输到 113 机的 {TARGET_ON_113}")
