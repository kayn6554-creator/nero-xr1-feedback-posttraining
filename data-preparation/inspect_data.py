#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
只读检查 NERO VLA 推理记录（A）与人工评测（B）的对齐情况。
默认运行位置：102 采集机。
只读取 JSON / JSONL / NPZ / images 目录，不修改或删除任何数据。
"""

import os
import json
import glob
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

RUNS_DIR = Path(os.environ.get("NERO_VLA_RUNS", "/data/panhe/vla_runs"))
EVAL_DIR = Path(os.environ.get("NERO_VLA_EVAL_DIR", "/data/panhe/vla_eval"))


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        print(f"[读取失败] {path}: {exc}")
        return None


def load_jsonl(path):
    rows = []
    bad_lines = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                bad_lines.append((line_no, str(exc)))
    return rows, bad_lines


def print_json(title, path):
    print(f"\n===== {title}: {path} =====")
    if not path.exists():
        print("[不存在]")
        return
    obj = read_json(path)
    if obj is not None:
        print(json.dumps(obj, ensure_ascii=False, indent=2))


def inspect_npz(path):
    print(f"\n===== NPZ: {path} =====")
    if not path.exists():
        print("[不存在]")
        return

    try:
        # 项目自己的 chunks.npz 可能包含 object array，因此允许 pickle。
        # 仅对本项目可信来源的本地文件运行。
        with np.load(path, allow_pickle=True) as data:
            for key in data.files:
                arr = data[key]
                print(f"{key}: shape={arr.shape}, dtype={arr.dtype}")

                if arr.size == 0:
                    continue

                if key in {
                    "step", "step_flag", "step_boundary_index",
                    "step_flag_waiting", "step_flag_pause",
                    "step_flag_confirmed_step",
                }:
                    print("  前 20 个:", arr[:20].tolist())
                    try:
                        values, counts = np.unique(arr, return_counts=True)
                        print("  唯一值计数:", {
                            str(v): int(c) for v, c in zip(values, counts)
                        })
                    except Exception:
                        pass

                if key == "columns":
                    print("  列名:", arr.tolist())

                if key == "rows":
                    print("  前 2 行:", arr[:2].tolist())

    except Exception as exc:
        print(f"[NPZ 读取失败] {exc}")


def main():
    print("========== 0. 路径检查 ==========")
    print("RUNS_DIR:", RUNS_DIR, "exists=", RUNS_DIR.is_dir())
    print("EVAL_DIR:", EVAL_DIR, "exists=", EVAL_DIR.is_dir())

    if not RUNS_DIR.is_dir():
        print("\n[停止] 推理记录目录不存在。请先核对 NERO_VLA_RUNS。")
        return
    if not EVAL_DIR.is_dir():
        print("\n[停止] 人工评测目录不存在。请先核对 NERO_VLA_EVAL_DIR。")
        return

    # ---------------------------------------------------------
    # 1. 读取人工评测
    # ---------------------------------------------------------
    print("\n========== 1. 人工评测记录 ==========")
    eval_records = []
    sample_jsonl_lines = []

    jsonl_files = sorted(EVAL_DIR.glob("*.jsonl"))
    if not jsonl_files:
        print("[提示] 没有找到任何 *.jsonl 文件。")

    for jf in jsonl_files:
        task_name = jf.stem
        rows, bad_lines = load_jsonl(jf)

        print(f"\n--- {jf.name}: 有效 {len(rows)} 条，错误行 {len(bad_lines)} 条 ---")
        if bad_lines:
            print("错误行示例:", bad_lines[:3])

        by_var = defaultdict(lambda: {"total": 0, "succ": 0, "fail": 0})
        fail_kinds = Counter()
        step_status = Counter()

        for row in rows:
            item = dict(row)
            item["_task_file"] = task_name
            item["_source_file"] = jf.name
            eval_records.append(item)

            variant = str(row.get("variant") or "unknown")
            by_var[variant]["total"] += 1

            if row.get("success") is True:
                by_var[variant]["succ"] += 1
            elif row.get("success") is False:
                by_var[variant]["fail"] += 1
                fail_kinds[str(row.get("fail_kind") or "未填写")] += 1

            steps = row.get("steps") or {}
            for step_no, status in steps.items():
                step_status[(str(step_no), str(status))] += 1

            if len(sample_jsonl_lines) < 3:
                sample_jsonl_lines.append((jf.name, row))

        for variant, stats in sorted(by_var.items()):
            total = stats["total"]
            succ = stats["succ"]
            fail = stats["fail"]
            rate = succ / max(1, total) * 100
            print(
                f"  variant={variant}: "
                f"成功={succ}, 失败={fail}, 总计={total}, "
                f"成功率(按已标注success字段)={rate:.1f}%"
            )

        if fail_kinds:
            print("  fail_kind:", fail_kinds.most_common(10))

        if step_status:
            print("  step 状态计数:", {
                f"step{step}_{status}": count
                for (step, status), count in sorted(step_status.items())
            })

    print("\n--- 2~3 条 JSONL 原始记录样例 ---")
    for filename, row in sample_jsonl_lines:
        print(f"[{filename}]")
        print(json.dumps(row, ensure_ascii=False))

    # ---------------------------------------------------------
    # 2. 与运行目录严格对齐
    # ---------------------------------------------------------
    print("\n========== 2. A/B 对齐情况 ==========")
    run_ids = sorted({
        str(row.get("run", "")).strip()
        for row in eval_records
        if str(row.get("run", "")).strip()
    })

    aligned_summary = []
    missing_run_root = []
    missing_live_summary = []
    missing_chunks = []
    missing_feedback = []
    missing_meta = []

    for run_id in run_ids:
        run_root = RUNS_DIR / run_id
        live_dir = run_root / "live"

        if not run_root.is_dir():
            missing_run_root.append(run_id)
            continue

        summary_path = live_dir / "summary.json"
        if not summary_path.is_file():
            missing_live_summary.append(run_id)
            continue

        chunks_path = live_dir / "chunks.npz"
        feedback_path = live_dir / "feedback.npz"
        meta_path = live_dir / "meta_web.json"

        if not chunks_path.is_file():
            missing_chunks.append(run_id)
        if not feedback_path.is_file():
            missing_feedback.append(run_id)
        if not meta_path.is_file():
            missing_meta.append(run_id)

        aligned_summary.append({
            "run": run_id,
            "summary": summary_path.is_file(),
            "chunks": chunks_path.is_file(),
            "feedback": feedback_path.is_file(),
            "meta": meta_path.is_file(),
        })

    print("人工评测总记录:", len(eval_records))
    print("人工评测中不同 run 数:", len(run_ids))
    print("找到运行根目录:", len(run_ids) - len(missing_run_root))
    print("找到 live/summary.json:", sum(x["summary"] for x in aligned_summary))
    print("找到 chunks.npz:", sum(x["chunks"] for x in aligned_summary))
    print("找到 feedback.npz:", sum(x["feedback"] for x in aligned_summary))
    print("找到 meta_web.json:", sum(x["meta"] for x in aligned_summary))

    for title, missing in [
        ("缺失运行根目录", missing_run_root),
        ("缺失 live/summary.json", missing_live_summary),
        ("缺失 chunks.npz", missing_chunks),
        ("缺失 feedback.npz", missing_feedback),
        ("缺失 meta_web.json", missing_meta),
    ]:
        print(f"{title}: {len(missing)}")
        if missing:
            print("  示例:", missing[:20])

    # 检查评测记录中同一个 run 是否重复出现
    run_counts = Counter(
        str(row.get("run", "")).strip()
        for row in eval_records
        if str(row.get("run", "")).strip()
    )
    duplicates = {run: n for run, n in run_counts.items() if n > 1}
    print("重复评测 run 数:", len(duplicates))
    if duplicates:
        print("重复示例:", list(duplicates.items())[:20])

    # ---------------------------------------------------------
    # 3. 选择一条真实匹配记录检查内部结构
    # ---------------------------------------------------------
    print("\n========== 3. 样本运行目录 ==========")
    candidates = [
        row for row in aligned_summary
        if row["summary"] and row["chunks"]
    ]
    sample_run = candidates[-1]["run"] if candidates else None

    if not sample_run:
        # 若评测记录没有可用匹配项，退回到最新的 live 运行目录。
        live_dirs = sorted(
            p.parent.parent for p in RUNS_DIR.glob("*/live/summary.json")
        )
        if live_dirs:
            sample_run = live_dirs[-1].name

    if not sample_run:
        print("[提示] 没有找到包含 live/summary.json 的运行记录。")
        return

    live_dir = RUNS_DIR / sample_run / "live"
    print("选中 run:", sample_run)
    print("目录:", live_dir)

    print_json("完整 summary.json", live_dir / "summary.json")
    print_json("完整 meta_web.json", live_dir / "meta_web.json")

    inspect_npz(live_dir / "chunks.npz")
    inspect_npz(live_dir / "feedback.npz")

    img_dir = live_dir / "images"
    print("\n===== images/ =====")
    if img_dir.is_dir():
        files = sorted(p.name for p in img_dir.iterdir())
        print("文件/目录数:", len(files))
        print("前 20 个:", files[:20])
    else:
        print("[不存在]")

    print("\n========== 检查结束 ==========")
    print("本脚本只读取文件，没有修改、删除或复制任何数据。")


if __name__ == "__main__":
    main()
