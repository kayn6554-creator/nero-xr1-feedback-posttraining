#!/usr/bin/env python3
"""Convert three LeRobot v3 Nero recordings to native single-arm XR1 JSON."""
import argparse
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

NAMES = ('nero_weigh_v1', 'nero_temp_v1', 'nero_wind_v1')


def transcode(job):
    src, dst, expected = job
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.writing.mp4')
    if not dst.exists():
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-threads', '2',
                        '-i', str(src), '-map', '0:v:0', '-an', '-c:v', 'libx264',
                        '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
                        '-threads', '2', '-vsync', '0', str(tmp)], check=True)
        tmp.replace(dst)
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_read_frames,width,height,avg_frame_rate',
        '-of', 'json', str(dst)]))['streams'][0]
    assert int(probe['nb_read_frames']) == expected, (src, probe, expected)
    assert (probe['width'], probe['height']) == (640, 480)
    assert probe['avg_frame_rate'] == '10/1', probe
    return {'path': str(dst), 'frames': expected, 'sha256': hashlib.sha256(dst.read_bytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--target', required=True, help='Final server directory embedded in JSON')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    source, out, target = Path(a.source), Path(a.output), Path(a.target)
    out.mkdir(parents=True, exist_ok=True)
    manifest, videos, all_states = [], {}, []
    sums, squares, counts = np.zeros((30, 7)), np.zeros((30, 7)), np.zeros((30, 7), dtype=np.int64)
    for name in NAMES:
        root = source / name
        info = json.loads((root / 'meta/info.json').read_text())
        assert info['fps'] == 10 and info['robot_type'] == 'nero_follower'
        for key in ('action', 'observation.state'):
            assert info['features'][key]['names'] == [f'joint{i}.pos' for i in range(1, 8)] + ['gripper.pos']
        episodes = [e for p in sorted((root / 'meta/episodes').rglob('*.parquet')) for e in pq.read_table(p).to_pylist()]
        episodes.sort(key=lambda e: e['episode_index'])
        rows = [r for p in sorted((root / 'data').rglob('*.parquet')) for r in pq.read_table(p).to_pylist()]
        rows.sort(key=lambda r: r['index'])
        assert len(rows) == info['total_frames'] and len(episodes) == info['total_episodes']
        assert [r['index'] for r in rows] == list(range(len(rows)))
        dataset_summary = {'name': name, 'episodes': len(episodes), 'frames': len(rows), 'outcomes': {}, 'max_camera_gap_ms': 0, 'duplicate_camera_stamps': 0}
        for ep in episodes:
            ei, n = int(ep['episode_index']), int(ep['length'])
            d = rows[int(ep['dataset_from_index']):int(ep['dataset_to_index'])]
            assert len(d) == n and [r['frame_index'] for r in d] == list(range(n))
            assert all(r['episode_index'] == ei for r in d)
            assert np.allclose([r['timestamp'] for r in d], np.arange(n)/10, atol=1e-4)
            state = np.asarray([r['observation.state'] for r in d], dtype=np.float64)
            action = np.asarray([r['action'] for r in d], dtype=np.float64)
            assert state.shape == action.shape == (n, 8)
            assert np.isfinite(state).all() and np.isfinite(action).all()
            # Preserve recorded physical gripper units. Quantile range is 0..0.1;
            # action std 0.1 maps a full-travel delta to [-1,1]. No Piper scaling.
            assert min(state[:, 7].min(), action[:, 7].min()) >= -1e-5
            assert max(state[:, 7].max(), action[:, 7].max()) <= .10001
            all_states.append(state)
            for k in range(30):
                m = n-k
                if m <= 0: continue
                delta = action[k:, :7] - state[:m, :7]
                moving = np.abs(delta) >= 1e-4
                sums[k] += np.where(moving, delta, 0).sum(axis=0)
                squares[k] += np.where(moving, delta*delta, 0).sum(axis=0)
                counts[k] += moving.sum(axis=0)
            stamps = np.asarray([r['camera.stamp_ms'] for r in d])
            gap = np.diff(stamps, axis=0)
            assert (gap >= 0).all(), (name, ei, 'backward camera timestamp')
            dataset_summary['max_camera_gap_ms'] = max(dataset_summary['max_camera_gap_ms'], float(gap.max()))
            dataset_summary['duplicate_camera_stamps'] += int((gap == 0).sum())
            outcome = str(ep.get('episode_success', 'unreviewed'))
            dataset_summary['outcomes'][outcome] = dataset_summary['outcomes'].get(outcome, 0) + 1
            images = {}
            for cam in ('front', 'wrist'):
                key = 'observation.images.'+cam
                stem = 'videos/'+key+'/'
                rel = Path(name) / info['video_path'].format(video_key=key, chunk_index=int(ep[stem+'chunk_index']), file_index=int(ep[stem+'file_index']))
                start, end = float(ep[stem+'from_timestamp'])*10, float(ep[stem+'to_timestamp'])*10
                assert abs(start-round(start)) < 1e-3 and abs(end-start-n) < 1e-3
                src = source/rel
                assert src.is_file()
                dst = out/'media'/rel
                previous = videos.get(str(src), (src, dst, 0))
                videos[str(src)] = (src, dst, max(previous[2], round(end)))
                images[cam] = [{'path': str(target/'media'/rel), 'start': round(start)}]
            tasks = ep['tasks']
            assert tasks and all(isinstance(t, str) and t.strip() for t in tasks)
            traj = {
                'time': f'{name}/episode_{ei:06d}', 'num_frames': n, 'fps': 10,
                'trajectory_type': 'success' if outcome == 'success' else 'ongoing',
                'instruction': {'general': [{'images': ['images.front', 'images.wrist'], 'conversations': [
                    {'from': 'human', 'value': '<image>\n<image>\n'+task},
                    {'from': 'gpt', 'value': ''}]} for task in tasks]},
                'images': images,
                'proprios': {'arm_joint': state[:, :7].tolist(), 'gripper_pos': state[:, 7:].tolist()},
                'actions': {'arm_joint': action[:, :7].tolist(), 'gripper_pos': action[:, 7:].tolist()},
                'source': {'dataset': name, 'episode_index': ei, 'episode_success': outcome,
                           'camera_stamp_ms': stamps.tolist(), 'step_index': [r['step_index'] for r in d],
                           'item_index': [r['item_index'] for r in d],
                           'action_semantics': 'recorded absolute command at t, no shift; joints radians, gripper physical 0..0.1'},
            }
            dest = out/'data'/name/f'episode_{ei:06d}.json'
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(traj, ensure_ascii=False, separators=(',', ':')))
        manifest.append(dataset_summary)
        print(json.dumps(dataset_summary), flush=True)
    mean, std = np.zeros((30,60)), np.ones((30,60))
    mean[:, :7] = sums/np.maximum(counts, 1)
    std[:, :7] = np.sqrt(np.maximum(squares/np.maximum(counts,1)-mean[:, :7]**2, 0))
    std[:, :7] = np.where(std[:, :7] > 1e-6, std[:, :7], 1)
    std[:, 7] = .1
    states = np.concatenate(all_states)
    q01, q99 = np.zeros((1,60)), np.zeros((1,60))
    q01[0, :7], q99[0, :7] = np.quantile(states[:, :7], [.01,.99], axis=0)
    const = q99 <= q01
    q01[const], q99[const] = 0, 0
    q99[0,7] = .1
    config = {'data': {'type': 'BaseDataModule', 'params': {'type': 'json', 'max_steps': '${trainer.max_steps}',
              'train_datasets': {'batch_size': 10, 'action_length': 30, 'action_layout': 'nero_joint',
              'paths': [str(target/'data'/name) for name in NAMES],
              'mean': mean.tolist(), 'std': std.tolist(), 'q01': q01.tolist(), 'q99': q99.tolist()}}}}
    (out/'nero3_single_20261031.yaml').write_text('# @package _global_\n# Recomputed from Nero actions/states only; no cached LeRobot image statistics.\n'+yaml.safe_dump(config, sort_keys=False))
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        probes = list(pool.map(transcode, videos.values()))
    report = {'datasets': manifest, 'episodes': sum(x['episodes'] for x in manifest),
              'frames': len(states), 'cameras': ['front','wrist'], 'rtc': False,
              'action_layout': 'nero_joint', 'video_probes': probes}
    (out/'conversion_report.json').write_text(json.dumps(report, indent=2))
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (out/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(out))+'\n' for p in files))
    print('COMPLETE', report['episodes'], report['frames'], len(probes), flush=True)


if __name__ == '__main__':
    main()
