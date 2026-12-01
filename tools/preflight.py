#!/usr/bin/env python3
"""Read-only Phase1/2 configuration and dataset checks. No model load or GPU use."""
import argparse, json, math, sys
from pathlib import Path
from collections import Counter


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--phase', type=int, choices=(1, 2), default=1)
    args = ap.parse_args()
    try:
        import yaml
    except ImportError:
        sys.exit('BLOCKED: use the verified training Python with PyYAML')
    root = args.workspace
    errors, counts = [], Counter()
    def require(ok, message):
        if not ok:
            errors.append(message)
    def read_yaml(p):
        return yaml.safe_load(p.read_text())
    try:
        d = read_yaml(root / 'configs/data' / ('posttrain_m5_phase1.yaml' if args.phase == 1 else 'posttrain_m5_phase2_kto.yaml'))['data']['params']['train_datasets']
        m = read_yaml(root / 'configs/model/posttrain_m5_4090_lora.yaml')['model']['params']
        t = read_yaml(root / 'configs/trainer/ddp_4090_bf16.yaml')['trainer']
    except Exception as e:
        sys.exit(f'BLOCKED: config read failed: {e}')
    require(d.get('action_layout') == 'nero_joint_sb' and d.get('action_length') == 30, 'M5 action layout/horizon mismatch')
    require(d.get('gripper_absolute') is True and d.get('step_prompt') is True, 'M5 gripper or step prompt mismatch')
    for name, n in [('mean',30), ('std',30), ('q01',1), ('q99',1)]:
        v = d.get(name, [])
        require(isinstance(v,list) and len(v)==n and all(isinstance(r,list) and len(r)==60 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in r) for r in v), f'{name} invalid dimensions/values')
    ckpt = Path(m['pretrained']) if args.phase == 1 else Path('/data/hep/panhe/models/m5-posttrain-phase1/merged.ckpt')
    require(ckpt.is_file() or (ckpt/'checkpoint/mp_rank_00_model_states.pt').is_file(), f'checkpoint missing: {ckpt}')
    vlm = Path(m['model']['vlm_config_path'])
    require((vlm/'config.json').is_file(), f'VLM config missing: {vlm}')
    require(t.get('strategy',{}).get('type')=='ddp', 'trainer is not DDP')
    paths = set()
    for raw in d['paths']:
        p = Path(raw)
        require(p.exists(), f'dataset path missing: {p}')
        paths.update([p] if p.is_file() else p.rglob('*.json'))
    require(bool(paths), 'no JSON files')
    for p in sorted(paths):
        try:
            x=json.loads(p.read_text()); n=x['num_frames']; src=x['source']; s=src['step_index']; neg=x.get('is_negative',False)
            assert isinstance(n,int) and n>0, 'invalid num_frames'
            assert len(s)==n and all(i in (1,2,3,4) for i in s), 'invalid step_index'
            for group in ('proprios','actions'):
                for key, width in [('arm_joint',7),('gripper_pos',1)]:
                    a=x[group][key]
                    assert len(a)==n and all(len(row)==width and all(isinstance(v,(int,float)) and math.isfinite(v) for v in row) for row in a), f'{group}.{key} invalid'
            w=x.get('sample_weight',1.0); rep=x.get('sample_repeat',1); valid=x.get('valid_frames',list(range(n)))
            assert isinstance(w,(int,float)) and math.isfinite(w) and w>0, 'invalid sample_weight'
            assert isinstance(rep,int) and rep>=1, 'invalid sample_repeat'
            assert isinstance(neg,bool), 'invalid is_negative'
            assert isinstance(valid,list) and valid and all(isinstance(i,int) and 0<=i<n for i in valid), 'invalid valid_frames'
            eff=x.get('effective_steps',30)
            assert isinstance(eff,int) and 1<=eff<=30, 'invalid effective_steps'
            assert args.phase==2 or not neg, 'negative in Phase1'
            for prompt in x['instruction']['general']:
                keys=prompt['images']; turns=prompt['conversations']; assert len(turns)>=2, 'missing turns'
                media=0
                for key in keys:
                    obj=x
                    for k in key.split('.'): obj=obj[k]
                    for info in obj:
                        assert Path(info['path']).is_file(), f'missing media: {info["path"]}'
                        media+=1
                assert sum(t['value'].count('<image>') for t in turns if t['from']=='human')==media, 'image placeholder mismatch'
            kind='negative' if neg else 'rollout_positive' if 'valid_frames' in x else 'human'
            counts[kind+'_files']+=1; counts[kind+'_anchors_before_dwell']+=len(valid)*rep
        except Exception as e:
            errors.append(f'{p}: {type(e).__name__}: {e}')
    print(json.dumps(dict(counts),indent=2))
    print(f'checked {len(paths)} JSON files; {len(errors)} error(s)')
    for err in errors[:50]: print('BLOCKED:',err)
    if not errors: print('PASS: static asset checks only; run Dataset/collate and GPU smoke next')
    return bool(errors)

if __name__=='__main__':
    sys.exit(main())
