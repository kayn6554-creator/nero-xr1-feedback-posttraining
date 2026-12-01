import json
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from mibot.data.datasets.json_dataset import JsonDataset
from mibot.data.collate.custom_collate import CustomCollate

root = Path('/mnt/wzh/dataset/xr1_nero3_single_20261031')
cfg = OmegaConf.load(root/'nero3_single_20261031.yaml')
params = OmegaConf.to_container(cfg.data.params)
params.update(max_steps=3531,finite_epoch=True)
ds = JsonDataset(params)
assert len(ds) == 94125 and len(ds.files) == 261
by_file = {}
for i,s in enumerate(ds.samples):
    by_file.setdefault(s['file'],{})[s['frame_index']] = i
selected = []
for name in ['nero_weigh_v1','nero_temp_v1','nero_wind_v1']:
    files = sorted(f for f in by_file if '/'+name+'/' in f)
    # Check episode boundaries and mid-video offsets in the first/middle/last episode.
    for f in [files[0],files[len(files)//2],files[-1]]:
        traj = ds._read_json(f)
        for frame in [0,traj['num_frames']//2,traj['num_frames']-1]:
            item = ds[by_file[f][frame]]
            steps = min(30,traj['num_frames']-frame)
            expected = np.concatenate([
                np.asarray(traj['actions']['arm_joint'][frame:frame+steps])-np.asarray(traj['proprios']['arm_joint'][frame]),
                np.asarray(traj['actions']['gripper_pos'][frame:frame+steps])-np.asarray(traj['proprios']['gripper_pos'][frame])],axis=1)
            recovered = item['action'][:steps,:8].numpy()*(ds.std[:steps,:8]+1e-6)+ds.mean[:steps,:8]
            np.testing.assert_allclose(recovered,expected,atol=5e-7)
            assert not item['state'][:,8:].any() and not item['action'][:,8:].any()
            assert not item['action_mask'][:,8:].any()
            assert item['action_mask'].sum() == 8*steps
            images = [part for msg in item['messages'] for part in msg['content'] if part['type']=='image']
            assert len(images)==2
            assert all(np.asarray(x['image']).std()>0 for x in images)
            if frame==0 and f==files[0]: selected.append(item)
collate = CustomCollate()
batch = collate(selected)
assert batch['image_grid_thw'].shape[0] == 6
assert batch['action'].shape == (3,30,60)
assert batch['state'].shape == (3,1,60)
assert not batch['action_mask'][:,:,8:].any()
report = {'episodes':len(ds.files),'frames':len(ds),'decoded_samples':27,'images_per_sample':2,
          'collated_samples':3,'image_grids':6,'action_shape':list(batch['action'].shape),
          'supervised_action_dims':8,'unused_dims_masked':True,'rtc':False}
(root.parent/'nero3_loader_verification_20261031.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
