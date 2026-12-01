import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from lightning import LightningModule, Trainer
from torch.utils.data import DataLoader, TensorDataset

from mibot.data.datasets.json_dataset import JsonDataset
from mibot.utils.epoch_checkpoint import SelectedEpochCheckpoint
from mibot.utils.io import build_action_mask


def test_single_arm_target_and_mask():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'episode.json'
        state = np.arange(24, dtype=float).reshape(3,8)/100
        target = state+.05
        traj = {'num_frames':3, 'trajectory_type':'success',
                'proprios':{'arm_joint':state[:,:7].tolist(),'gripper_pos':state[:,7:].tolist()},
                'actions':{'arm_joint':target[:,:7].tolist(),'gripper_pos':target[:,7:].tolist()},
                'instruction':{'general':[{'images':[], 'conversations':[{'from':'human','value':'task'}, {'from':'gpt','value':''}]}]}}
        p.write_text(json.dumps(traj))
        dataset = JsonDataset({'finite_epoch':True,'train_datasets':{
            'paths':[str(p)],'action_length':30,'action_layout':'nero_joint','batch_size':1,
            'mean':np.zeros((30,60)).tolist(),'std':np.ones((30,60)).tolist(),
            'q01':np.zeros((1,60)).tolist(),'q99':np.ones((1,60)).tolist()}})
        for i,sample in enumerate(dataset.samples):
            frame = sample['frame_index']
            result = dataset[i]
            n = 3-frame
            np.testing.assert_allclose(result['action'][:n,:8], target[frame:]-state[frame],atol=1e-6)
            assert not result['action'][:,8:].any()
            assert result['action_mask'][:n,:8].sum() == 8*n
            assert not result['action_mask'][n:].any()
            assert not result['action_mask'][:,8:].any()
            assert len(result['messages']) == 4
        mask = build_action_mask(30,action_layout='nero_joint')
        assert mask[:,:8].all() and not mask[:,8:].any()


class TinyModel(LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def training_step(self,batch,batch_idx):
        return self.weight.square().sum()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(),lr=.01)


def test_selected_epochs_actually_saved(tmp_path):
    trainer = Trainer(accelerator='cpu', devices=1, max_epochs=3, logger=False,
                      enable_progress_bar=False, enable_model_summary=False,
                      callbacks=[SelectedEpochCheckpoint('2,3',str(tmp_path))])
    trainer.fit(TinyModel(),DataLoader(TensorDataset(torch.ones(4)),batch_size=2))
    files = sorted(p.name for p in tmp_path.glob('*.ckpt'))
    assert files == ['epoch2-step4.ckpt','epoch3-step6.ckpt']
    assert torch.load(tmp_path/files[0],weights_only=False)['epoch'] == 1
    assert torch.load(tmp_path/files[1],weights_only=False)['epoch'] == 2


def test_nero_model_disables_prefix_training():
    import yaml
    from mibot.models.VLA.xr1 import xr1
    cfg = yaml.safe_load(Path('configs/model/posttrain_nero_joint_full.yaml').read_text())
    kwargs = cfg['model']['params']['model'].copy()
    kwargs.pop('type')
    with patch.object(xr1, '_build_model'):
        model = xr1(**kwargs)
    assert model.action_layout == 'nero_joint'
    assert not model.async_train
    assert all(model._sample_training_prefix_length() == 0 for _ in range(100))
