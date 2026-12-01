from unittest.mock import Mock
import numpy as np
import pytest
import torch
from scripts.serve_openpi_policy import XR1OpenPIPolicy, nero_delta_to_absolute
from mibot.utils.io import build_action_mask


def policy():
    p=XR1OpenPIPolicy.__new__(XR1OpenPIPolicy)
    p.action_layout='nero_joint'
    p.CAMERA_KEYS=('front','wrist')
    p.default_prompt='measure water temperature'
    p.device=torch.device('cpu')
    p.processor=Mock()
    p.processor.apply_chat_template.return_value={'input_ids':torch.ones((1,3),dtype=torch.long)}
    return p


def obs():
    return {'state':np.array([.1,.2,.3,.4,.5,.6,.7,.08],dtype=np.float32),
            'images':{'front':np.full((80,100,3),50,dtype=np.uint8),
                      'wrist':np.full((3,80,100),100,dtype=np.uint8)}}


def test_eighth_slot_is_gripper_and_seventh_joint_preserved():
    state=obs()['state']
    delta=np.zeros((30,60),dtype=np.float32)
    delta[:,6]=.05
    delta[:,7]=-.01
    result=nero_delta_to_absolute(delta,state)
    assert result.shape==(30,8)
    np.testing.assert_allclose(result[:,6],.75)
    np.testing.assert_allclose(result[:,7],.07)
    np.testing.assert_allclose(result[0],result[-1])
    with pytest.raises(ValueError):nero_delta_to_absolute(delta,np.zeros(14))
    with pytest.raises(ValueError):nero_delta_to_absolute(delta+np.nan,state)


@pytest.mark.parametrize('aliases',[False,True])
def test_only_two_real_images_and_eight_state_slots(aliases):
    p=policy();o=obs()
    if aliases:o['images']={'cam_high':o['images']['front'],'cam_left_wrist':o['images']['wrist']}
    batch,state=p._prepare(o)
    np.testing.assert_allclose(batch['state'][0,0,:8],o['state'])
    assert not batch['state'][0,0,8:].any()
    messages=p.processor.apply_chat_template.call_args.args[0][0]
    images=[x for m in messages for x in m['content'] if x['type']=='image']
    assert len(images)==2
    assert np.asarray(images[0]['image'])[0,0,0]==50
    assert np.asarray(images[1]['image'])[0,0,0]==100
    assert build_action_mask(30,action_layout='nero_joint').sum()==30*8


@pytest.mark.parametrize('kind',['state14','missing_wrist','rtc','nan'])
def test_invalid_nero_protocol_rejected(kind):
    p=policy();o=obs()
    if kind=='state14':o['state']=np.zeros(14)
    if kind=='missing_wrist':del o['images']['wrist']
    if kind=='rtc':o['rtc_prefix']=np.zeros((6,8))
    if kind=='nan':o['state'][0]=np.nan
    with pytest.raises((ValueError,KeyError)):p._prepare(o)
