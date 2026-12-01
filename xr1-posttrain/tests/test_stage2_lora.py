import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from mibot.models.VLA.xr1 import DiT, xr1
from mibot.models.runner.base_runner import BaseRunner


class DummySelfAttention(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)


class DummyVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.ModuleDict({"self_attn": DummySelfAttention()}) for _ in range(2)]
        )


def make_stage2_model(dit_layers=2):
    model = xr1.__new__(xr1)
    nn.Module.__init__(model)
    model.vlm = DummyVLM()
    model.dit = DiT(layer_num=dit_layers)
    model.model_dtype = torch.float32
    model.stage2 = True
    model.reset_action_boundaries_after_load = False
    model.vlm_lora = {
        "enabled": True,
        "load_before_checkpoint": True,
        "r": 4,
        "alpha": 8,
        "dropout": 0.0,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    }
    model.ae_lora = {
        "enabled": True,
        "r": 4,
        "alpha": 8,
        "dropout": 0.0,
        "target_modules": ["qkv_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    }
    model.stage2_full_trainable_modules = []
    model._vlm_lora_injected = False
    model._ae_lora_injected = False
    return model


def test_stage2_rejects_action_boundary_reset(monkeypatch):
    monkeypatch.setattr(xr1, "_build_model", lambda self: None)
    with pytest.raises(ValueError, match="reset_action_boundaries must be false"):
        xr1(stage2=True, reset_action_boundaries=True)


def test_stage2_injects_vlm_before_load_and_ae_after_load():
    model = make_stage2_model()

    model.prepare_for_checkpoint_load()
    before_names = {name for name, _ in model.named_parameters()}
    assert any(name.startswith("vlm.") and ".lora_A." in name for name in before_names)
    assert not any(name.startswith("dit.") and ".lora_A." in name for name in before_names)

    model.prepare_posttrain_adaptation()
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(
        (name.startswith("vlm.") or name.startswith("dit.")) and ".lora_" in name
        for name in trainable
    )
    ae_targets = {
        name.split(".lora_", 1)[0].rsplit(".", 1)[-1]
        for name in trainable
        if name.startswith("dit.")
    }
    assert ae_targets == {"qkv_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    assert not any(
        parameter.requires_grad and ".lora_" not in name
        for name, parameter in model.dit.named_parameters()
    )


def test_stage2_lora_checkpoint_round_trip(tmp_path):
    source = make_stage2_model(dit_layers=1)
    source.prepare_for_checkpoint_load()
    source.prepare_posttrain_adaptation()
    checkpoint = tmp_path / "stage2.pt"
    torch.save(source.state_dict(), checkpoint)

    restored = make_stage2_model(dit_layers=1)
    restored.prepare_for_checkpoint_load()
    restored.prepare_posttrain_adaptation()
    info = restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=False)
    assert info.missing_keys == []
    assert info.unexpected_keys == []
    assert source.parameter_statistics() == restored.parameter_statistics()


def test_inference_loader_prepares_checkpoint_structure_before_adaptation(monkeypatch):
    from mibot.server import deploy

    calls = []

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))

        def prepare_for_checkpoint_load(self):
            calls.append("prepare_for_load")
            self.requires_grad_(False)

        def prepare_posttrain_adaptation(self):
            calls.append("prepare_posttrain")
            assert not self.weight.requires_grad

        def load_state_dict(self, state_dict, strict=True):
            calls.append("strict_load")
            assert strict is True
            assert set(state_dict) == {"weight"}
            return "all keys matched"

    cfg = type("Cfg", (), {"model": type("ModelCfg", (), {"params": type("Params", (), {"model": {}})()})()})()
    monkeypatch.setattr(deploy.Config, "fromfile", lambda _: cfg)
    monkeypatch.setattr(deploy.MIMODEL, "build", lambda _: DummyModel())
    loaded_paths = []

    def fake_load(path, **kwargs):
        loaded_paths.append(path)
        return {"module": {"model.weight": torch.ones(1)}}

    monkeypatch.setattr(deploy.torch, "load", fake_load)

    _, model = deploy.load_model("/unused", "cpu", checkpoint="step2500")

    assert calls == ["prepare_for_load", "prepare_posttrain", "strict_load"]
    assert loaded_paths == [
        "/unused/step2500/checkpoint/mp_rank_00_model_states.pt"
    ]
    assert model.training is False


def test_model_state_path_resolves_deepspeed_directory(tmp_path):
    checkpoint_dir = tmp_path / "run.ckpt" / "checkpoint"
    checkpoint_dir.mkdir(parents=True)
    model_file = checkpoint_dir / "mp_rank_00_model_states.pt"
    torch.save({"module": {}}, model_file)
    (tmp_path / "run.ckpt" / "latest").write_text("checkpoint\n", encoding="utf-8")

    assert BaseRunner.resolve_model_state_path(tmp_path / "run.ckpt") == model_file


def test_checkpoint_mismatch_is_fatal(monkeypatch, tmp_path):
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))

    checkpoint = tmp_path / "bad.pt"
    torch.save({"module": {"model.wrong": torch.ones(1)}}, checkpoint)
    monkeypatch.setattr("mibot.models.runner.base_runner.MIMODEL.build", lambda _: DummyModel())
    runner = BaseRunner(
        {"pretrained": str(checkpoint), "model": {}, "optimizer": {}, "scheduler": None}
    )

    with pytest.raises(RuntimeError, match="does not match"):
        runner.configure_model()


def test_cuda_train_import_does_not_activate_torch_npu():
    xr1_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["XR1_DEVICE_TYPE"] = "cuda"
    env["PYTHONPATH"] = str(xr1_root)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import tools.train; assert 'torch_npu' not in sys.modules",
        ],
        cwd=xr1_root,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_runtime_video_decode_falls_back_when_decord_codec_fails(monkeypatch):
    import imageio.v2 as imageio
    import numpy as np

    from mibot.data.datasets import json_dataset

    class BrokenDecord:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("codec unavailable")

    class FakeFFmpegReader:
        def get_data(self, index):
            return np.full((2, 3, 3), index, dtype=np.uint8)

        def close(self):
            return None

    monkeypatch.setattr(json_dataset, "_DecordVideoReader", BrokenDecord)
    monkeypatch.setattr(imageio, "get_reader", lambda *_args, **_kwargs: FakeFFmpegReader())
    batch = json_dataset.VideoReader("fake-av1.mp4").get_batch([0, 2]).asnumpy()
    assert batch.shape == (2, 2, 3, 3)
    assert batch[1].tolist() == np.full((2, 3, 3), 2, dtype=np.uint8).tolist()


def test_stage2_config_save_does_not_overwrite_shared_assets(tmp_path, monkeypatch):
    from mmengine import Config

    from mibot.utils.cfg_utils import process_save_cfg

    monkeypatch.chdir(tmp_path)
    cfg = Config(
        {
            "trainer": {
                "default_root_dir": str(tmp_path / "runs"),
                "project": "xr1-stage2",
                "exp_name": "smoke",
                "num_nodes": 1,
                "max_steps": 1,
            },
            "model": {"params": {"model": {"stage2": True}}},
        }
    )
    process_save_cfg(cfg)
    output = tmp_path / "runs/project_xr1-stage2/smoke"
    assert (output / "config.py").is_file()
    assert (output / "config.yaml").is_file()
    assert not (tmp_path / "assets/config.py").exists()


def test_converter_maps_single_piper_to_explicit_right_arm():
    import numpy as np

    from scripts.convert_lerobot_v3_to_xr1 import episode_json

    source_state = np.arange(14, dtype=np.float32).reshape(2, 7)
    source_action = source_state + 1
    payload = episode_json(
        "test",
        2,
        "ego.mp4",
        "real-wrist.mp4",
        "black.mp4",
        3,
        4,
        5,
        "right",
        source_state,
        source_action,
    )
    assert payload["proprios"]["left_arm_joint"] == [[0.0] * 6] * 2
    assert payload["proprios"]["right_arm_joint"] == source_state[:, :6].tolist()
    assert payload["actions"]["right_gripper_pos"] == source_action[:, 6:7].tolist()
    assert payload["observations"]["wrist_left"][0]["path"] == "black.mp4"
    assert payload["observations"]["wrist_left"][0]["start"] == 5
    assert payload["observations"]["wrist_right"][0]["path"] == "real-wrist.mp4"
    assert payload["observations"]["wrist_right"][0]["start"] == 4
