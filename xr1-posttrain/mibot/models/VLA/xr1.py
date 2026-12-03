# Copyright (C) 2026 Xiaomi Corporation.
import math
from contextlib import nullcontext
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.distributions import Beta
from transformers import Qwen3VLConfig
from transformers.activations import ACT2FN
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm, rotate_half
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding
from transformers.modeling_utils import no_init_weights

from mibot.models import MIMODEL
from mibot.models.VLM.qwen3vl import (
    ACTION_END_ID,
    ACTION_START_ID,
    SCORE_ID,
    STATE_ID,
    Qwen3VLForConditionalGeneration,
)
from mibot.utils.model_utils import auto_cast
from mibot.utils.phase21_loss import distributed_weighted_mean, require_disable_adapter


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def repeat_kv(x, repeats):
    return x.repeat_interleave(repeats, dim=1)


def repeat_batch(x, batch_size):
    if x.shape[0] == batch_size:
        return x
    if batch_size % x.shape[0] != 0:
        raise ValueError(f"Cannot repeat batch of size {x.shape[0]} to {batch_size}")
    return x.repeat_interleave(batch_size // x.shape[0], dim=0)


def apply_rotary_pos_emb(query, key, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (query * cos) + (rotate_half(query) * sin), (key * cos) + (rotate_half(key) * sin)


class Projector(nn.Module):
    def __init__(self, input_dim, output_dim, inter_dim=None, num_layers=1, bias=False):
        super().__init__()
        inter_dim = output_dim if inter_dim is None else inter_dim
        if num_layers == 1:
            layers = [nn.Linear(input_dim, output_dim, bias=bias)]
        else:
            layers = [nn.Linear(input_dim, inter_dim, bias=bias)]
            for _ in range(1, num_layers - 1):
                layers.extend([nn.GELU(approximate="tanh"), nn.Linear(inter_dim, inter_dim, bias=bias)])
            layers.extend([nn.GELU(approximate="tanh"), nn.Linear(inter_dim, output_dim, bias=bias)])
        self.layers = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x):
        return self.layers(x)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=False),
        )

    def forward(self, timestep):
        half = self.frequency_embedding_size // 2
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, dtype=torch.float32, device=timestep.device)
            / half
        )
        args = timestep[:, None].float() * frequencies[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(
            self.mlp[0].weight.dtype
        )
        return self.mlp(embedding)[:, None]


class Attention(nn.Module):
    def __init__(self, hidden_size=1024, head_dim=128, kv_heads=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = hidden_size // head_dim
        self.kv_group = self.num_heads // kv_heads
        self.qkv_proj = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_norm = Qwen2RMSNorm(head_dim)
        self.k_norm = Qwen2RMSNorm(head_dim)

    def forward(self, hidden_states, past_key_values, position_embeds, attn_mask):
        batch_size, seq_len, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.unbind(2)
        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(key).transpose(1, 2)
        value = value.transpose(1, 2)
        cos, sin = position_embeds
        if cos.ndim == 4:
            cos, sin = cos[0], sin[0]
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        cache_key, cache_value = past_key_values
        cache_key = repeat_kv(repeat_batch(cache_key, batch_size), self.kv_group)
        cache_value = repeat_kv(repeat_batch(cache_value, batch_size), self.kv_group)
        key = torch.cat([cache_key, key], dim=-2)
        value = torch.cat([cache_value, value], dim=-2)
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        return self.o_proj(output)


class MLP(nn.Module):
    def __init__(self, hidden_size=1024):
        super().__init__()
        intermediate_size = hidden_size * 4
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = ACT2FN["silu"]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, hidden_size=1024):
        super().__init__()
        self.attn = Attention(hidden_size=hidden_size)
        self.mlp = MLP(hidden_size=hidden_size)
        self.input_layernorm = Qwen2RMSNorm(hidden_size, eps=1e-6)
        self.post_layernorm = Qwen2RMSNorm(hidden_size, eps=1e-6)
        self.adaln_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)

    def forward(self, hidden_states, past_key_values, position_embeds, timestep, attn_mask):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            self.adaln_table[None] + timestep
        ).chunk(6, dim=1)
        residual = hidden_states
        hidden_states = modulate(self.input_layernorm(hidden_states), shift_attn, scale_attn)
        hidden_states = residual + gate_attn * self.attn(
            hidden_states, past_key_values, position_embeds, attn_mask
        )
        residual = hidden_states
        hidden_states = modulate(self.post_layernorm(hidden_states), shift_mlp, scale_mlp)
        return residual + gate_mlp * self.mlp(hidden_states)


class DiT(nn.Module):
    def __init__(self, layer_num=36, hidden_size=1024):
        super().__init__()
        self.layer_num = layer_num
        self.layers = nn.ModuleList([DecoderLayer(hidden_size) for _ in range(layer_num)])
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, Qwen2RMSNorm):
            module.weight.data.fill_(1.0)

    def forward(self, hidden_states, past_key_values, attn_mask, position_embeds, timestep):
        start = len(past_key_values) - self.layer_num
        if start < 0:
            raise ValueError("VLM cache has fewer layers than DiT")
        for index, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states,
                past_key_values[start + index],
                position_embeds,
                timestep,
                attn_mask,
            )
        return hidden_states



def _patch_qwen_vision_conv3d(model):
    patched = 0
    for m in model.modules():
        conv = getattr(m, "proj", None)
        if type(m).__name__.endswith("VisionPatchEmbed") and isinstance(conv, nn.Conv3d):
            if tuple(conv.kernel_size) == tuple(conv.stride) and not any(conv.padding) and conv.groups == 1:
                k = conv.in_channels * math.prod(conv.kernel_size)
                def fwd(hidden_states, _c=conv, _k=k):
                    w = _c.weight.view(_c.out_channels, _k)
                    x = hidden_states.reshape(-1, _k).to(w.dtype)
                    return F.linear(x, w, _c.bias).view(-1, _c.out_channels)
                m.forward = fwd
                patched += 1
    return patched

@MIMODEL.register_module()
class xr1(nn.Module):
    STAGE2_FULL_TRAINABLE_MODULES = {
        "state_projector_choice",
        "action_projector_choice",
        "score_projector_choice",
        "state_projector",
        "action_projector",
        "action_output_layer",
        "t_embedder",
        "t_projector",
        "sink",
    }

    def __init__(
        self,
        freq_coefficient=1.0,
        freq_excluded_dims=None,
        ffn_gradient_checkpointing=True,
        async_train=True,
        async_prefix_max=6,
        action_layout="ee",
        training_repeat=4,
        model_dtype="bfloat16",
        attn_implementation="flash_attention_2",
        vlm_config_path="Qwen/Qwen3-VL-4B-Instruct",
        skip_vlm_init=False,
        freeze_input_embeddings=True,
        reset_action_boundaries=False,
        vlm_lora=None,
        stage2=False,
        ae_lora=None,
        stage2_full_trainable_modules=None,
        kto_weight=0.0,
        kto_beta=2.0,
        kto_excluded_dims=None,
        kto_strict_reference=True,
        stepflag_dim=8,
        stepflag_weight=0.5,
        posttrain_from_full_ckpt=False,
    ):
        super().__init__()
        self.state_shape = (1, 60)
        self.action_shape = (30, 60)
        self.freq_coefficient = float(freq_coefficient)
        self.action_layout = str(action_layout)
        default_excluded = [] if self.action_layout in {"piper_joint", "piper_left_joint", "nero_joint"} else [17, 18, 19]
        self.freq_excluded_dims = list(default_excluded if freq_excluded_dims is None else freq_excluded_dims)
        self.ffn_gradient_checkpointing = bool(ffn_gradient_checkpointing)
        self.async_train = bool(async_train)
        self.async_prefix_max = int(async_prefix_max)
        if isinstance(async_prefix_max, bool) or self.async_prefix_max != async_prefix_max or not 1 <= self.async_prefix_max < self.action_shape[0]:
            raise ValueError("async_prefix_max must be an integer in 1..action_horizon-1")
        self.training_repeat = int(training_repeat)
        self.model_dtype = getattr(torch, str(model_dtype))
        self.attn_implementation = str(attn_implementation)
        self.vlm_config_path = str(vlm_config_path)
        self.skip_vlm_init = bool(skip_vlm_init)
        self.freeze_input_embeddings = bool(freeze_input_embeddings)
        self.reset_action_boundaries_after_load = bool(reset_action_boundaries)
        self.vlm_lora = dict(vlm_lora or {})
        self.stage2 = bool(stage2)
        self.ae_lora = dict(ae_lora or {})
        self.stage2_full_trainable_modules = list(stage2_full_trainable_modules or [])
        self.kto_weight = float(kto_weight)
        self.kto_beta = float(kto_beta)
        self.stepflag_dim = int(stepflag_dim)
        self.stepflag_weight = float(stepflag_weight)
        if self.stepflag_dim < 0 or self.stepflag_weight < 0:
            raise ValueError("stepflag_dim and stepflag_weight must be non-negative")
        self.kto_excluded_dims = sorted(
            {int(dim) for dim in (kto_excluded_dims or [])} | {self.stepflag_dim}
        )
        if any(dim < 0 for dim in self.kto_excluded_dims):
            raise ValueError("kto_excluded_dims must contain non-negative action dimensions")
        self.kto_strict_reference = bool(kto_strict_reference)
        if self.kto_weight > 0 and not self.kto_strict_reference:
            raise ValueError("Phase 2.1 requires kto_strict_reference=true")
        self.posttrain_from_full_ckpt = bool(posttrain_from_full_ckpt)
        self._vlm_lora_injected = False
        self._ae_lora_injected = False
        if self.stage2 and self.reset_action_boundaries_after_load:
            raise ValueError(
                "Stage 2 must load the Stage 1 action boundary weights; "
                "reset_action_boundaries must be false"
            )
        self.num_steps = 5
        self.prefix_mask_prob = 0.5
        self.n_choices = 5
        self.beta = Beta(1.5, 1.0)
        self._build_model()

    def _build_model(self):
        config = Qwen3VLConfig.from_pretrained(self.vlm_config_path)
        # The released Qwen config declares text_config.dtype=bfloat16.  That
        # is fine when the model is first built on CPU and converted later,
        # but DeepSpeed ZeRO constructs parameters directly on the accelerator.
        # Ascend 910A cannot initialize those BF16 parameters, so make every
        # nested config and every newly-created auxiliary parameter use the
        # requested training dtype from the start.
        for subconfig in (config, config.text_config, config.vision_config):
            subconfig.dtype = self.model_dtype
            subconfig.torch_dtype = self.model_dtype

        previous_default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(self.model_dtype)
        try:
            init_context = no_init_weights() if self.skip_vlm_init else nullcontext()
            with init_context:
                self.vlm = Qwen3VLForConditionalGeneration._from_config(
                    config,
                    attn_implementation=self.attn_implementation,
                    dtype=self.model_dtype,
                ).train()
            self.vlm.model.get_input_embeddings().requires_grad_(
                not self.freeze_input_embeddings
            )
            self.vlm.model.visual.gradient_checkpointing_enable()
            if self.ffn_gradient_checkpointing:
                for layer in self.vlm.model.language_model.layers:
                    mlp = layer.mlp
                    original_forward = mlp.forward

                    def checkpointed_forward(x, forward=original_forward, module=mlp):
                        if module.training and torch.is_grad_enabled():
                            return torch.utils.checkpoint.checkpoint(forward, x, use_reentrant=False)
                        return forward(x)

                    mlp.forward = checkpointed_forward

            vlm_hidden_size = self.vlm.config.text_config.hidden_size
            self.state_projector_choice = Projector(self.state_shape[-1], vlm_hidden_size, num_layers=2)
            self.action_projector_choice = nn.Sequential(
                Projector(vlm_hidden_size, vlm_hidden_size, num_layers=4),
                Projector(vlm_hidden_size, self.action_shape[-1] * self.n_choices),
            )
            self.score_projector_choice = nn.Sequential(
                Projector(vlm_hidden_size, vlm_hidden_size, num_layers=4),
                Projector(vlm_hidden_size, self.n_choices),
            )
            self.dit = DiT()
            self.state_projector = Projector(self.state_shape[-1], 1024, num_layers=2)
            self.action_projector = Projector(self.action_shape[-1], 1024, num_layers=2)
            self.action_output_layer = Projector(1024, self.action_shape[-1], inter_dim=1024, num_layers=2)
            self.t_embedder = TimestepEmbedder(1024)
            self.t_projector = Projector(1024, 6 * 1024, bias=True)
            self.rotary_emb = Qwen3VLTextRotaryEmbedding(self.vlm.config.text_config)
            self.sink = nn.Embedding(1, 1024)
            self.to(self.model_dtype)
        finally:
            torch.set_default_dtype(previous_default_dtype)

    @staticmethod
    def _lora_config(settings):
        try:
            from peft import LoraConfig
        except ImportError as exc:
            raise RuntimeError("LoRA adaptation requires the peft package") from exc
        return LoraConfig(
            r=int(settings.get("r", 16)),
            lora_alpha=int(settings.get("alpha", 32)),
            lora_dropout=float(settings.get("dropout", 0.05)),
            target_modules=list(settings["target_modules"]),
            bias="none",
        )

    def _inject_vlm_lora(self):
        if self._vlm_lora_injected or not self.vlm_lora.get("enabled", False):
            return
        try:
            from peft import get_peft_model
        except ImportError as exc:
            raise RuntimeError("vlm_lora.enabled=true requires the peft package") from exc

        settings = dict(self.vlm_lora)
        settings.setdefault("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
        self.vlm.requires_grad_(False)
        self.vlm = get_peft_model(self.vlm, self._lora_config(settings)).to(self.model_dtype)
        self._vlm_lora_injected = True

    def _inject_ae_lora(self):
        if self._ae_lora_injected or not self.ae_lora.get("enabled", False):
            return
        try:
            from peft import get_peft_model
        except ImportError as exc:
            raise RuntimeError("ae_lora.enabled=true requires the peft package") from exc

        settings = dict(self.ae_lora)
        settings.setdefault(
            "target_modules",
            ["qkv_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        targets = list(settings["target_modules"])
        matched = {
            name.rsplit(".", 1)[-1]
            for name, module in self.dit.named_modules()
            if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets
        }
        missing = sorted(set(targets) - matched)
        if missing:
            raise ValueError(f"AE LoRA target_modules do not match DiT Linear layers: {missing}")

        # Scoping PEFT to self.dit makes it impossible for an AE target name to
        # accidentally match a similarly named VLM module.
        self.dit.requires_grad_(False)
        self.dit = get_peft_model(self.dit, self._lora_config(settings)).to(self.model_dtype)
        self._ae_lora_injected = True

    def prepare_for_checkpoint_load(self):
        """Build the exact Stage 1 adapter structure before loading its state."""
        load_before = bool(self.vlm_lora.get("load_before_checkpoint", False))
        if self.stage2:
            if not self.vlm_lora.get("enabled", False):
                raise ValueError("Stage 2 requires vlm_lora.enabled=true for Stage 1 compatibility")
            if not self.ae_lora.get("enabled", False):
                raise ValueError("Stage 2 requires ae_lora.enabled=true")
            self.requires_grad_(False)
            if not self.posttrain_from_full_ckpt:
                load_before = True
        if load_before:
            self._inject_vlm_lora()

    def prepare_posttrain_adaptation(self):
        """Apply adaptations that must happen after the source checkpoint load."""
        if self.reset_action_boundaries_after_load:
            for module in (
                self.action_projector.layers[0],
                self.action_output_layer.layers[-1],
                self.action_projector_choice[1].layers[-1],
            ):
                Projector._init_weights(module)

        self._inject_vlm_lora()
        if self.stage2:
            self._inject_ae_lora()
            unknown = sorted(
                set(self.stage2_full_trainable_modules) - self.STAGE2_FULL_TRAINABLE_MODULES
            )
            if unknown:
                raise ValueError(f"unsupported Stage 2 full-trainable modules: {unknown}")
            for name in self.stage2_full_trainable_modules:
                getattr(self, name).requires_grad_(True)
            self._validate_stage2_trainable_parameters()
        if torch.cuda.is_available():
            _patch_qwen_vision_conv3d(self.vlm)

    def _validate_stage2_trainable_parameters(self):
        unexpected = []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            is_vlm_lora = name.startswith("vlm.") and ".lora_" in name
            is_ae_lora = name.startswith("dit.") and ".lora_" in name
            is_full_module = any(
                name == prefix or name.startswith(f"{prefix}.")
                for prefix in self.stage2_full_trainable_modules
            )
            if not (is_vlm_lora or is_ae_lora or is_full_module):
                unexpected.append(name)
        if unexpected:
            raise RuntimeError(
                "unexpected trainable Stage 2 parameters: " + ", ".join(unexpected[:30])
            )

    def parameter_statistics(self):
        categories = {
            "total": 0,
            "trainable": 0,
            "vlm_lora": 0,
            "ae_lora": 0,
        }
        for name, parameter in self.named_parameters():
            count = parameter.numel()
            categories["total"] += count
            if parameter.requires_grad:
                categories["trainable"] += count
            if name.startswith("vlm.") and ".lora_" in name:
                categories["vlm_lora"] += count
            if name.startswith("dit.") and ".lora_" in name:
                categories["ae_lora"] += count
        return categories

    @staticmethod
    def _unpad(past_key_values, position_ids, attention_mask, segments):
        if segments is None:
            return past_key_values, position_ids, attention_mask
        keys = torch.stack([layer[0] for layer in past_key_values])
        values = torch.stack([layer[1] for layer in past_key_values])
        lengths = segments[:, 1] - segments[:, 0]
        max_length = int(lengths.max().item())
        layer_num, _, head_num, _, head_dim = keys.shape
        batch_size = len(segments)
        new_keys = keys.new_zeros(layer_num, batch_size, head_num, max_length, head_dim)
        new_values = values.new_zeros(new_keys.shape)
        new_positions = position_ids.new_zeros(3, batch_size, max_length)
        attention_mask = torch.zeros(batch_size, max_length, device=keys.device, dtype=torch.bool)
        for index, (start, end) in enumerate(segments.tolist()):
            length = end - start
            new_keys[:, index, :, :length] = keys[:, 0, :, start:end]
            new_values[:, index, :, :length] = values[:, 0, :, start:end]
            new_positions[:, index, :length] = position_ids[:, 0, start:end]
            attention_mask[index, :length] = True
        return list(zip(new_keys, new_values)), new_positions, attention_mask

    def _repeat(self, x, dim=0):
        if not self.training:
            return x
        return x.repeat_interleave(self.training_repeat, dim=dim)

    def _random_mask_prefix(self, mask, prefix_length, state_length, keep_last=2):
        if prefix_length <= keep_last:
            return mask
        action_start = 1 + state_length
        prefix_end = action_start + prefix_length - keep_last
        suffix_start = action_start + prefix_length
        random_mask = torch.rand(prefix_length - keep_last, device=mask.device) < self.prefix_mask_prob
        # Avoid an in-place update on a dynamic, non-contiguous slice. With
        # CANN 9.0.0 this path can select StridedSlice/StridedSliceAssign and
        # access an invalid DDR address on Ascend 910C. Build the equivalent
        # row/column multiplier and apply it out of place instead.
        column_multiplier = torch.cat(
            (
                torch.ones(action_start, device=mask.device, dtype=mask.dtype),
                (~random_mask).to(mask.dtype),
                torch.ones(
                    mask.shape[-1] - prefix_end,
                    device=mask.device,
                    dtype=mask.dtype,
                ),
            )
        )
        suffix_rows = (
            torch.arange(mask.shape[-2], device=mask.device).unsqueeze(1) >= suffix_start
        )
        multiplier = torch.where(
            suffix_rows,
            column_multiplier.unsqueeze(0),
            torch.ones((1, mask.shape[-1]), device=mask.device, dtype=mask.dtype),
        )
        return mask * multiplier.unsqueeze(0)

    def dit_forward(
        self,
        noisy_action,
        timestep,
        action_mask,
        state_embed,
        position_embeds,
        past_key_values,
        attn_mask,
        prefix_length,
    ):
        timestep = self.t_projector(self.t_embedder(timestep[:, 0, 0] * 1000)).view(-1, 6, 1024)
        noisy_action = self.action_projector(noisy_action * action_mask)
        sink = self.sink.weight[None].repeat(state_embed.shape[0], 1, 1)
        hidden_states = torch.cat([sink, state_embed, noisy_action], dim=1).contiguous()
        hidden_states = self.dit(hidden_states, past_key_values, attn_mask, position_embeds, timestep)
        output = self.action_output_layer(hidden_states[:, -noisy_action.shape[1] :])
        if prefix_length:
            output[:, :prefix_length] = 0.0
        return output

    @torch.no_grad()
    def _generate(self, noise, kwargs):
        sample = noise.clone()
        dt = 1.0 / self.num_steps
        for step in range(self.num_steps):
            timestep = torch.ones(
                (sample.shape[0], 1, 1), device=sample.device, dtype=sample.dtype
            ) * step / self.num_steps
            sample = sample + self.dit_forward(sample, timestep, **kwargs) * dt
        return sample

    def _sample_training_prefix_length(self):
        return random.randint(1, self.async_prefix_max) if self.async_train and random.random() < 0.5 else 0

    @torch.no_grad()
    def generate(self, batch):
        return self.forward(batch, return_loss=False)

    @auto_cast
    def forward(self, batch, return_loss=False):
        segments = batch.pop("action_vlm_condition_segments", None)
        batch.pop("action_segments", None)
        action = batch.pop("action")
        action_mask = batch.pop("action_mask")
        state = batch.pop("state")
        sample_weight = batch.pop("sample_weight", None)
        is_negative = batch.pop("is_negative", None)
        if sample_weight is None:
            sample_weight = torch.ones(action.shape[0], device=action.device, dtype=torch.float32)
        if is_negative is None:
            is_negative = torch.zeros(action.shape[0], device=action.device, dtype=torch.bool)
        if self.training:
            prefix_length = self._sample_training_prefix_length()
        else:
            prefix_length = batch.pop("prefix_length", 0)

        batch.pop("labels", None)
        if self.training:
            actual_lengths = batch.pop("vlm_action_actual_length")
            choice_target = batch.pop("vlm_action_target")
            choice_mask = batch.pop("vlm_action_mask")
            state_embeds = self.state_projector_choice(state.flatten(0, 1))
            use_kto_ref = return_loss and self.kto_weight > 0 and bool(is_negative.any())
            if return_loss and self.kto_weight > 0 and self.kto_strict_reference:
                if not callable(getattr(self.vlm, "disable_adapter", None)):
                    raise RuntimeError("Phase 2.1 requires VLM.disable_adapter() for reference-policy evaluation")
                if not callable(getattr(self.dit, "disable_adapter", None)):
                    raise RuntimeError("Phase 2.1 requires DiT.disable_adapter() for reference-policy evaluation")
            if use_kto_ref:
                with torch.no_grad(), require_disable_adapter(self.vlm, "VLM"):
                    ref_vlm_outputs = self.vlm(
                        **batch, state_embeds=state_embeds, use_cache=True, skip_logits=True
                    )
            vlm_outputs = self.vlm(
                **batch, state_embeds=state_embeds, use_cache=True, skip_logits=True
            )
            action_choice = self.action_projector_choice(
                vlm_outputs.hidden_states[
                    (batch["input_ids"] >= ACTION_START_ID) & (batch["input_ids"] < ACTION_END_ID)
                ]
            )
            score_choice = self.score_projector_choice(
                vlm_outputs.hidden_states[batch["input_ids"] == SCORE_ID]
            )
        else:
            vlm_outputs = self.vlm(**batch, use_cache=True, skip_logits=True)

        past_key_values, position_ids, cache_mask = self._unpad(
            list(vlm_outputs.past_key_values),
            vlm_outputs.position_ids,
            vlm_outputs.attention_mask,
            segments,
        )
        if return_loss and self.kto_weight > 0 and bool(is_negative.any()):
            ref_pkv, _, _ = self._unpad(
                list(ref_vlm_outputs.past_key_values),
                ref_vlm_outputs.position_ids,
                ref_vlm_outputs.attention_mask,
                segments,
            )
        batch_size, action_length, _ = action.shape
        state_length = state.shape[1]
        query_length = 1 + state_length + action_length
        prefix = action[:, :prefix_length]

        dit_position_ids = (
            torch.arange(query_length, device=action.device).view(1, 1, -1).repeat(3, batch_size, 1)
            + position_ids.max(dim=-1).values[..., None]
            + 1
        )
        if action_length > prefix_length:
            dit_position_ids[:, :, -(action_length - prefix_length) :] += 10
        cache_mask = cache_mask[:, None, :].expand(-1, query_length, -1)
        causal_mask = torch.tril(torch.ones(batch_size, query_length, query_length, device=action.device))
        if self.training and prefix_length > 2:
            causal_mask = self._random_mask_prefix(causal_mask, prefix_length, state_length)
        attn_mask = torch.cat([cache_mask, causal_mask], dim=-1)[:, None].bool()

        state_embed = self.state_projector(state)
        dit_position_ids = self._repeat(dit_position_ids, dim=1)
        action = self._repeat(action)
        action_mask = self._repeat(action_mask)
        prefix = self._repeat(prefix)
        state_embed = self._repeat(state_embed)
        attn_mask = self._repeat(attn_mask)
        position_embeds = self.rotary_emb(action, dit_position_ids)

        noise = torch.randn_like(action)
        kwargs = dict(
            action_mask=action_mask,
            state_embed=state_embed,
            position_embeds=position_embeds,
            past_key_values=past_key_values,
            attn_mask=attn_mask,
            prefix_length=prefix_length,
        )
        if self.training:
            timestep = ((1 - self.beta.sample((action.shape[0],)).to(action.device)) * 0.999).to(action.dtype)
            timestep = timestep[:, None, None]
            noisy_action = (1 - timestep) * noise + timestep * action
            target = action - noise
            pred = self.dit_forward(
                torch.cat([prefix, noisy_action[:, prefix_length:]], dim=1), timestep, **kwargs
            )[:, prefix_length:]
            target = target[:, prefix_length:]
            if prefix_length:
                prefix_pred = self._generate(torch.cat([prefix, noise[:, prefix_length:]], dim=1), kwargs)
                weight = (prefix_pred[:, prefix_length:] - action[:, prefix_length:]).abs()
            else:
                weight = torch.ones_like(pred)
            action_mask = action_mask[:, prefix_length:]
        else:
            return self._generate(torch.cat([prefix, noise[:, prefix_length:]], dim=1), kwargs)

        if not return_loss:
            return pred

        sample_weight_rep = self._repeat(sample_weight)
        is_neg_rep = self._repeat(is_negative)
        pos_rep = ~is_neg_rep
        pos_orig = ~is_negative
        loss_mse, loss_freq = self.compute_flow_loss(
            pred, target, action_mask, weight, sample_weight=sample_weight_rep, active_mask=pos_rep
        )
        loss_choice, loss_score = self.compute_choice_loss(
            action_choice, score_choice, choice_target, choice_mask, actual_lengths,
            sample_weight=sample_weight, active_mask=pos_orig,
        )
        if not bool(pos_orig.any()):
            loss_choice = loss_choice + 0.0 * (action_choice.sum() + score_choice.sum())

        stepflag_weight_denominator = pred.new_zeros((), dtype=torch.float32)
        if self.kto_weight > 0 and self.stepflag_weight > 0:
            if self.stepflag_dim < action_mask.shape[-1]:
                step_mask = action_mask[..., self.stepflag_dim].bool() & is_neg_rep[:, None]
                valid_step_samples = step_mask.any(dim=1)
                if bool(valid_step_samples.any()):
                    step_error = (
                        pred[..., self.stepflag_dim].float()
                        - target[..., self.stepflag_dim].float()
                    ).pow(2)
                    step_count = step_mask.float().sum(dim=1).clamp_min(1.0)
                    per_sample_step = (
                        step_error * step_mask.float()
                    ).sum(dim=1) / step_count
                    step_weights = sample_weight_rep.float()[valid_step_samples]
                    local_step_numerator = (
                        per_sample_step[valid_step_samples] * step_weights
                    ).sum()
                    local_step_denominator = step_weights.sum()
                else:
                    local_step_numerator = pred.sum() * 0.0
                    local_step_denominator = pred.new_zeros((), dtype=torch.float32)
            else:
                local_step_numerator = pred.sum() * 0.0
                local_step_denominator = pred.new_zeros((), dtype=torch.float32)
            loss_stepflag, stepflag_weight_denominator = distributed_weighted_mean(
                local_step_numerator, local_step_denominator, pred
            )
        else:
            loss_stepflag = pred.sum() * 0.0

        kto_weight_denominator = pred.new_zeros((), dtype=torch.float32)
        if self.kto_weight > 0:
            if bool(is_neg_rep.any()):
                ref_kwargs = dict(kwargs, past_key_values=ref_pkv)
                with torch.no_grad(), require_disable_adapter(self.dit, "DiT"):
                    ref_pred = self.dit_forward(
                        torch.cat([prefix, noisy_action[:, prefix_length:]], dim=1), timestep, **ref_kwargs
                    )[:, prefix_length:]

                neg_pred = pred[is_neg_rep].float()
                neg_target = target[is_neg_rep].float()
                neg_ref = ref_pred[is_neg_rep].float()
                m_neg = action_mask[is_neg_rep].bool().clone()
                for dim in self.kto_excluded_dims:
                    if dim < m_neg.shape[-1]:
                        m_neg[..., dim] = False
                valid_neg = m_neg.any(dim=(1, 2))
                if bool(valid_neg.any()):
                    m_valid = m_neg[valid_neg].float()
                    denom = m_valid.sum(dim=(1, 2)).clamp_min(1.0)
                    mse_theta = (
                        ((neg_pred[valid_neg] - neg_target[valid_neg]).pow(2) * m_valid)
                        .sum(dim=(1, 2)) / denom
                    )
                    mse_ref = (
                        ((neg_ref[valid_neg] - neg_target[valid_neg]).pow(2) * m_valid)
                        .sum(dim=(1, 2)) / denom
                    )
                    w_neg = sample_weight_rep[is_neg_rep].float()[valid_neg]
                    local_kto_numerator = (
                        torch.sigmoid(-self.kto_beta * (mse_theta - mse_ref)) * w_neg
                    ).sum()
                    local_kto_denominator = w_neg.sum()
                else:
                    local_kto_numerator = pred.sum() * 0.0
                    local_kto_denominator = pred.new_zeros((), dtype=torch.float32)
            else:
                local_kto_numerator = pred.sum() * 0.0
                local_kto_denominator = pred.new_zeros((), dtype=torch.float32)

            # Every rank calls this collective, including ranks with no local
            # negative sample. DDP then averages the world-size-scaled local
            # numerators into the true global weighted mean.
            loss_kto, kto_weight_denominator = distributed_weighted_mean(
                local_kto_numerator, local_kto_denominator, pred
            )
        else:
            loss_kto = pred.sum() * 0.0
        loss = (
            0.5 * loss_mse
            + self.freq_coefficient * loss_freq
            + 0.5 * loss_choice
            + 0.5 * loss_score
            + self.stepflag_weight * loss_stepflag
            + self.kto_weight * loss_kto
        )
        return {
            "loss": loss,
            "loss_mse": loss_mse,
            "loss_freq": loss_freq,
            "loss_l1": loss_choice,
            "loss_score": loss_score,
            "loss_stepflag": loss_stepflag,
            "loss_stepflag_weighted": self.stepflag_weight * loss_stepflag,
            "loss_kto": loss_kto,
            "loss_kto_weighted": self.kto_weight * loss_kto,
            "stepflag_weight_denominator": stepflag_weight_denominator,
            "kto_weight_denominator": kto_weight_denominator,
        }

    def compute_flow_loss(self, pred, target, action_mask, weight, sample_weight=None, active_mask=None):
        pred, target, weight = pred.float(), target.float(), weight.float()
        if active_mask is not None:
            pred = pred[active_mask]
            target = target[active_mask]
            action_mask = action_mask[active_mask]
            weight = weight[active_mask]
            if sample_weight is not None:
                sample_weight = sample_weight[active_mask]
        action_mask = action_mask.bool()
        zero = pred.sum() * 0.0
        local_zero_den = torch.zeros((), device=pred.device, dtype=torch.float32)
        sw = (
            sample_weight.float()
            if sample_weight is not None
            else torch.ones(pred.shape[0], device=pred.device, dtype=torch.float32)
        )

        if pred.shape[0] > 0 and bool(action_mask.any()):
            with torch.no_grad():
                weight = weight.clone()
                weight[action_mask] /= weight[action_mask].mean()
                weight.clamp_(0.5, 5.0)
            elem = F.mse_loss(pred, target, reduction="none") * weight * action_mask.float()
            mask_count = action_mask.float().sum(dim=(1, 2))
            valid_samples = mask_count > 0
            per_sample = elem.sum(dim=(1, 2)) / mask_count.clamp_min(1.0)
            local_mse_numerator = (per_sample[valid_samples] * sw[valid_samples]).sum()
            local_mse_denominator = sw[valid_samples].sum()
        else:
            local_mse_numerator = zero
            local_mse_denominator = local_zero_den
        loss_mse, _ = distributed_weighted_mean(
            local_mse_numerator, local_mse_denominator, pred
        )

        # Frequency loss is reduced over the same global positive population.
        if pred.shape[0] == 0 or not bool(action_mask.any()):
            local_freq_numerator = zero
            local_freq_denominator = local_zero_den
        else:
            if pred.device.type == "npu":
                residual = (pred - target).to(self.model_dtype)
                sequence_length = residual.shape[1]
                time = torch.arange(sequence_length, device=residual.device, dtype=residual.dtype)
                frequency = torch.arange(
                    sequence_length // 2 + 1,
                    device=residual.device,
                    dtype=residual.dtype,
                )
                angular_scale = residual.new_tensor(2.0 * math.pi / sequence_length)
                angle = angular_scale * time[:, None] * frequency[None, :]
                expanded = residual[:, :, None, :]
                real = (expanded * torch.cos(angle)[None, :, :, None]).sum(dim=1)
                imag = -(expanded * torch.sin(angle)[None, :, :, None]).sum(dim=1)
                freq = torch.sqrt(real.float().square() + imag.float().square() + 1e-12)
            else:
                freq = (torch.fft.rfft(pred, dim=1) - torch.fft.rfft(target, dim=1)).abs()

            valid_batch = action_mask[:, -1].any(dim=1)
            if not bool(valid_batch.any()):
                local_freq_numerator = zero
                local_freq_denominator = local_zero_den
            else:
                freq_mask = action_mask[valid_batch, : freq.shape[1]].clone()
                dims = [dim for dim in self.freq_excluded_dims if dim < freq_mask.shape[-1]]
                if dims:
                    freq_mask[:, :, dims] = False
                if self.action_layout == "piper_left_joint":
                    valid_count = action_mask.sum(dim=(1, 2)).clamp_min(1)
                    freq_weight = (weight * action_mask).sum(dim=(1, 2)) / valid_count
                else:
                    freq_weight = weight.mean(dim=(1, 2))
                freq_weight = freq_weight.view(-1, 1, 1)
                weighted_freq = (freq * freq_weight)[valid_batch]
                valid_freq_samples = freq_mask.any(dim=(1, 2))
                if bool(valid_freq_samples.any()):
                    per_sample_freq = (
                        (weighted_freq * freq_mask.float()).sum(dim=(1, 2))
                        / freq_mask.float().sum(dim=(1, 2)).clamp_min(1.0)
                    )
                    sample_weights_freq = sw[valid_batch]
                    local_freq_numerator = (
                        per_sample_freq[valid_freq_samples]
                        * sample_weights_freq[valid_freq_samples]
                    ).sum()
                    local_freq_denominator = sample_weights_freq[valid_freq_samples].sum()
                else:
                    local_freq_numerator = zero
                    local_freq_denominator = local_zero_den

        loss_freq, _ = distributed_weighted_mean(
            local_freq_numerator, local_freq_denominator, pred
        )
        return loss_mse, loss_freq

    def compute_choice_loss(self, action_pred, score_pred, target, mask, actual_lengths, sample_weight=None, active_mask=None):
        lengths = [int(length) for length in actual_lengths.detach().cpu().tolist()]
        if sum(lengths) != action_pred.shape[0] or len(lengths) != score_pred.shape[0]:
            raise ValueError("Choice token counts do not match targets")
        action_losses, score_losses, weights = [], [], []
        start = 0
        for sample_index, length in enumerate(lengths):
            end = start + length
            if active_mask is not None and not bool(active_mask[sample_index]):
                start = end
                continue
            predictions = action_pred[start:end].reshape(length, self.n_choices, -1).transpose(0, 1)
            sample_target = target[start:end].unsqueeze(0).repeat(self.n_choices, 1, 1)
            sample_mask = mask[start:end].bool().unsqueeze(0).repeat(self.n_choices, 1, 1)
            if not sample_mask.any():
                raise ValueError(f"Choice target {sample_index} has no valid action values")
            absolute_error = F.l1_loss(predictions, sample_target, reduction="none")
            choice_error = absolute_error[sample_mask].reshape(self.n_choices, -1).mean(dim=-1)
            choice_index = choice_error.argmin()
            w_i = float(sample_weight[sample_index].item()) if sample_weight is not None else 1.0
            action_losses.append(choice_error[choice_index] * w_i)
            score_losses.append(((score_pred[sample_index] - choice_error.detach()) ** 2).mean() * w_i)
            weights.append(w_i)
            start = end

        zero = action_pred.sum() * 0.0 + score_pred.sum() * 0.0
        if action_losses:
            local_action_numerator = torch.stack(action_losses).sum()
            local_score_numerator = torch.stack(score_losses).sum()
            local_denominator = torch.tensor(
                sum(weights), device=action_pred.device, dtype=torch.float32
            )
        else:
            local_action_numerator = zero
            local_score_numerator = zero
            local_denominator = torch.zeros(
                (), device=action_pred.device, dtype=torch.float32
            )

        loss_action, _ = distributed_weighted_mean(
            local_action_numerator, local_denominator, action_pred
        )
        loss_score, _ = distributed_weighted_mean(
            local_score_numerator, local_denominator, score_pred
        )
        return loss_action, loss_score

