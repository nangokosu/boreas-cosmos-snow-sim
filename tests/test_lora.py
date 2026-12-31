"""Acceptance tests for the plain-torch LoRA wrapper."""
import pytest
import torch
from torch import nn

from boreas_cosmos_diffusion.lora import attach_lora, load_adapter, merge_lora, prepare_stage2_model, save_adapter

RANK = 4
ALPHA = 8.0
DROPOUT = 0.0
TARGET_PATTERNS = [
    r"vlm\.model\.language_model\.layers\.\d+\.self_attn\.[qkvo]_proj",
    r"expert\.expert\.layers\.\d+\.mlp",
]
FEATURES = 16
SEED = 0


class Block(nn.Module):
    """Holds named linears mimicking the Alpamayo module paths."""

    def __init__(self):
        super().__init__()
        self.self_attn = nn.ModuleDict({name: nn.Linear(FEATURES, FEATURES) for name in ("q_proj", "k_proj", "v_proj", "o_proj")})
        self.mlp = nn.Linear(FEATURES, FEATURES)

    def forward(self, features):
        return self.mlp(self.self_attn["q_proj"](features) + self.self_attn["o_proj"](features))


def build_model():
    torch.manual_seed(SEED)
    model = nn.Module()
    model.vlm = nn.Module()
    model.vlm.model = nn.Module()
    model.vlm.model.language_model = nn.Module()
    model.vlm.model.language_model.layers = nn.ModuleList([Block()])
    model.expert = nn.Module()
    model.expert.expert = nn.Module()
    model.expert.expert.layers = nn.ModuleList([Block()])
    model.forward = lambda features: model.expert.expert.layers[0](model.vlm.model.language_model.layers[0](features))
    return model


def test_only_lora_params_trainable(tmp_path):
    model = build_model()
    names = attach_lora(model, TARGET_PATTERNS, RANK, ALPHA, DROPOUT)
    # 4 attention projections in the VLM layer plus the expert mlp
    assert names == sorted(names) and len(names) == 5
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    with pytest.raises(ValueError):
        save_adapter(build_model(), tmp_path, {})
    with pytest.raises(ValueError):
        attach_lora(build_model(), [r"does\.not\.exist"], RANK, ALPHA, DROPOUT)


def test_second_attach_raises_instead_of_nesting():
    model = build_model()
    attach_lora(model, [r".*proj.*"], RANK, ALPHA, DROPOUT)
    with pytest.raises(ValueError, match="already has LoRA"):
        attach_lora(model, [r".*proj.*"], RANK, ALPHA, DROPOUT)


def test_output_unchanged_right_after_attach():
    model = build_model()
    features = torch.randn(3, FEATURES)
    base_output = model.forward(features)
    attach_lora(model, TARGET_PATTERNS, RANK, ALPHA, DROPOUT)
    assert torch.equal(model.forward(features), base_output)

    # LoRA params and output follow the base dtype when the model is cast before attach.
    bf16_model = build_model().to(torch.bfloat16)
    attach_lora(bf16_model, TARGET_PATTERNS, RANK, ALPHA, DROPOUT)
    lora_dtypes = {param.dtype for name, param in bf16_model.named_parameters() if "lora_" in name}
    assert lora_dtypes == {torch.bfloat16}
    assert bf16_model.forward(features.to(torch.bfloat16)).dtype == torch.bfloat16


def test_save_load_roundtrip(tmp_path):
    features = torch.randn(3, FEATURES)
    source = build_model()
    attach_lora(source, TARGET_PATTERNS, RANK, ALPHA, DROPOUT)
    torch.manual_seed(SEED + 1)
    with torch.no_grad():
        for param in source.parameters():
            if param.requires_grad:
                param.add_(torch.randn_like(param))
    expected = source.forward(features)
    stale_file = tmp_path / "adapter.pt"
    stale_file.write_bytes(b"stale")
    save_adapter(source, tmp_path, {"step": 7})
    assert not stale_file.exists()  # save removes the other format's file

    target = build_model()
    attach_lora(target, TARGET_PATTERNS, RANK, ALPHA, DROPOUT)
    assert not torch.allclose(target.forward(features), expected)
    assert load_adapter(target, tmp_path)["step"] == 7
    assert torch.equal(target.forward(features), expected)

    mismatched = build_model()
    attach_lora(mismatched, TARGET_PATTERNS, RANK + 1, ALPHA, DROPOUT)
    with pytest.raises(ValueError):
        load_adapter(mismatched, tmp_path)

    other_patterns = build_model()
    attach_lora(other_patterns, [*TARGET_PATTERNS, r"vlm\.model\.language_model\.layers\.\d+\.self_attn\.k_proj"], RANK, ALPHA, DROPOUT)
    with pytest.raises(ValueError):
        load_adapter(other_patterns, tmp_path)


STAGE2_RANK = 2
STAGE2_ALPHA = 4.0
STAGE1_PATTERNS = [r".*proj"]


def stage2_config():
    return {"lora_target_patterns": TARGET_PATTERNS, "lora_rank": STAGE2_RANK, "lora_alpha": STAGE2_ALPHA, "lora_dropout": DROPOUT}


def saved_stage1(tmp_path):
    """Stage-1 adapter with non-zero B; returns (adapter dir, model with LoRA attached, base weights by name)."""
    model = build_model()
    base_weights = {name: param.detach().clone() for name, param in model.named_parameters()}
    attach_lora(model, STAGE1_PATTERNS, RANK, ALPHA, DROPOUT)
    generator = torch.Generator().manual_seed(SEED + 1)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("lora_B"):
                param.copy_(torch.randn(param.shape, generator=generator))
    return save_adapter(model, tmp_path / "stage1", {}), model, base_weights


def test_stage2_only_fresh_lora_trainable(tmp_path):
    adapter_dir, _, _ = saved_stage1(tmp_path)
    model = build_model()
    prepare_stage2_model(model, adapter_dir, stage2_config())
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    assert trainable and all(name.endswith(("lora_A", "lora_B")) for name in trainable)
    # fresh patterns wrap 4 VLM attention projections plus the expert mlp
    assert sum(type(module).__name__ == "LoRALinear" for module in model.modules()) == 5
    assert model.lora_target_patterns == TARGET_PATTERNS


def test_merge_equals_base_plus_delta_and_preserves_output(tmp_path):
    adapter_dir, stage1_model, base_weights = saved_stage1(tmp_path)
    features = torch.randn(3, FEATURES, generator=torch.Generator().manual_seed(SEED + 2))
    stage1_output = stage1_model(features)
    stage1_state = {key: value.clone() for key, value in stage1_model.state_dict().items()}
    merged_names = merge_lora(stage1_model)
    assert len(merged_names) == 8 and not hasattr(stage1_model, "lora_target_patterns")
    assert all(not param.requires_grad for param in stage1_model.parameters())
    for name in merged_names:
        delta = (ALPHA / RANK) * stage1_state[f"{name}.lora_B"] @ stage1_state[f"{name}.lora_A"]
        assert torch.allclose(stage1_model.get_submodule(name).weight, base_weights[f"{name}.weight"] + delta, atol=1e-6)
    assert torch.allclose(stage1_model(features), stage1_output, atol=1e-5)
    # Fresh model through prepare_stage2_model: fresh B = 0, so output equals the stage-1 output.
    stage2_model = build_model()
    prepare_stage2_model(stage2_model, adapter_dir, stage2_config())
    assert torch.allclose(stage2_model(features), stage1_output, atol=1e-5)


def test_stage2_adapter_roundtrip(tmp_path):
    adapter_dir, _, _ = saved_stage1(tmp_path)
    model = build_model()
    prepare_stage2_model(model, adapter_dir, stage2_config())
    generator = torch.Generator().manual_seed(SEED + 3)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("lora_B"):
                param.copy_(torch.randn(param.shape, generator=generator))
    features = torch.randn(3, FEATURES, generator=torch.Generator().manual_seed(SEED + 4))
    expected = model(features)
    fresh_dir = save_adapter(model, tmp_path / "stage2", {})
    reloaded = build_model()
    prepare_stage2_model(reloaded, adapter_dir, stage2_config())
    load_adapter(reloaded, fresh_dir)
    assert torch.allclose(reloaded(features), expected)
