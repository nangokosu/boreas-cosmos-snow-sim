"""Acceptance tests for train_loop helpers (tiny CPU model, no recipe)."""
import torch
from torch import nn

from boreas_cosmos_diffusion.lora import attach_lora, lora_state_dict
from boreas_cosmos_diffusion.train_loop import (
    build_param_groups, find_latest_checkpoint, restore_checkpoint, save_checkpoint, shuffled_indices,
)

TINY_FEATURES = 4
TINY_RANK = 2
TINY_ALPHA = 2.0
TINY_BASE_LR = 0.1
TINY_SEED = 7
TOTAL_STEPS = 4
SPLIT_STEP = 2


class TinyModel(nn.Module):
    """Two named branches so lr prefixes can differ."""

    def __init__(self):
        super().__init__()
        self.expert = nn.Linear(TINY_FEATURES, TINY_FEATURES)
        self.vlm = nn.Linear(TINY_FEATURES, TINY_FEATURES)

    def forward(self, inputs):
        return self.vlm(self.expert(inputs))


def make_model():
    torch.manual_seed(TINY_SEED)
    model = TinyModel()
    attach_lora(model, [r"expert", r"vlm"], TINY_RANK, TINY_ALPHA, 0.0)
    return model


def make_optimizer(model):
    return torch.optim.AdamW(build_param_groups(model, TINY_BASE_LR, {"expert": 4.0, "expert.base": 9.0}, 0.01))


def run_steps(model, optimizer, first_step, last_step):
    """Deterministic steps: batch for step n comes from a generator seeded with n."""
    for step in range(first_step, last_step):
        generator = torch.Generator().manual_seed(step)
        batch = torch.randn(3, TINY_FEATURES, generator=generator)
        optimizer.zero_grad()
        (model(batch).pow(2).mean() + 0.01 * torch.randn(())).backward()  # global-RNG draw exercises RNG restore
        optimizer.step()


def test_param_groups_longest_prefix_and_trainable_only():
    model = make_model()
    groups = build_param_groups(model, TINY_BASE_LR, {"expert": 4.0, "expert.base": 9.0}, 0.01)
    grouped = {id(param): group["lr"] for group in groups for param in group["params"]}
    trainable = {id(param) for param in model.parameters() if param.requires_grad}
    assert set(grouped) == trainable and len(trainable) == 4  # only lora_A / lora_B of both layers
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert grouped[id(param)] == TINY_BASE_LR * (4.0 if name.startswith("expert") else 1.0)


def test_resume_matches_uninterrupted_run(tmp_path):
    reference = make_model()
    reference_optimizer = make_optimizer(reference)
    run_steps(reference, reference_optimizer, 0, TOTAL_STEPS)

    first = make_model()
    first_optimizer = make_optimizer(first)
    run_steps(first, first_optimizer, 0, SPLIT_STEP)
    save_checkpoint(tmp_path, SPLIT_STEP, first, first_optimizer, SPLIT_STEP * 3, {})
    latest = find_latest_checkpoint(tmp_path)
    assert latest.name == f"checkpoint-{SPLIT_STEP}"

    resumed = make_model()
    resumed_optimizer = make_optimizer(resumed)
    state = restore_checkpoint(latest, resumed, resumed_optimizer)
    assert state["step"] == SPLIT_STEP and state["data_position"] == SPLIT_STEP * 3
    run_steps(resumed, resumed_optimizer, state["step"], TOTAL_STEPS)
    expected, actual = lora_state_dict(reference), lora_state_dict(resumed)
    assert all(torch.equal(expected[key], actual[key]) for key in expected)


def test_find_latest_ignores_incomplete(tmp_path):
    assert find_latest_checkpoint(tmp_path) is None
    (tmp_path / "checkpoint-3").mkdir()
    (tmp_path / ".checkpoint-9.tmp").mkdir()
    (tmp_path / "checkpoint-10.tmp").mkdir()
    assert find_latest_checkpoint(tmp_path).name == "checkpoint-3"


def test_shuffled_indices_resume_position():
    full = list(shuffled_indices(5, TINY_SEED, 0, 12))
    assert list(shuffled_indices(5, TINY_SEED, 7, 5)) == full[7:]
    assert sorted(full[:5]) == [0, 1, 2, 3, 4]
