import pytest
import torch

from mergekit.io import LazyTensorLoader
from mergekit.moe.config import Expert, MoEMergeConfig
from mergekit.moe.deepseek import DeepseekMoE
from mergekit.moe.qwen import QwenMoE
from mergekit.options import MergeOptions
from tests.common import make_picollama


@pytest.mark.parametrize(
    "arch, shared_name",
    [(QwenMoE(), "shared_expert"), (DeepseekMoE(), "shared_experts")],
    ids=["qwen", "deepseek"],
)
def test_shared_expert_can_be_a_separate_model(tmp_path, arch, shared_name):
    """The shared expert's weights are read from its own source model, even if
    that model is neither the base model nor one of the routed experts."""
    base, expert_a, expert_b, shared = (
        make_picollama(tmp_path / name) for name in ("base", "a", "b", "shared")
    )
    config = MoEMergeConfig(
        base_model=base,
        experts=[Expert(source_model=expert_a), Expert(source_model=expert_b)],
        shared_experts=[Expert(source_model=shared)],
        gate_mode="random",
    )
    out_path = str(tmp_path / "out")
    arch.write_model(
        out_path,
        config,
        MergeOptions(),
        router_weights=[torch.zeros(2, 32)] * 2,
        shared_router_weights=[torch.zeros(1, 32)] * 2,
    )

    result = LazyTensorLoader.from_disk(out_path)
    source = LazyTensorLoader.from_disk(shared)
    for layer in range(2):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"model.layers.{layer}.mlp"
            torch.testing.assert_close(
                result.get_tensor(f"{prefix}.{shared_name}.{proj}.weight"),
                source.get_tensor(f"{prefix}.{proj}.weight"),
            )
