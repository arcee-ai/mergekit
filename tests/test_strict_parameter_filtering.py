import pytest
import torch

from mergekit.config import MergeConfiguration
from mergekit.io import LazyTensorLoader
from mergekit.merge import MergeOptions, run_merge
from tests.common import make_picollama


def test_strict_parameter_filtering_linear_copies_unmatched_from_base(tmp_path):
    torch.manual_seed(10)
    model_a = make_picollama(tmp_path / "model_a")
    torch.manual_seed(20)
    model_b = make_picollama(tmp_path / "model_b")
    out_dir = tmp_path / "merged"

    cfg = MergeConfiguration(
        merge_method="linear",
        base_model=model_a,
        strict_parameter_filtering=True,
        models=[
            {
                "model": model_a,
                "parameters": {"weight": [{"filter": "self_attn", "value": 0.5}]},
            },
            {
                "model": model_b,
                "parameters": {"weight": [{"filter": "self_attn", "value": 0.5}]},
            },
        ],
        dtype="float32",
    )
    run_merge(cfg, str(out_dir), MergeOptions(quiet=True))

    base_loader = LazyTensorLoader.from_disk(model_a)
    other_loader = LazyTensorLoader.from_disk(model_b)
    merged_loader = LazyTensorLoader.from_disk(str(out_dir))

    for name in merged_loader.index.tensor_paths:
        merged_t = merged_loader.get_tensor(name)
        base_t = base_loader.get_tensor(name)
        other_t = other_loader.get_tensor(name)
        if "self_attn" in name:
            torch.testing.assert_close(merged_t, (base_t + other_t) / 2)
        else:
            assert torch.equal(merged_t, base_t)


def test_strict_parameter_filtering_slerp_ignores_unfiltered_fallback(tmp_path):
    torch.manual_seed(10)
    model_a = make_picollama(tmp_path / "model_a")
    torch.manual_seed(20)
    model_b = make_picollama(tmp_path / "model_b")
    out_dir = tmp_path / "merged"

    cfg = MergeConfiguration(
        merge_method="slerp",
        base_model=model_a,
        strict_parameter_filtering=True,
        models=[{"model": model_a}, {"model": model_b}],
        parameters={
            "t": [
                {"filter": "self_attn", "value": 0.5},
                {"value": 0.5},
            ]
        },
        dtype="float32",
    )
    run_merge(cfg, str(out_dir), MergeOptions(quiet=True))

    base_loader = LazyTensorLoader.from_disk(model_a)
    merged_loader = LazyTensorLoader.from_disk(str(out_dir))

    for name in merged_loader.index.tensor_paths:
        merged_t = merged_loader.get_tensor(name)
        base_t = base_loader.get_tensor(name)
        if "self_attn" in name:
            assert not torch.equal(merged_t, base_t)
        else:
            assert torch.equal(merged_t, base_t)


def test_default_non_strict_filtering_merges_unmatched(tmp_path):
    torch.manual_seed(10)
    model_a = make_picollama(tmp_path / "model_a")
    torch.manual_seed(20)
    model_b = make_picollama(tmp_path / "model_b")
    out_dir = tmp_path / "merged"

    cfg = MergeConfiguration(
        merge_method="linear",
        base_model=model_a,
        models=[
            {
                "model": model_a,
                "parameters": {
                    "weight": [{"filter": "self_attn", "value": 0.5}, {"value": 0.5}]
                },
            },
            {
                "model": model_b,
                "parameters": {
                    "weight": [{"filter": "self_attn", "value": 0.5}, {"value": 0.5}]
                },
            },
        ],
        dtype="float32",
    )
    run_merge(cfg, str(out_dir), MergeOptions(quiet=True))

    base_loader = LazyTensorLoader.from_disk(model_a)
    other_loader = LazyTensorLoader.from_disk(model_b)
    merged_loader = LazyTensorLoader.from_disk(str(out_dir))

    mlp_name = "model.layers.0.mlp.gate_proj.weight"
    torch.testing.assert_close(
        merged_loader.get_tensor(mlp_name),
        (base_loader.get_tensor(mlp_name) + other_loader.get_tensor(mlp_name)) / 2,
    )


def test_strict_parameter_filtering_requires_base_model(tmp_path):
    model_a = make_picollama(tmp_path / "model_a")
    model_b = make_picollama(tmp_path / "model_b")

    cfg = MergeConfiguration(
        merge_method="linear",
        strict_parameter_filtering=True,
        models=[
            {"model": model_a, "parameters": {"weight": 0.5}},
            {"model": model_b, "parameters": {"weight": 0.5}},
        ],
    )
    with pytest.raises(RuntimeError, match="strict_parameter_filtering requires"):
        run_merge(cfg, str(tmp_path / "merged"), MergeOptions(quiet=True))
