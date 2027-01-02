import pytest
import torch
from safetensors.torch import load_file, save_file

from mergekit.architecture import WeightInfo, get_architecture_info
from mergekit.common import ModelReference
from mergekit.config import ConfigReader, MergeConfiguration
from mergekit.io import LazyTensorLoader
from mergekit.merge import MergeOptions, run_merge
from mergekit.plan import MergePlanner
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


def test_strict_parameter_filtering_slices_uses_source_layer_index(tmp_path):
    torch.manual_seed(10)
    model_a = make_picollama(tmp_path / "model_a")
    torch.manual_seed(20)
    model_b = make_picollama(tmp_path / "model_b")
    torch.manual_seed(30)
    model_c = make_picollama(tmp_path / "model_c")
    out_dir = tmp_path / "merged"

    cfg = MergeConfiguration(
        merge_method="linear",
        base_model=model_a,
        strict_parameter_filtering=True,
        slices=[
            {
                "sources": [
                    {
                        "model": model_b,
                        "layer_range": [1, 2],
                        "parameters": {
                            "weight": [{"filter": "self_attn", "value": 0.5}]
                        },
                    },
                    {
                        "model": model_c,
                        "layer_range": [1, 2],
                        "parameters": {
                            "weight": [{"filter": "self_attn", "value": 0.5}]
                        },
                    },
                ]
            }
        ],
        dtype="float32",
    )
    run_merge(cfg, str(out_dir), MergeOptions(quiet=True))

    base_loader = LazyTensorLoader.from_disk(model_a)
    merged_loader = LazyTensorLoader.from_disk(str(out_dir))
    # Output layer 0 is assembled from source layer 1, so unmatched MLP should match base layer 1.
    assert torch.equal(
        merged_loader.get_tensor("model.layers.0.mlp.gate_proj.weight"),
        base_loader.get_tensor("model.layers.1.mlp.gate_proj.weight"),
    )


def test_strict_parameter_filtering_skips_optional_missing_in_base(tmp_path):
    model_a = make_picollama(tmp_path / "model_a")
    model_b = make_picollama(tmp_path / "model_b")
    b_weights = load_file(str(tmp_path / "model_b" / "model.safetensors"))
    b_weights["optional.extra.weight"] = torch.ones(4, 4)
    save_file(b_weights, str(tmp_path / "model_b" / "model.safetensors"))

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
    )
    opts = MergeOptions(quiet=True)
    arch_info = get_architecture_info(cfg, opts)
    planner = MergePlanner(cfg, arch_info, opts, out_model_config=None)
    planner.normalize_config()

    opt_weight = WeightInfo(name="optional.extra.weight", optional=True)
    models = [ModelReference.parse(model_a), ModelReference.parse(model_b)]
    cfg_reader = ConfigReader(config=cfg, t=0)
    planner.plan_tensor(opt_weight, [opt_weight, opt_weight], models, cfg_reader)

    assert planner._tensors == []
