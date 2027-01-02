from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from mergekit.config import MergeConfiguration
from mergekit.io import LazyTensorLoader
from mergekit.merge import MergeOptions, run_merge
from mergekit.plan import _is_weight_tying_enabled


def _make_tiny_gemma3_text(
    path,
    *,
    tie_word_embeddings: bool = True,
    include_lm_head: bool = False,
    untied_lm_head: bool = False,
    seed: int = 0,
):
    torch.manual_seed(seed)
    cfg = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_hidden_layers=2,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Gemma3ForCausalLM(cfg)
    model.save_pretrained(path, safe_serialization=True)

    state_dict = dict(model.state_dict())
    if include_lm_head:
        if untied_lm_head:
            state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"] + 1.0
        else:
            state_dict["lm_head.weight"] = state_dict[
                "model.embed_tokens.weight"
            ].clone()
    else:
        state_dict.pop("lm_head.weight", None)

    save_file(state_dict, str(path / "model.safetensors"))
    return str(path)


def test_mixed_tied_lm_head_is_not_duplicated(tmp_path):
    model_a = _make_tiny_gemma3_text(
        tmp_path / "model_a",
        tie_word_embeddings=True,
        include_lm_head=False,
        seed=1,
    )
    model_b = _make_tiny_gemma3_text(
        tmp_path / "model_b",
        tie_word_embeddings=True,
        include_lm_head=True,
        untied_lm_head=False,
        seed=2,
    )
    out_dir = tmp_path / "merged"

    cfg = MergeConfiguration(
        merge_method="slerp",
        base_model=model_a,
        models=[{"model": model_a}, {"model": model_b}],
        parameters={"t": 0.5},
        dtype="float32",
    )
    run_merge(cfg, str(out_dir), MergeOptions(quiet=True))

    loader = LazyTensorLoader.from_disk(str(out_dir))
    assert "model.embed_tokens.weight" in loader.index.tensor_paths
    assert "lm_head.weight" not in loader.index.tensor_paths


def test_mixed_untied_lm_head_is_preserved(tmp_path):
    model_a = _make_tiny_gemma3_text(
        tmp_path / "model_a",
        tie_word_embeddings=True,
        include_lm_head=False,
        seed=1,
    )
    model_b = _make_tiny_gemma3_text(
        tmp_path / "model_b",
        tie_word_embeddings=True,
        include_lm_head=True,
        untied_lm_head=True,
        seed=2,
    )
    out_dir = tmp_path / "merged"

    cfg = MergeConfiguration(
        merge_method="linear",
        models=[
            {"model": model_a, "parameters": {"weight": 0.5}},
            {"model": model_b, "parameters": {"weight": 0.5}},
        ],
        dtype="float32",
    )
    run_merge(cfg, str(out_dir), MergeOptions(quiet=True))

    loader = LazyTensorLoader.from_disk(str(out_dir))
    assert "model.embed_tokens.weight" in loader.index.tensor_paths
    assert "lm_head.weight" in loader.index.tensor_paths
    assert not torch.equal(
        loader.get_tensor("lm_head.weight"),
        loader.get_tensor("model.embed_tokens.weight"),
    )


def test_untied_config_always_saves_lm_head(tmp_path):
    model_a = _make_tiny_gemma3_text(
        tmp_path / "model_a",
        tie_word_embeddings=False,
        include_lm_head=True,
        untied_lm_head=False,
        seed=1,
    )
    model_b = _make_tiny_gemma3_text(
        tmp_path / "model_b",
        tie_word_embeddings=False,
        include_lm_head=True,
        untied_lm_head=False,
        seed=2,
    )
    out_dir = tmp_path / "merged"

    cfg = MergeConfiguration(
        merge_method="linear",
        models=[
            {"model": model_a, "parameters": {"weight": 0.5}},
            {"model": model_b, "parameters": {"weight": 0.5}},
        ],
        dtype="float32",
    )
    run_merge(cfg, str(out_dir), MergeOptions(quiet=True))

    loader = LazyTensorLoader.from_disk(str(out_dir))
    assert "model.embed_tokens.weight" in loader.index.tensor_paths
    assert "lm_head.weight" in loader.index.tensor_paths


def test_is_weight_tying_enabled_composed_config():
    assert (
        _is_weight_tying_enabled(
            SimpleNamespace(
                tie_word_embeddings=False,
                text_config=SimpleNamespace(tie_word_embeddings=True),
            )
        )
        is False
    )
    assert (
        _is_weight_tying_enabled(
            SimpleNamespace(
                tie_word_embeddings=True,
                text_config=SimpleNamespace(tie_word_embeddings=False),
            )
        )
        is False
    )
    assert (
        _is_weight_tying_enabled(
            SimpleNamespace(
                tie_word_embeddings=None,
                text_config=SimpleNamespace(tie_word_embeddings=True),
            )
        )
        is True
    )
    assert (
        _is_weight_tying_enabled(
            SimpleNamespace(
                tie_word_embeddings=True,
                text_config=SimpleNamespace(tie_word_embeddings=True),
            )
        )
        is True
    )
