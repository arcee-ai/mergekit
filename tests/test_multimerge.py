import os

import pytest

from mergekit.options import MergeOptions
from mergekit.scripts.multimerge import load_config, make_tasks

INTERMEDIATE_DIR = "/intermediate"


def _path(name: str) -> str:
    return os.path.join(INTERMEDIATE_DIR, name)


def _make_tasks(merge_configs, dependencies):
    return make_tasks(
        merge_configs,
        dependencies,
        MergeOptions(),
        INTERMEDIATE_DIR,
        out_path="/final",
        lazy=True,
    )


def test_merge_named_after_its_merge_method():
    merge_configs, dependencies = load_config(
        """
name: linear
merge_method: linear
models:
  - model: model_a
  - model: model_b
---
merge_method: linear
models:
  - model: linear
  - model: model_c
""",
        INTERMEDIATE_DIR,
    )

    assert merge_configs["linear"].merge_method == "linear"
    assert merge_configs[None].merge_method == "linear"
    assert dependencies["linear"] == set()
    assert dependencies[None] == {"linear"}
    assert merge_configs[None].models[0].model.model.path == _path("linear")

    tasks = _make_tasks(merge_configs, dependencies)
    assert len(tasks) == 2


@pytest.mark.parametrize(
    "name", ["linear", "chatml", "bfloat16", "float16", "base", "union"]
)
@pytest.mark.parametrize("tokenizer_keyword", ["base", "union"])
def test_settings_are_not_rewritten(name, tokenizer_keyword):
    merge_configs, dependencies = load_config(
        f"""
name: {name}
merge_method: passthrough
models:
  - model: model_a
---
merge_method: linear
base_model: model_a
dtype: bfloat16
out_dtype: float16
chat_template: chatml
tokenizer_source: {tokenizer_keyword}
models:
  - model: model_a
  - model: model_b
---
name: other
merge_method: linear
tokenizer:
  source: {tokenizer_keyword}
models:
  - model: model_a
  - model: model_b
""",
        INTERMEDIATE_DIR,
    )

    final = merge_configs[None]
    assert final.merge_method == "linear"
    assert final.dtype == "bfloat16"
    assert final.out_dtype == "float16"
    assert final.chat_template == "chatml"
    assert final.tokenizer_source == tokenizer_keyword
    assert merge_configs["other"].tokenizer.source == tokenizer_keyword
    assert dependencies == {name: set(), None: set(), "other": set()}
    _make_tasks(merge_configs, dependencies)


def test_model_references_are_replaced():
    merge_configs, dependencies = load_config(
        """
name: inter
merge_method: linear
models:
  - model: model_a
  - model: model_b
---
name: base
merge_method: linear
models:
  - model: model_a
  - model: model_b
---
name: tok
merge_method: linear
models:
  - model: model_a
  - model: model_b
---
name: from_models
merge_method: linear
base_model: base
tokenizer_source: tok
models:
  - model: inter+some/lora
  - model: inter@main
---
name: from_slices
merge_method: slerp
slices:
  - sources:
      - model: inter
        layer_range: [0, 4]
      - model: model_a
        layer_range: [0, 4]
    base_model: base
---
name: from_modules
merge_method: linear
modules:
  text:
    models:
      - model: inter
      - model: model_a
---
merge_method: linear
tokenizer:
  source: tok
  tokens:
    a:
      source: inter
    b:
      source:
        kind: model_token
        model: base
        token: "<s>"
    c:
      source:
        kind: zero
models:
  - model: model_a
  - model: model_b
""",
        INTERMEDIATE_DIR,
    )

    from_models = merge_configs["from_models"]
    assert from_models.base_model.model.path == _path("base")
    assert from_models.tokenizer_source.model.path == _path("tok")
    lora_ref = from_models.models[0].model
    assert lora_ref.model.path == _path("inter")
    assert lora_ref.lora.path == "some/lora"
    rev_ref = from_models.models[1].model
    assert rev_ref.model.path == _path("inter")
    assert rev_ref.model.revision == "main"
    assert dependencies["from_models"] == {"inter", "base", "tok"}

    from_slices = merge_configs["from_slices"]
    assert from_slices.slices[0].sources[0].model.model.path == _path("inter")
    assert from_slices.slices[0].sources[1].model.model.path == "model_a"
    assert from_slices.slices[0].base_model.model.path == _path("base")
    assert dependencies["from_slices"] == {"inter", "base"}

    from_modules = merge_configs["from_modules"]
    assert from_modules.modules["text"].models[0].model.model.path == _path("inter")
    assert dependencies["from_modules"] == {"inter"}

    tokenizer = merge_configs[None].tokenizer
    assert tokenizer.source.model.path == _path("tok")
    assert tokenizer.tokens["a"].source.model.path == _path("inter")
    assert tokenizer.tokens["b"].source.model.model.path == _path("base")
    assert tokenizer.tokens["c"].source.kind == "zero"
    assert dependencies[None] == {"inter", "base", "tok"}

    tasks = _make_tasks(merge_configs, dependencies)
    assert len(tasks) == 7


def test_circular_dependency_raises():
    merge_configs, dependencies = load_config(
        """
name: first
merge_method: linear
models:
  - model: second
  - model: model_a
---
name: second
merge_method: linear
models:
  - model: first
  - model: model_b
""",
        INTERMEDIATE_DIR,
    )
    assert dependencies == {"first": {"second"}, "second": {"first"}}
    with pytest.raises(ValueError, match="Circular dependency"):
        _make_tasks(merge_configs, dependencies)
