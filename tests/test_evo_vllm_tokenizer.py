import sys
import types
from types import SimpleNamespace

import pytest

pytest.importorskip("ray")
pytest.importorskip("lm_eval")

import lm_eval.models.huggingface  # noqa: E402

lm_eval = sys.modules["lm_eval"]
if not hasattr(lm_eval.models, "vllm_causallms"):
    # vllm is an optional extra; stand in for lm_eval's wrapper so that
    # mergekit.evo.actors can be imported without it.
    _stub = types.ModuleType("lm_eval.models.vllm_causallms")
    _stub.VLLM = type("VLLM", (), {"__init__": lambda self, **kw: None})
    sys.modules["lm_eval.models.vllm_causallms"] = _stub
    lm_eval.models.vllm_causallms = _stub

import mergekit.evo.actors as actors
from mergekit.options import MergeOptions


class _StopTest(Exception):
    pass


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_vllm_tokenizer_donor_follows_trust_remote_code(
    monkeypatch, tmp_path, trust_remote_code
):
    """The tokenizer copied next to the vLLM model is loaded with the
    --trust-remote-code setting, like the model config, model and vLLM load."""
    seen = _load_donor_tokenizer(monkeypatch, tmp_path, trust_remote_code, None)
    assert seen["trust_remote_code"] is trust_remote_code


@pytest.mark.parametrize("revision", [None, "abc123"])
def test_vllm_tokenizer_donor_follows_revision(monkeypatch, tmp_path, revision):
    """A donor pinned as model@revision gets its tokenizer from that revision,
    like the other mergekit tokenizer loads."""
    seen = _load_donor_tokenizer(monkeypatch, tmp_path, False, revision)
    assert seen["revision"] == revision


def _load_donor_tokenizer(monkeypatch, tmp_path, trust_remote_code, revision):
    seen = {}

    def fake_from_pretrained(path, **kwargs):
        seen.update(kwargs)
        raise _StopTest

    monkeypatch.setattr(
        actors.transformers.AutoTokenizer, "from_pretrained", fake_from_pretrained
    )
    monkeypatch.setattr(actors, "arch_info_for_config", lambda cfg: None)
    cfg_out = SimpleNamespace(use_cache=False, torch_dtype=None)
    monkeypatch.setattr(actors, "_model_out_config", lambda *a, **k: cfg_out)

    class _Model:
        def bfloat16(self):
            return self

        def to(self, device):
            return self

        def eval(self):
            return self

        def requires_grad_(self, flag):
            return self

        def save_pretrained(self, *args, **kwargs):
            pass

    monkeypatch.setattr(
        actors.transformers.AutoModelForCausalLM,
        "from_config",
        lambda *a, **k: _Model(),
    )

    donor = SimpleNamespace(
        model=SimpleNamespace(path="donor/model", revision=revision)
    )
    evaluator_cls = actors.InMemoryMergeEvaluator.__ray_metadata__.modified_class
    evaluator = evaluator_cls.__new__(evaluator_cls)
    evaluator.genome = SimpleNamespace(
        _input_config_example=None,
        definition=SimpleNamespace(base_model=donor, models=[donor]),
    )
    evaluator.merge_options = MergeOptions(
        trust_remote_code=trust_remote_code, device="cpu"
    )
    evaluator.model_storage_path = str(tmp_path)
    evaluator.arch_info = None
    evaluator.vllm = True

    with pytest.raises(_StopTest):
        evaluator._maybe_init_model(None)

    return seen
