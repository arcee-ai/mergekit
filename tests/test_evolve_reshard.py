import os
import sys
import types

import pytest
import transformers

pytest.importorskip("ray")
pytest.importorskip("cma")
pytest.importorskip("lm_eval")

import lm_eval.models.huggingface  # noqa: E402

_lm_eval = sys.modules["lm_eval"]
if not hasattr(_lm_eval.models, "vllm_causallms"):
    _stub = types.ModuleType("lm_eval.models.vllm_causallms")
    _stub.VLLM = type("VLLM", (), {"__init__": lambda self, **kw: None})
    sys.modules["lm_eval.models.vllm_causallms"] = _stub
    _lm_eval.models.vllm_causallms = _stub

from mergekit.common import ModelPath, ModelReference  # noqa: E402
from mergekit.scripts.evolve import _reshard_model  # noqa: E402
from tests.common import make_picollama  # noqa: E402


class TestReshardModel:
    def test_interrupted_save_is_not_cached(self, tmp_path, monkeypatch):
        base = str(tmp_path / "base")
        make_picollama(base)
        ref = ModelReference(model=ModelPath(path=base))
        storage_path = str(tmp_path / "storage")

        def interrupted_save(self, path, **kwargs):
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, "config.json"), "w") as f:
                f.write("{")
            raise KeyboardInterrupt

        with monkeypatch.context() as m:
            m.setattr(transformers.PreTrainedModel, "save_pretrained", interrupted_save)
            with pytest.raises(KeyboardInterrupt):
                _reshard_model(
                    ref,
                    storage_path=storage_path,
                    merge_cache=None,
                    trust_remote_code=False,
                )

        input_models_dir = os.path.join(storage_path, "input_models")
        if os.path.exists(input_models_dir):
            assert os.listdir(input_models_dir) == []

        resharded = _reshard_model(
            ref,
            storage_path=storage_path,
            merge_cache=None,
            trust_remote_code=False,
        )
        assert os.path.isfile(os.path.join(resharded.model.path, "model.safetensors"))
        assert os.listdir(input_models_dir) == [os.path.basename(resharded.model.path)]
