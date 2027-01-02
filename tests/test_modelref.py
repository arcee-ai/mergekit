import os

import peft
import pytest
import transformers

from mergekit.common import ModelPath, ModelReference
from tests.common import make_picollama


class TestModelReference:
    def test_parse_simple(self):
        text = "hf_user/model"
        mr = ModelReference.parse(text)
        assert mr.model == ModelPath(path="hf_user/model", revision=None)
        assert mr.lora is None
        assert str(mr) == text

    def test_parse_lora(self):
        text = "hf_user/model+hf_user/lora"
        mr = ModelReference.parse(text)
        assert mr.model == ModelPath(path="hf_user/model", revision=None)
        assert mr.lora == ModelPath(path="hf_user/lora", revision=None)
        assert str(mr) == text

    def test_parse_revision(self):
        text = "hf_user/model@v0.0.1"
        mr = ModelReference.parse(text)
        assert mr.model == ModelPath(path="hf_user/model", revision="v0.0.1")
        assert mr.lora is None
        assert str(mr) == text

    def test_parse_lora_plus_revision(self):
        text = "hf_user/model@v0.0.1+hf_user/lora@main"
        mr = ModelReference.parse(text)
        assert mr.model == ModelPath(path="hf_user/model", revision="v0.0.1")
        assert mr.lora == ModelPath(path="hf_user/lora", revision="main")
        assert str(mr) == text

    def test_parse_bad(self):
        with pytest.raises(RuntimeError):
            ModelReference.parse("@@@@@")

        with pytest.raises(RuntimeError):
            ModelReference.parse("a+b+c")

        with pytest.raises(RuntimeError):
            ModelReference.parse("a+b+c@d+e@f@g")


class TestMergedLora:
    @pytest.fixture
    def base_and_lora(self, tmp_path):
        base = str(tmp_path / "base")
        make_picollama(base)
        lora = str(tmp_path / "lora")
        model = transformers.AutoModelForCausalLM.from_pretrained(base)
        lora_config = peft.LoraConfig(target_modules=["q_proj"])
        peft.get_peft_model(model, lora_config).save_pretrained(lora)
        return base, lora

    def test_failed_load_is_not_cached(self, base_and_lora, tmp_path):
        base, _ = base_and_lora
        ref = ModelReference(
            model=ModelPath(path=base),
            lora=ModelPath(path=str(tmp_path / "missing_lora")),
        )
        cache_dir = str(tmp_path / "cache")

        for _ in range(2):
            with pytest.raises(ValueError):
                ref.merged(cache_dir=cache_dir)

    def test_interrupted_save_is_not_cached(self, base_and_lora, tmp_path, monkeypatch):
        base, lora = base_and_lora
        ref = ModelReference(model=ModelPath(path=base), lora=ModelPath(path=lora))
        cache_dir = str(tmp_path / "cache")

        def interrupted_save(self, path, **kwargs):
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, "config.json"), "w") as f:
                f.write("{")
            raise KeyboardInterrupt

        with monkeypatch.context() as m:
            m.setattr(transformers.PreTrainedModel, "save_pretrained", interrupted_save)
            with pytest.raises(KeyboardInterrupt):
                ref.merged(cache_dir=cache_dir)
        assert os.listdir(cache_dir) == []

        merged = ref.merged(cache_dir=cache_dir)
        assert os.path.isfile(os.path.join(merged.model.path, "model.safetensors"))
        assert os.listdir(cache_dir) == [os.path.basename(merged.model.path)]
