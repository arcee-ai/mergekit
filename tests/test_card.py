import os

from click.testing import CliRunner

from mergekit.card import generate_card_lora
from mergekit.common import ModelReference
from mergekit.config import InputModelDefinition, MergeConfiguration
from mergekit.merge import run_merge
from mergekit.options import MergeOptions
from mergekit.scripts.extract_lora import main as extract_lora_main
from tests.common import make_picollama


def test_run_merge_card_trailing_slash(tmp_path):
    model_a = make_picollama(tmp_path / "model_a")
    model_b = make_picollama(tmp_path / "model_b")
    out_dir = tmp_path / "my-merged-model"
    out_path = str(out_dir) + os.sep

    config = MergeConfiguration(
        merge_method="linear",
        models=[
            InputModelDefinition(model=model_a, parameters={"weight": 0.5}),
            InputModelDefinition(model=model_b, parameters={"weight": 0.5}),
        ],
        dtype="float32",
    )
    run_merge(
        config,
        out_path=out_path,
        options=MergeOptions(write_model_card=True, copy_tokenizer=False),
    )

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "# my-merged-model\n" in readme
    assert "Untitled Model (1)" not in readme


def test_extract_lora_card_trailing_slash(tmp_path):
    base_model = make_picollama(tmp_path / "base")
    finetuned_model = make_picollama(tmp_path / "finetuned")
    out_dir = tmp_path / "my-lora-adapter"
    out_path = str(out_dir) + os.sep

    runner = CliRunner()
    result = runner.invoke(
        extract_lora_main,
        [
            "--model",
            finetuned_model,
            "--base-model",
            base_model,
            "--out-path",
            out_path,
            "--max-rank",
            "4",
        ],
    )
    assert result.exit_code == 0, result.output

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "# my-lora-adapter\n" in readme
    assert "Untitled LoRA Model (1)" not in readme


def test_generate_card_lora_vocab_warning_callout():
    card = generate_card_lora(
        base_ref=ModelReference.parse("org/base-model"),
        finetuned_ref=ModelReference.parse("org/finetuned-model"),
        invocation="mergekit-extract-lora --model org/finetuned-model",
        name="my-lora",
        base_vocab_size=32000,
        final_vocab_size=32064,
    )
    assert "\n\n> [!WARNING]\n> The vocabulary size has been extended" in card
