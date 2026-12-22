import json
import os
import tempfile
from typing import Dict, List, Optional, Sequence, Union

import pytest
import tokenizers
import torch
from transformers import LlamaConfig, LlamaTokenizerFast, PreTrainedTokenizerBase

from mergekit.config import InputModelDefinition, MergeConfiguration
from mergekit.io import LazyTensorLoader
from mergekit.tokenizer import TokenizerConfig
from tests.common import make_picollama, run_and_check_merge


@pytest.fixture(scope="session")
def model_base(tmp_path_factory):
    model_path = make_picollama(tmp_path_factory.mktemp("model_base"), vocab_size=64)
    make_tokenizer(vocab_size=64, added_tokens=[]).save_pretrained(model_path)
    return model_path


@pytest.fixture(scope="session")
def model_chatml(tmp_path_factory):
    model_path = make_picollama(tmp_path_factory.mktemp("model_chatml"), vocab_size=66)
    make_tokenizer(
        vocab_size=64, added_tokens=["<|im_start|>", "<|im_end|>"]
    ).save_pretrained(model_path)
    return model_path


@pytest.fixture(scope="session")
def model_padded(tmp_path_factory):
    model_path = make_picollama(tmp_path_factory.mktemp("model_padded"), vocab_size=64)
    make_tokenizer(
        vocab_size=64,
        added_tokens=["<UNUSED_0>", "<UNUSED_1>", "<UNUSED_2>", "<UNUSED_3>"],
    ).save_pretrained(model_path)
    return model_path


@pytest.fixture(scope="session")
def model_special(tmp_path_factory):
    model_path = make_picollama(tmp_path_factory.mktemp("model_special"), vocab_size=65)
    tokenizer = make_tokenizer(vocab_size=64, added_tokens=[])
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                tokenizers.AddedToken(
                    "<|existing_special|>",
                    single_word=True,
                    lstrip=True,
                    rstrip=True,
                    normalized=False,
                    special=True,
                )
            ]
        }
    )
    tokenizer.save_pretrained(model_path)
    return model_path


@pytest.fixture(scope="session")
def models_with_id_gaps(tmp_path_factory):
    """Two models with a tokenizer that has no tokens for some IDs."""
    paths = []
    for _ in range(2):
        path = make_picollama(tmp_path_factory.mktemp("model_id_gaps"), vocab_size=64)
        make_tokenizer(
            vocab_size=64, added_tokens=[], missing_ids=[3, 4, 9]
        ).save_pretrained(path)
        paths.append(path)
    return paths


def make_tokenizer(
    vocab_size: int,
    added_tokens: List[Union[str, tokenizers.AddedToken]],
    missing_ids: Sequence[int] = (),
) -> PreTrainedTokenizerBase:
    tokens = ["<unk>", "<s>", "</s>"] + [f"_tok_{idx}" for idx in range(3, vocab_size)]
    tokens = tokens[:vocab_size]
    tok_data = {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {
                token: idx for idx, token in enumerate(tokens) if idx not in missing_ids
            },
            "merges": [],
        },
        "added_tokens": [],
    }
    tok = tokenizers.Tokenizer.from_str(json.dumps(tok_data))
    with tempfile.TemporaryDirectory() as p:
        tok_path = os.path.join(p, "tokenizer.json")
        tok.save(tok_path)
        res = LlamaTokenizerFast(tokenizer_file=tok_path)

    res.add_tokens(added_tokens)
    return res


def check_tokenizer(
    expected_size: int,
    expected_added_ct: Optional[int] = None,
    must_contain: Optional[List[str]] = None,
    must_not_contain: Optional[List[str]] = None,
):
    def _cb(model_path: str):
        tok: LlamaTokenizerFast = LlamaTokenizerFast.from_pretrained(model_path)
        vocab = tok.get_vocab()
        print(vocab)
        assert len(vocab) == expected_size

        if expected_added_ct is not None:
            assert len(tok.added_tokens_decoder) == expected_added_ct

        if must_contain:
            for tok in must_contain:
                assert tok in vocab

        if must_not_contain:
            for tok in must_not_contain:
                assert tok not in vocab

    return _cb


class ModelEmbeddings:
    embed_tokens: torch.Tensor
    vocab: Dict[str, int]

    def __init__(self, model_path: str):
        tokenizer = LlamaTokenizerFast.from_pretrained(model_path)
        loader = LazyTensorLoader.from_disk(model_path)
        self.embed_tokens = loader.get_tensor("model.embed_tokens.weight")
        self.vocab = tokenizer.get_vocab()

    def token_embedding(self, token: str) -> Optional[torch.Tensor]:
        idx = self.vocab.get(token)
        if idx is None:
            return None
        return self.embed_tokens[idx, :]


class TestTokenizerMerges:
    def test_mismatched_vocabulary_requires_alignment(
        self, model_base: str, model_padded: str, model_chatml: str
    ):
        config = self.make_config(
            [model_base, model_padded, model_chatml], base_model=model_base
        )
        with pytest.raises(ValueError, match="tokenizer.*source: base"):
            run_and_check_merge(config)

    def test_source_base(self, model_base: str, model_padded: str, model_chatml: str):
        config = self.make_config(
            [model_base, model_padded, model_chatml],
            base_model=model_base,
            tokenizer_source="base",
        )
        run_and_check_merge(
            config, validate=check_tokenizer(expected_size=64, expected_added_ct=3)
        )

    @pytest.mark.parametrize("source,expected_size", [("base", 64), ("union", 66)])
    def test_task_arithmetic_aligns_vocabulary_before_merging(
        self, model_base: str, model_chatml: str, source: str, expected_size: int
    ):
        config = self.make_config(
            [model_base, model_chatml],
            base_model=model_base,
            merge_method="task_arithmetic",
            tokenizer_config=TokenizerConfig(source=source),
        )
        run_and_check_merge(
            config, validate=check_tokenizer(expected_size=expected_size)
        )

    def test_source_union(self, model_base: str, model_padded: str, model_chatml: str):
        config = self.make_config(
            [model_base, model_padded, model_chatml],
            base_model=model_base,
            tokenizer_source="union",
        )

        def _check_embed(model_path: str):
            # output should have all tokens used by any model
            # but not include any unused tokens
            check_tokenizer(
                expected_size=66,
                expected_added_ct=5,
                must_contain=["<|im_start|>", "<|im_end|>"],
                must_not_contain=[f"<UNUSED_{idx}>" for idx in range(4)],
            )(model_path)
            emb_out = ModelEmbeddings(model_path)
            emb_chatml = ModelEmbeddings(model_chatml)

            assert torch.allclose(
                emb_out.token_embedding("<|im_start|>"),
                emb_chatml.token_embedding("<|im_start|>"),
            ), "Token <|im_start|> should be from model_chatml"
            assert torch.allclose(
                emb_out.token_embedding("<|im_end|>"),
                emb_chatml.token_embedding("<|im_end|>"),
                atol=1e-3,
                rtol=1e-4,
            ), "Token <|im_end|> should be from model_chatml"

        run_and_check_merge(
            config,
            validate=_check_embed,
        )

    def test_source_model(self, model_base: str, model_padded: str, model_chatml: str):
        config = self.make_config(
            [model_base, model_padded, model_chatml],
            base_model=model_base,
            tokenizer_source=model_chatml,
        )
        # tokenizer should match model_chatml
        run_and_check_merge(
            config,
            validate=check_tokenizer(
                expected_size=66, must_contain=["<|im_start|>", "<|im_end|>"]
            ),
        )

    def test_source_model_with_unused_tokens(self, model_base: str, model_padded: str):
        # model_padded's tokenizer lists 4 tokens beyond its embedding size. They
        # must be treated as missing from that model, not crash the permutation.
        config = self.make_config(
            [model_base, model_padded],
            base_model=model_base,
            tokenizer_source=model_padded,
        )

        def _check_embed(model_path: str):
            check_tokenizer(expected_size=68)(model_path)
            emb_out = ModelEmbeddings(model_path)
            emb_padded = ModelEmbeddings(model_padded)
            assert emb_out.embed_tokens.shape[0] == 68
            # real tokens keep the merged values; unused ones are zero-filled
            assert torch.allclose(
                emb_out.token_embedding("<unk>"),
                (
                    ModelEmbeddings(model_base).token_embedding("<unk>")
                    + emb_padded.token_embedding("<unk>")
                )
                / 2,
                atol=1e-6,
            )
            assert not emb_out.token_embedding("<UNUSED_0>").any()

        run_and_check_merge(config, validate=_check_embed)

    def test_slerp_union(self, model_base: str, model_chatml: str):
        config = self.make_config(
            [model_base, model_chatml],
            base_model=model_base,
            tokenizer_source="union",
            merge_method="slerp",
            t=0.5,
        )

        run_and_check_merge(
            config,
            validate=check_tokenizer(
                expected_size=66,
                must_contain=["<|im_start|>", "<|im_end|>"],
            ),
        )

    def test_force_token(self, model_base: str, model_chatml: str):
        config = self.make_config(
            [model_base, model_chatml],
            base_model=model_base,
            merge_method="linear",
            tokenizer_config=TokenizerConfig(
                source="union",
                tokens={
                    "_tok_10": {"source": model_chatml, "force": True},
                    "_tok_11": {"source": model_base, "force": True},
                },
            ),
        )

        def _check_embed(model_path: str):
            check_tokenizer(
                expected_size=66, must_contain=["<|im_start|>", "<|im_end|>"]
            )(model_path)
            emb_out = ModelEmbeddings(model_path)
            emb_base = ModelEmbeddings(model_base)
            emb_chatml = ModelEmbeddings(model_chatml)

            assert torch.allclose(
                emb_out.token_embedding("_tok_10"),
                emb_chatml.token_embedding("_tok_10"),
            ), "Token _tok_10 should be from model_chatml"
            assert torch.allclose(
                emb_out.token_embedding("_tok_11"),
                emb_base.token_embedding("_tok_11"),
            ), "Token _tok_11 should be from model_base"

        run_and_check_merge(config, validate=_check_embed)

    @pytest.mark.parametrize(
        ("tokenizer_source", "include_missing_token"),
        [
            pytest.param("model", True, id="model-with-missing"),
            pytest.param("base", False, id="base"),
            pytest.param("union", False, id="union"),
        ],
    )
    def test_configured_tokens_preserve_metadata_and_add_missing(
        self,
        model_special: str,
        tokenizer_source: str,
        include_missing_token: bool,
    ):
        special_token = "<|existing_special|>"
        missing_token = "<|new_configured_token|>"
        source = model_special if tokenizer_source == "model" else tokenizer_source
        tokens = {special_token: {"source": model_special, "force": True}}
        if include_missing_token:
            tokens[missing_token] = {
                "source": {
                    "kind": "model_token",
                    "model": model_special,
                    "token": "_tok_10",
                },
                "force": True,
            }
        config = self.make_config(
            [model_special],
            base_model=model_special,
            tokenizer_config=TokenizerConfig(
                source=source,
                tokens=tokens,
            ),
        )

        def _check_token_metadata(model_path: str):
            source_tokenizer = LlamaTokenizerFast.from_pretrained(model_special)
            tokenizer = LlamaTokenizerFast.from_pretrained(model_path)
            source_token_id = source_tokenizer.convert_tokens_to_ids(special_token)
            token_id = tokenizer.convert_tokens_to_ids(special_token)

            assert token_id == source_token_id
            assert (
                tokenizer.added_tokens_decoder[token_id]
                == source_tokenizer.added_tokens_decoder[source_token_id]
            )
            assert token_id in tokenizer.all_special_ids
            assert tokenizer.decode([token_id], skip_special_tokens=True) == ""
            if include_missing_token:
                assert missing_token in tokenizer.get_vocab()

        run_and_check_merge(config, validate=_check_token_metadata)

    def test_model_token_id(self, model_base: str, model_chatml: str):
        config = self.make_config(
            [model_base, model_chatml],
            base_model=model_base,
            merge_method="linear",
            tokenizer_config=TokenizerConfig(
                source="base",
                tokens={
                    "_tok_20": {
                        "source": {
                            "kind": "model_token",
                            "model": model_chatml,
                            "token_id": 64,
                        },
                        "force": True,
                    },
                    "_tok_21": {
                        "source": {
                            "kind": "model_token",
                            "model": model_base,
                            "token": "<s>",
                        },
                        "force": True,
                    },
                },
            ),
        )

        def _check_embed(model_path: str):
            check_tokenizer(expected_size=64, must_contain=["_tok_10"])(model_path)
            emb_out = ModelEmbeddings(model_path)
            emb_base = ModelEmbeddings(model_base)
            emb_chatml = ModelEmbeddings(model_chatml)

            assert torch.allclose(
                emb_out.token_embedding("_tok_20"), emb_chatml.embed_tokens[64, :]
            ), "Token _tok_20 should be == model_chatml token 64"
            assert torch.allclose(
                emb_out.token_embedding("_tok_21"), emb_base.token_embedding("<s>")
            ), "Token _tok_21 should be == model_base <s>"

        run_and_check_merge(config, validate=_check_embed)

    def test_pad_to_multiple_of(self, model_chatml: str):
        config = self.make_config(
            [model_chatml],
            base_model=model_chatml,
            merge_method="linear",
            tokenizer_config=TokenizerConfig(
                source="base",
                pad_to_multiple_of=16,
            ),
        )
        real_vocab_size = 64 + 2
        padded_size = (real_vocab_size // 16 + 1) * 16

        def _check_result(model_path: str):
            cfg = LlamaConfig.from_pretrained(model_path)
            assert cfg.vocab_size == padded_size, (
                f"Expected vocab size {padded_size}, got {cfg.vocab_size}"
            )
            check_tokenizer(
                expected_size=real_vocab_size,
                must_contain=["<|im_start|>", "<|im_end|>"],
            )(model_path)

            emb_out = ModelEmbeddings(model_path)
            assert emb_out.embed_tokens.shape[0] == padded_size, (
                "Embedding size mismatch"
            )

        run_and_check_merge(config, validate=_check_result)

    @pytest.mark.parametrize("source", ["base", "union"])
    @pytest.mark.parametrize("pad_to_multiple_of", [None, 16, 48])
    def test_gaps_in_token_ids(self, models_with_id_gaps, source, pad_to_multiple_of):
        config = self.make_config(
            models_with_id_gaps,
            base_model=models_with_id_gaps[0],
            tokenizer_config=TokenizerConfig(
                source=source, pad_to_multiple_of=pad_to_multiple_of
            ),
        )
        inputs = [ModelEmbeddings(path) for path in models_with_id_gaps]

        def _check_result(model_path: str):
            out = ModelEmbeddings(model_path)
            assert out.vocab == inputs[0].vocab

            rows = out.embed_tokens.shape[0]
            assert rows > max(out.vocab.values())
            assert rows % (pad_to_multiple_of or 1) == 0
            assert LlamaConfig.from_pretrained(model_path).vocab_size == rows

            for token in out.vocab:
                embeds = [model.token_embedding(token) for model in inputs]
                expected = torch.stack(embeds).mean(0)
                assert torch.allclose(out.token_embedding(token), expected, atol=1e-6)

            # IDs without a token have the average embedding
            has_token = torch.zeros(rows, dtype=torch.bool)
            has_token[list(out.vocab.values())] = True
            average = out.embed_tokens[has_token].mean(0)
            unused = out.embed_tokens[~has_token]
            assert torch.allclose(unused, average.expand_as(unused), atol=1e-6)

        run_and_check_merge(config, validate=_check_result)

    @pytest.mark.parametrize("via_config", [False, True])
    def test_adding_token_with_gaps_in_token_ids(
        self, models_with_id_gaps, model_chatml, via_config
    ):
        """New tokens would share the ID, and embedding, of an existing one."""
        tokens = {"<|new|>": {"source": models_with_id_gaps[0]}} if via_config else None
        config = self.make_config(
            [models_with_id_gaps[0], model_chatml],
            base_model=models_with_id_gaps[0],
            tokenizer_config=TokenizerConfig(
                source="base" if via_config else "union", tokens=tokens
            ),
        )
        with pytest.raises(RuntimeError, match="gaps in its token IDs"):
            run_and_check_merge(config)

    def make_config(
        self,
        models: List[str],
        base_model: Optional[str] = None,
        merge_method: str = "linear",
        tokenizer_source: Optional[str] = None,
        t: Optional[float] = None,
        tokenizer_config: Optional[TokenizerConfig] = None,
    ):
        parameters = {"t": t} if t is not None else {}
        config = MergeConfiguration(
            merge_method=merge_method,
            base_model=base_model,
            models=[
                InputModelDefinition(
                    model=m,
                    parameters={"weight": 1.0},
                )
                for m in models
            ],
            dtype="float32",
            tokenizer_source=tokenizer_source,
            parameters=parameters,
            tokenizer=tokenizer_config,
        )
        return config
