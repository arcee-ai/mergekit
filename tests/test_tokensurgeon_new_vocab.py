from unittest import mock

import pytest
import torch

from mergekit.architecture.base import WeightInfo
from mergekit.common import ModelReference
from mergekit.scripts import tokensurgeon
from mergekit.scripts.tokensurgeon import (
    ApproximationMethod,
    TokenSurgeonOptions,
    build_embedding_matrix,
)

ORIG_EMBED = torch.tensor([[1.0, 2.0, 3.0, 4.0], [3.0, 2.0, 1.0, 0.0]])
DONOR_EMBED = torch.randn(4, 4, generator=torch.Generator().manual_seed(0))


def _build(**option_kwargs):
    options = TokenSurgeonOptions(
        model=ModelReference.parse("orig"),
        donor=ModelReference.parse("donor"),
        out_path="unused",
        method=ApproximationMethod.MEAN,
        **option_kwargs,
    )
    with mock.patch.object(tokensurgeon.transformers.AutoTokenizer, "from_pretrained"):
        return build_embedding_matrix(
            WeightInfo(name="embed_tokens.weight"),
            orig_embed=ORIG_EMBED,
            donor_embed=DONOR_EMBED,
            orig_vocab={"a": 0, "b": 1},
            donor_vocab={"a": 0, "b": 1, "c": 2, "d": 3},
            junk_tokens=[],
            allow_prefix=False,
            allow_byte=False,
            is_lm_head=False,
            options=options,
        )


def test_mean_approximation_with_new_vocab_scale():
    result = _build(new_vocab_scale=0.5)

    torch.testing.assert_close(result[:2], ORIG_EMBED)
    expected = ORIG_EMBED.mean(dim=0) * 0.5
    torch.testing.assert_close(result[2:], expected.expand(2, -1))


@pytest.mark.parametrize("new_vocab_scale", [None, 2.0])
def test_mean_approximation_with_new_vocab_noise(new_vocab_scale):
    torch.manual_seed(0)
    result = _build(new_vocab_noise=0.1, new_vocab_scale=new_vocab_scale)

    torch.manual_seed(0)
    noise = torch.randn(2, 4) * 0.1
    expected = ORIG_EMBED.mean(dim=0) + noise
    if new_vocab_scale:
        expected = expected * new_vocab_scale
    torch.testing.assert_close(result[:2], ORIG_EMBED)
    torch.testing.assert_close(result[2:], expected)
    # each new token gets its own noise sample
    assert not torch.equal(result[2], result[3])
