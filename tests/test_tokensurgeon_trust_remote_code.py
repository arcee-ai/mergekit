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


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_build_embedding_matrix_honors_trust_remote_code(trust_remote_code):
    options = TokenSurgeonOptions(
        model=ModelReference.parse("orig"),
        donor=ModelReference.parse("donor"),
        out_path="unused",
        method=ApproximationMethod.ZERO,
    )
    weight_info = WeightInfo(name="embed_tokens.weight")
    with mock.patch.object(
        tokensurgeon.transformers.AutoTokenizer, "from_pretrained"
    ) as from_pretrained:
        build_embedding_matrix(
            weight_info,
            orig_embed=torch.randn(2, 4),
            donor_embed=torch.randn(3, 4),
            orig_vocab={"a": 0, "b": 1},
            donor_vocab={"a": 0, "b": 1, "c": 2},
            junk_tokens=[],
            allow_prefix=False,
            allow_byte=False,
            is_lm_head=False,
            options=options,
            trust_remote_code=trust_remote_code,
        )
    assert from_pretrained.call_count == 2
    for call in from_pretrained.call_args_list:
        assert call.kwargs["trust_remote_code"] is trust_remote_code
