from unittest import mock

import torch

from mergekit.architecture.base import WeightInfo
from mergekit.common import ModelReference
from mergekit.scripts import tokensurgeon
from mergekit.scripts.tokensurgeon import (
    ApproximationMethod,
    TokenSurgeonOptions,
    build_embedding_matrix,
)


def test_stb_recovers_affine_embedding_map():
    """When the base embeddings are an affine image of the donor embeddings,
    the sparse token basis transfer must reproduce that image for new tokens."""
    generator = torch.Generator().manual_seed(0)
    num_shared, num_new, dim_donor, dim_orig = 400, 20, 16, 24
    donor_embed = (
        torch.randn(num_shared + num_new, dim_donor, generator=generator) + 0.5
    )
    mixing = torch.randn(dim_donor, dim_orig, generator=generator) / dim_donor**0.5
    offset = torch.full((dim_orig,), 3.0)
    expected = donor_embed @ mixing + offset
    orig_embed = expected[:num_shared]

    tokens = [f"t{i}" for i in range(num_shared + num_new)]
    donor_vocab = {token: idx for idx, token in enumerate(tokens)}
    orig_vocab = {token: idx for idx, token in enumerate(tokens[:num_shared])}
    options = TokenSurgeonOptions(
        model=ModelReference.parse("orig"),
        donor=ModelReference.parse("donor"),
        out_path="unused",
        method=ApproximationMethod.SPARSE_TOKEN_BASIS,
        k=8,
    )
    with mock.patch.object(tokensurgeon.transformers.AutoTokenizer, "from_pretrained"):
        result = build_embedding_matrix(
            WeightInfo(name="embed_tokens.weight"),
            orig_embed=orig_embed,
            donor_embed=donor_embed,
            orig_vocab=orig_vocab,
            donor_vocab=donor_vocab,
            junk_tokens=[],
            allow_prefix=False,
            allow_byte=False,
            is_lm_head=False,
            options=options,
        )

    torch.testing.assert_close(result[:num_shared], orig_embed)
    torch.testing.assert_close(
        result[num_shared:], expected[num_shared:], atol=1e-3, rtol=1e-3
    )
