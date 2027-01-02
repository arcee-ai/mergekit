import torch

from mergekit.tokensurgeon.magikarp import well_trained_tokens


def _vocab_and_embed(num_tokens: int = 64, dim: int = 16):
    generator = torch.Generator().manual_seed(0)
    embed = torch.randn(num_tokens, dim, generator=generator)
    embed = embed / embed.norm(dim=1, keepdim=True)
    # one token with a near-zero input embedding, as undertrained tokens have
    embed[7] *= 1e-3
    vocab = {f"tok{idx}": idx for idx in range(num_tokens)}
    return vocab, embed


def test_low_norm_token_discarded_with_tied_embeddings():
    vocab, embed = _vocab_and_embed()
    good = well_trained_tokens(vocab, embed, None)
    assert "tok7" not in good
    assert len(good) > len(vocab) - 5


def test_low_norm_token_discarded_with_lm_head():
    vocab, embed = _vocab_and_embed()
    good = well_trained_tokens(vocab, embed, embed.clone())
    assert "tok7" not in good
