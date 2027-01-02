import pytest
import torch

from mergekit.tokensurgeon.subword import SubwordMethod, subword_approximate


class _FixedTokenizer:
    """Splits the single test token into the subword ids 0, 1, 2."""

    def __call__(self, text, add_special_tokens=False):
        assert text == "abc"
        return {"input_ids": [0, 1, 2]}


ORIG_EMBED = torch.tensor([[1.0, 0.0], [0.0, 1.0], [10.0, 10.0]])


@pytest.mark.parametrize(
    "is_lm_head, expected_weights",
    [
        # embed_tokens: the last subword carries the most weight
        (False, [1.0, 2.0, 3.0]),
        # lm_head: the first subword carries the most weight
        (True, [3.0, 2.0, 1.0]),
    ],
)
def test_weighted_mean_favours_same_end_as_first_last(is_lm_head, expected_weights):
    weights = torch.tensor(expected_weights)
    expected = (weights[:, None] * ORIG_EMBED).sum(dim=0) / weights.sum()

    result = subword_approximate(
        ORIG_EMBED,
        ["abc"],
        is_lm_head,
        _FixedTokenizer(),
        SubwordMethod.WEIGHTED_MEAN,
    )

    torch.testing.assert_close(result[0], expected)


@pytest.mark.parametrize("is_lm_head", [False, True])
def test_weighted_mean_heaviest_subword_matches_first_last(is_lm_head):
    tokenizer = _FixedTokenizer()
    weighted = subword_approximate(
        ORIG_EMBED, ["abc"], is_lm_head, tokenizer, SubwordMethod.WEIGHTED_MEAN
    )
    first_last = subword_approximate(
        ORIG_EMBED, ["abc"], is_lm_head, tokenizer, SubwordMethod.FIRST_LAST
    )
    mean = subword_approximate(
        ORIG_EMBED, ["abc"], is_lm_head, tokenizer, SubwordMethod.MEAN
    )

    # weighted_mean must lean from the plain mean towards the subword
    # that first_last picks
    assert (weighted[0] - first_last[0]).norm() < (mean[0] - first_last[0]).norm()
