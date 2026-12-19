from __future__ import annotations

from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.strategies import kv_shapes
from vramfit.domain.budget import (
    KV_DTYPE_BLOCKS,
    KV_WINDOW_PAD_TOKENS,
    KVLayer,
    ModelShape,
    kv_cache_bytes,
    kv_growth_bytes_per_token,
    kv_window_pool_bytes,
)
from vramfit.domain.capacity import image_capacity, max_context_tokens, max_sequences

pytestmark = pytest.mark.unit

# Two uniform global layers: 2 heads x 4 wide x 2 tensors x 2 bytes,
# 64 bytes per token at fp16.
UNIFORM = ModelShape.uniform(attn_layers=2, kv_heads=2, head_dim=4)
TOKEN_BYTES = 64

# One global layer (16 B/token) plus one sliding layer (16 B/token,
# window 8). The runtime pads the window with `KV_WINDOW_PAD_TOKENS`
# (#431), so the layer saturates at 520 tokens: an 8,320-byte pool.
MIXED = ModelShape(
    kv_layers=(
        KVLayer(kv_heads=1, head_dim=4),
        KVLayer(kv_heads=1, head_dim=4, window=8),
    )
)

SLIDING_ONLY = ModelShape(kv_layers=(KVLayer(kv_heads=1, head_dim=4, window=8),))

ALL_SHARED = ModelShape(
    kv_layers=(KVLayer(kv_heads=1, head_dim=4, shares_kv=True),) * 2
)


class TestMaxContextTokens:
    def test_uniform_shape_matches_closed_form_division(self) -> None:
        assert max_context_tokens(UNIFORM, 1000) == 1000 // TOKEN_BYTES

    def test_exact_boundary_headroom_returns_the_boundary(self) -> None:
        assert max_context_tokens(UNIFORM, 10 * TOKEN_BYTES) == 10

    def test_one_byte_short_of_the_next_token_stays_at_the_boundary(self) -> None:
        assert max_context_tokens(UNIFORM, 11 * TOKEN_BYTES - 1) == 10

    def test_mixed_stack_past_saturation_prices_growth_plus_pool(self) -> None:
        # Past the padded window (520 tokens): cost = 16 x context + 8320.
        headroom = 16 * 1000 + 8320

        assert max_context_tokens(MIXED, headroom) == 1000

    def test_mixed_stack_below_the_window_prices_both_terms(self) -> None:
        # Below the window both layers grow: cost = 32 x context.
        assert max_context_tokens(MIXED, 32 * 5) == 5

    def test_mixed_stack_inside_the_padding_prices_both_terms(self) -> None:
        # Between the window (8) and its padded end (520) both
        # layers still grow: cost = 32 x context (#431).
        assert max_context_tokens(MIXED, 32 * 100) == 100

    def test_negative_headroom_returns_zero(self) -> None:
        assert max_context_tokens(UNIFORM, -1) == 0

    def test_zero_headroom_returns_zero(self) -> None:
        assert max_context_tokens(UNIFORM, 0) == 0

    def test_headroom_below_one_token_returns_zero(self) -> None:
        assert max_context_tokens(UNIFORM, TOKEN_BYTES - 1) == 0

    def test_sliding_only_stack_with_saturated_fit_is_unbounded(self) -> None:
        pool = kv_window_pool_bytes(SLIDING_ONLY)

        assert max_context_tokens(SLIDING_ONLY, pool) is None

    def test_sliding_only_stack_with_tight_headroom_stays_finite(self) -> None:
        # One sliding layer at 16 B/token: five tokens fit inside the
        # 8-token window.
        assert max_context_tokens(SLIDING_ONLY, 16 * 5) == 5

    def test_sliding_only_stack_stays_finite_inside_the_padding(self) -> None:
        # The runtime pads the 8-token window to 520 cells (#431), so
        # a headroom one token short of the pool reads 519.
        pool = kv_window_pool_bytes(SLIDING_ONLY)

        assert max_context_tokens(SLIDING_ONLY, pool - 1) == 519

    def test_sequences_split_the_headroom(self) -> None:
        assert max_context_tokens(UNIFORM, 1000, sequences=2) == 1000 // (
            2 * TOKEN_BYTES
        )

    @pytest.mark.parametrize("headroom", [-1, 1000], ids=["negative", "positive"])
    def test_unknown_dtype_raises_key_error(self, headroom: int) -> None:
        with pytest.raises(KeyError):
            max_context_tokens(UNIFORM, headroom, kv_dtype="fp4")


class TestMaxSequences:
    def test_fixed_context_matches_closed_form_division(self) -> None:
        # 640 bytes per sequence at 10 tokens.
        assert max_sequences(UNIFORM, 2000, context=10) == 3

    def test_exact_boundary_headroom_returns_the_boundary(self) -> None:
        assert max_sequences(UNIFORM, 3 * 640, context=10) == 3

    def test_one_byte_short_of_the_next_sequence_stays(self) -> None:
        assert max_sequences(UNIFORM, 3 * 640 - 1, context=10) == 2

    def test_mixed_stack_prices_the_saturated_window(self) -> None:
        # At 1000 tokens one sequence costs 16 x 1000 + 8320 = 24320.
        assert max_sequences(MIXED, 2 * 24320, context=1000) == 2

    def test_negative_headroom_returns_zero(self) -> None:
        assert max_sequences(UNIFORM, -1, context=10) == 0

    def test_headroom_below_one_sequence_returns_zero(self) -> None:
        assert max_sequences(UNIFORM, 639, context=10) == 0

    def test_all_shared_stack_is_unbounded(self) -> None:
        assert max_sequences(ALL_SHARED, 0, context=10) is None

    @pytest.mark.parametrize("headroom", [-1, 1000], ids=["negative", "positive"])
    def test_unknown_dtype_raises_key_error(self, headroom: int) -> None:
        with pytest.raises(KeyError):
            max_sequences(UNIFORM, headroom, context=10, kv_dtype="fp4")


class TestKvDtypePair:
    def test_matching_pair_reads_as_the_single_dtype(self) -> None:
        assert max_context_tokens(
            MIXED, 100_000, kv_dtype="fp8", kv_value_dtype="fp8"
        ) == max_context_tokens(MIXED, 100_000, kv_dtype="fp8")

    def test_cheaper_value_cache_never_lowers_the_context_capacity(self) -> None:
        symmetric = max_context_tokens(MIXED, 100_000, kv_dtype="fp16")
        split = max_context_tokens(
            MIXED, 100_000, kv_dtype="fp16", kv_value_dtype="fp8"
        )

        assert symmetric is not None and split is not None
        assert split > symmetric

    def test_cheaper_value_cache_never_lowers_the_sequence_capacity(self) -> None:
        symmetric = max_sequences(UNIFORM, 100_000, context=64, kv_dtype="fp16")
        split = max_sequences(
            UNIFORM, 100_000, context=64, kv_dtype="fp16", kv_value_dtype="fp8"
        )

        assert symmetric is not None and split is not None
        assert split > symmetric

    def test_split_pair_still_reads_unbounded_on_an_all_shared_stack(self) -> None:
        assert (
            max_context_tokens(ALL_SHARED, 1000, kv_dtype="fp16", kv_value_dtype="fp8")
            is None
        )


class TestImageCapacity:
    def test_divides_tokens_by_the_image_token_cost(self) -> None:
        assert image_capacity(1000, image_token_cost=256) == 3

    def test_exact_multiple_returns_the_full_count(self) -> None:
        assert image_capacity(1024, image_token_cost=256) == 4

    def test_zero_tokens_carry_no_images(self) -> None:
        assert image_capacity(0, image_token_cost=256) == 0

    @pytest.mark.parametrize("cost", [0, -1], ids=["zero", "negative"])
    def test_non_positive_cost_rejected(self, cost: int) -> None:
        with pytest.raises(ValueError, match="image token cost must be positive"):
            image_capacity(1000, image_token_cost=cost)

    def test_negative_tokens_rejected(self) -> None:
        with pytest.raises(ValueError, match="must not be negative"):
            image_capacity(-1, image_token_cost=256)


@st.composite
def cache_cases(draw: st.DrawFn) -> tuple[ModelShape, str, str | None]:
    """Keep arbitrary fp16 widths and exercise aligned heterogeneous pairs."""
    shape = draw(kv_shapes())
    if draw(st.booleans()):
        return shape, "fp16", None

    aligned = ModelShape(
        kv_layers=tuple(
            replace(layer, head_dim=32 * ((layer.head_dim + 31) // 32))
            for layer in shape.kv_layers
        )
    )
    dtype = st.sampled_from(tuple(KV_DTYPE_BLOCKS))
    return aligned, draw(dtype), draw(dtype)


class TestCapacityProperties:
    @given(
        case=cache_cases(),
        headroom=st.integers(min_value=0, max_value=1 << 40),
        sequences=st.integers(min_value=1, max_value=4),
    )
    def test_max_context_is_exact_at_the_fit_boundary(
        self, case: tuple[ModelShape, str, str | None], headroom: int, sequences: int
    ) -> None:
        shape, key, value = case
        result = max_context_tokens(shape, headroom, key, sequences, value)

        if result is None:
            assert kv_growth_bytes_per_token(shape, key, value) == 0
            assert kv_window_pool_bytes(shape, key, value) * sequences <= headroom
            # Unbounded means the cache really fits past every
            # padded window.
            windows = [
                layer.window for layer in shape.kv_layers if layer.window is not None
            ]
            probe = max(windows, default=1) + KV_WINDOW_PAD_TOKENS + 1
            assert kv_cache_bytes(shape, probe, key, sequences, value) <= headroom
        else:
            assert kv_cache_bytes(shape, result, key, sequences, value) <= headroom
            assert kv_cache_bytes(shape, result + 1, key, sequences, value) > headroom

    @given(
        case=cache_cases(),
        headroom=st.integers(min_value=0, max_value=1 << 40),
        extra=st.integers(min_value=0, max_value=1 << 40),
        sequences=st.integers(min_value=1, max_value=4),
    )
    def test_more_headroom_never_reduces_max_context(
        self,
        case: tuple[ModelShape, str, str | None],
        headroom: int,
        extra: int,
        sequences: int,
    ) -> None:
        shape, key, value = case
        smaller = max_context_tokens(shape, headroom, key, sequences, value)
        larger = max_context_tokens(shape, headroom + extra, key, sequences, value)

        # None means unbounded, which dominates every finite reading.
        if larger is not None:
            assert smaller is not None
            assert smaller <= larger

    @given(
        case=cache_cases(),
        headroom=st.integers(min_value=0, max_value=1 << 40),
        context=st.integers(min_value=1, max_value=1 << 20),
    )
    def test_max_sequences_is_exact_at_the_fit_boundary(
        self, case: tuple[ModelShape, str, str | None], headroom: int, context: int
    ) -> None:
        shape, key, value = case
        result = max_sequences(shape, headroom, context, key, value)

        if result is None:
            assert kv_cache_bytes(shape, context, key, 1, value) == 0
        else:
            assert kv_cache_bytes(shape, context, key, result, value) <= headroom
            assert kv_cache_bytes(shape, context, key, result + 1, value) > headroom

    @given(
        case=cache_cases(),
        headroom=st.integers(min_value=0, max_value=1 << 40),
        extra=st.integers(min_value=0, max_value=1 << 40),
        context=st.integers(min_value=1, max_value=1 << 20),
    )
    def test_more_headroom_never_reduces_max_sequences(
        self,
        case: tuple[ModelShape, str, str | None],
        headroom: int,
        extra: int,
        context: int,
    ) -> None:
        shape, key, value = case
        smaller = max_sequences(shape, headroom, context, key, value)
        larger = max_sequences(shape, headroom + extra, context, key, value)

        if larger is not None:
            assert smaller is not None
            assert smaller <= larger


class TestBlockCache:
    def test_49b_q8_0_scale_cost_changes_capacity(self) -> None:
        shape = ModelShape.uniform(attn_layers=49, kv_heads=8, head_dim=128)
        headroom = 1_654_049_483
        assert kv_growth_bytes_per_token(shape, "q8_0") == 106_624
        assert kv_growth_bytes_per_token(shape, "q4_0") == 56_448
        assert kv_growth_bytes_per_token(shape, "q8_0", "q4_0") == 81_536
        assert kv_cache_bytes(shape, 16_384, "q8_0") == (
            kv_cache_bytes(shape, 16_384, "fp8") + 98 * 2**20
        )
        assert max_context_tokens(shape, headroom, "fp8") == 16_482
        assert max_context_tokens(shape, headroom, "q8_0") == 15_512
        assert max_context_tokens(shape, 22 * 2**30 - 21_854_063_024, "q8_0") == 16_584

    @pytest.mark.parametrize("context", [519, 520, 521], ids=["below", "at", "above"])
    def test_asymmetric_mixed_stack_inverts_at_window_boundary(
        self, context: int
    ) -> None:
        shape = ModelShape(
            kv_layers=(
                KVLayer(kv_heads=3, head_dim=64),
                KVLayer(kv_heads=1, head_dim=32, kv_tensors=1),
                KVLayer(kv_heads=4, head_dim=96, window=8),
                KVLayer(kv_heads=2, head_dim=17, shares_kv=True),
            )
        )
        growth = 3 * 2 * (34 + 18) + 34
        sliding = 4 * 3 * (34 + 18)
        cost = 2 * (growth * context + sliding * min(context, 520))
        assert kv_growth_bytes_per_token(shape, "q8_0", "q4_0") == growth
        assert kv_window_pool_bytes(shape, "q8_0", "q4_0") == sliding * 520
        assert kv_cache_bytes(shape, context, "q8_0", 2, "q4_0") == cost
        assert max_context_tokens(shape, cost, "q8_0", 2, "q4_0") == context
        assert max_context_tokens(shape, cost - 1, "q8_0", 2, "q4_0") == context - 1
        assert max_sequences(shape, cost, context, "q8_0", "q4_0") == 2
        assert max_sequences(shape, cost - 1, context, "q8_0", "q4_0") == 1

    def test_key_only_layer_ignores_unallocated_value_alignment(self) -> None:
        shape = ModelShape(kv_layers=(KVLayer(kv_heads=1, head_dim=17, kv_tensors=1),))
        assert kv_cache_bytes(shape, 1, "fp8", kv_value_dtype="q4_0") == 17

    def test_sliding_only_saturation_removes_context_limit(self) -> None:
        shape = ModelShape(kv_layers=(KVLayer(kv_heads=1, head_dim=32, window=8),))
        pool = 520 * (18 + 64)
        assert max_context_tokens(shape, pool, "q4_0", 1, "bf16") is None
        assert max_context_tokens(shape, pool - 1, "q4_0", 1, "bf16") == 519

    @pytest.mark.parametrize(
        ("key", "value"), [("q8_0", "fp8"), ("fp16", "q4_0")], ids=["key", "value"]
    )
    @pytest.mark.parametrize("headroom", [-1, 1], ids=["negative", "positive"])
    def test_partial_head_blocks_refused_even_when_layer_aligns(
        self, key: str, value: str, headroom: int
    ) -> None:
        shape = ModelShape(
            kv_layers=(
                KVLayer(kv_heads=1, head_dim=64),
                KVLayer(kv_heads=2, head_dim=48, window=8),
            )
        )
        with pytest.raises(ValueError, match="48"):
            kv_cache_bytes(shape, 1, key, kv_value_dtype=value)
        with pytest.raises(ValueError, match="48"):
            max_context_tokens(shape, headroom, key, kv_value_dtype=value)
        with pytest.raises(ValueError, match="48"):
            max_sequences(shape, headroom, 1, key, value)
