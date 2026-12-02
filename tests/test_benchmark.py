import pytest

from sai.benchmark import break_even_query_count


def test_break_even_count_uses_strict_total_cost_inequality():
    assert break_even_query_count(10.0, 0.5, 1.0) == 21


def test_break_even_is_unavailable_when_surrogate_has_no_per_query_savings():
    assert break_even_query_count(10.0, 1.0, 1.0) is None
    with pytest.raises(ValueError):
        break_even_query_count(-1.0, 0.5, 1.0)
