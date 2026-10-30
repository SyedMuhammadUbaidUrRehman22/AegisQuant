"""Approved universe semantics tests."""

from data_pipeline.universe import STAGE_1_UNIVERSE


def test_venue_identity_is_distinct_from_shared_session_calendar() -> None:
    assert {seed.calendar_code for seed in STAGE_1_UNIVERSE} == {"XNYS"}
    assert {seed.venue_mic for seed in STAGE_1_UNIVERSE} == {"ARCX", "XNAS"}
    assert len({seed.canonical_symbol for seed in STAGE_1_UNIVERSE}) == 20


def test_only_actual_nasdaq_listings_use_the_nasdaq_venue() -> None:
    nasdaq = {seed.canonical_symbol for seed in STAGE_1_UNIVERSE if seed.venue_mic == "XNAS"}

    assert nasdaq == {"QQQ", "TLT", "IEF", "SHY"}
