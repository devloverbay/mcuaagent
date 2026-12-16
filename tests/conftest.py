import pytest

from mcuaagent.decision.client_2b import clear_decide_cache


@pytest.fixture(autouse=True)
def _clear_decide_lru_cache():
    """Process-wide Decide API LRU cache must not leak between tests (identical synthetic payloads would hit)."""
    clear_decide_cache()
    yield
    clear_decide_cache()
