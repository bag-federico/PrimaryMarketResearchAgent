"""
Shared pytest fixtures for the test suite.

Resets module-level singletons between test sessions so tests don't bleed state.
"""

import pytest


@pytest.fixture(autouse=True)
def reset_wa_singletons():
    """Reset module-level singletons before each test."""
    from src.channels.whatsapp.debounce import reset_debouncer
    from src.channels.whatsapp.sweeper import reset_sweeper
    from src.analysis.embedder import reset_embedding_worker
    reset_debouncer()
    reset_sweeper()
    reset_embedding_worker()
    yield
    reset_debouncer()
    reset_sweeper()
    reset_embedding_worker()
