"""
Shared pytest fixtures for the test suite.

Resets module-level singletons between test sessions so tests don't bleed state.
"""

import pytest


@pytest.fixture(autouse=True)
def reset_wa_singletons():
    """Reset WhatsApp channel singletons before each test."""
    from src.channels.whatsapp.debounce import reset_debouncer
    from src.channels.whatsapp.sweeper import reset_sweeper
    reset_debouncer()
    reset_sweeper()
    yield
    reset_debouncer()
    reset_sweeper()
