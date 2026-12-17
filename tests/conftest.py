"""Shared fixtures: a tiny GPT-2 with an attached MTP chain.

The synthetic model factory now lives in `mtpspec.synth` so the bench and
downstream experiments share it with the tests; this module re-exports the
names the tests import and exposes the session fixtures.
"""

import pytest

from mtpspec.synth import RefMTPModule, RefRMSNorm, build_tiny_model_with_mtp


@pytest.fixture(scope="session")
def tiny_model():
    return build_tiny_model_with_mtp(depths=3, seed=0)


@pytest.fixture(scope="session")
def zeroed_model():
    return build_tiny_model_with_mtp(depths=3, seed=1, zero_eh=True)
