"""The gateway must not resurrect the retired latest-session parser."""
from mm_infer.api import gateway


def test_gateway_has_no_legacy_visualization_lookup():
    assert not hasattr(gateway, '_latest_phase3_visualization')
