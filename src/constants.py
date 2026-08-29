"""
Project-wide constants.
"""

AGENTS_OUTPUT = "output/test9"


QUALITY_TO_BITRATE = {
    "QualityRate1": 350,
    "QualityRate2": 700,
    "QualityRate3": 1400,
    "QualityRate4": 2800,
    "QualityRate5": 5600,
    "QualityRate6": 10500,
}

BITRATE_TO_QUALITY = {
    bitrate: quality
    for quality, bitrate in QUALITY_TO_BITRATE.items()
}


NETWORK_CONTEXT_POOR_MAX_KBPS = 1500
NETWORK_CONTEXT_MODERATE_MAX_KBPS = 4000


def classify_network_context(throughput_kbps):
    """
    Classify a throughput value (kbps) into "poor", "moderate", or
    "good". Returns None if throughput_kbps is None (e.g. no estimate
    available yet) -- callers should treat that as "unknown context",
    not as any particular bucket.
    """

    if throughput_kbps is None:
        return None

    if throughput_kbps < NETWORK_CONTEXT_POOR_MAX_KBPS:
        return "poor"

    if throughput_kbps < NETWORK_CONTEXT_MODERATE_MAX_KBPS:
        return "moderate"

    return "good"