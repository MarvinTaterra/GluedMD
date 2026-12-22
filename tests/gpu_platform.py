"""Platform selection for the numerical tests.

GLUED computes on CUDA and OpenCL; its Reference backend is only an empty-force stub.
Set GLUED_TEST_PLATFORM=OpenCL (or CUDA) to choose one of them explicitly, for example to
run the tests on a CPU through the PoCL implementation of OpenCL.
"""
import os

import openmm as mm
import pytest

REASON = "GLUED numerical tests require CUDA or OpenCL"


def find():
    """The requested platform, else CUDA, else OpenCL, else None."""
    requested = os.environ.get("GLUED_TEST_PLATFORM")
    if requested:
        return mm.Platform.getPlatformByName(requested)      # a typo must not skip the tests
    for name in ("CUDA", "OpenCL"):
        try:
            return mm.Platform.getPlatformByName(name)
        except mm.OpenMMException:
            continue
    return None


def require():
    """Like find(), for use while a test module is imported: skips the module if there is none."""
    platform = find()
    if platform is None:
        pytest.skip(REASON, allow_module_level=True)
    return platform
