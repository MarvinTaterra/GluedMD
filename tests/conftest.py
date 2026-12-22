"""pytest configuration for the unit test suite: the CUDA/OpenCL `platform` fixture."""
import gpu_platform
import pytest


@pytest.fixture(scope="session")
def platform():
    found = gpu_platform.find()
    if found is None:
        pytest.skip(gpu_platform.REASON)
    return found
