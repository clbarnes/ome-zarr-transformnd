import pytest
import zarr
from zarr.storage import ManagedMemoryStore
from zarr.abc.store import Store


@pytest.fixture
def store() -> Store:
    return ManagedMemoryStore()


@pytest.fixture
def root_group(store) -> zarr.Group:
    return zarr.create_group(store)
