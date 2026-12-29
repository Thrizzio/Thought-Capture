import os
import uuid

import pytest

from thoughtcapture.single_instance import SingleInstanceLock


@pytest.mark.skipif(os.name != "nt", reason="Windows named mutex test")
def test_named_mutex_allows_only_one_holder():
    name = f"Local\\ThoughtCapture.Test.{uuid.uuid4().hex}"
    first = SingleInstanceLock(name)
    second = SingleInstanceLock(name)

    assert first.acquire() is True
    try:
        assert first.held
        assert second.acquire() is False
        assert not second.held

        first.release()
        assert not first.held

        # Once the holder releases, another instance can take the lock.
        assert second.acquire() is True
        try:
            third = SingleInstanceLock(name)
            assert third.acquire() is False
        finally:
            second.release()
    finally:
        first.release()


@pytest.mark.skipif(os.name != "nt", reason="Windows named mutex test")
def test_acquire_and_release_are_idempotent():
    name = f"Local\\ThoughtCapture.Test.{uuid.uuid4().hex}"
    lock = SingleInstanceLock(name)
    assert lock.acquire() is True
    assert lock.acquire() is True  # same holder asking again
    lock.release()
    lock.release()
    assert not lock.held
