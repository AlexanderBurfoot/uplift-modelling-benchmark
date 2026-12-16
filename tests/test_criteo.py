"""Tests for the Criteo loader.

None of these touch the network: the loader is pointed at a small gzipped
frame with the real column layout, and the download is replaced where it
matters.
"""

import gzip
import hashlib
import io
import urllib.request

import numpy as np
import pandas as pd
import pytest

from uplift import criteo
from uplift.criteo import FEATURES, load_criteo, sha256_of, subsample

USERS = 200
DRAWN = 50


@pytest.fixture
def raw_bytes():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(USERS, len(FEATURES))), columns=list(FEATURES))
    frame["treatment"] = rng.integers(0, 2, USERS)
    frame["conversion"] = 0
    frame["visit"] = rng.integers(0, 2, USERS)
    frame["exposure"] = frame["treatment"] * rng.integers(0, 2, USERS)
    return gzip.compress(frame.to_csv(index=False).encode())


@pytest.fixture
def cached(raw_bytes, tmp_path):
    path = tmp_path / "criteo.csv.gz"
    path.write_bytes(raw_bytes)
    return path


class FakeResponse(io.BytesIO):
    """A urlopen result: a readable stream usable as a context manager."""


def serve(monkeypatch, payload: bytes) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: FakeResponse(payload))


def test_visit_is_the_outcome_and_exposure_is_not_a_feature(cached):
    frame = load_criteo(path=cached)
    assert list(frame.columns) == [*FEATURES, "treatment", "outcome"]
    raw = pd.read_csv(cached)
    assert (frame["outcome"].to_numpy() == raw["visit"].to_numpy()).all()


def test_the_same_seed_draws_the_same_users_and_another_does_not(cached):
    first = load_criteo(rows=DRAWN, seed=0, path=cached)
    assert len(first) == DRAWN
    pd.testing.assert_frame_equal(first, load_criteo(rows=DRAWN, seed=0, path=cached))
    assert not first.equals(load_criteo(rows=DRAWN, seed=1, path=cached))


def test_drawing_on_load_matches_drawing_from_everyone(cached):
    everyone = load_criteo(path=cached)
    pd.testing.assert_frame_equal(
        load_criteo(rows=DRAWN, seed=3, path=cached), subsample(everyone, DRAWN, 3)
    )


def test_duplicate_rows_are_kept(raw_bytes, tmp_path):
    doubled = pd.concat([pd.read_csv(io.BytesIO(raw_bytes), compression="gzip")] * 2)
    path = tmp_path / "doubled.csv.gz"
    path.write_bytes(gzip.compress(doubled.to_csv(index=False).encode()))
    assert len(load_criteo(path=path)) == 2 * USERS


def test_a_download_matching_the_pinned_hash_is_cached(raw_bytes, tmp_path, monkeypatch):
    serve(monkeypatch, raw_bytes)
    monkeypatch.setattr(criteo, "CRITEO_SHA256", hashlib.sha256(raw_bytes).hexdigest())
    destination = tmp_path / "raw" / "criteo.csv.gz"
    assert len(load_criteo(path=destination)) == USERS
    assert sha256_of(destination) == criteo.CRITEO_SHA256
    assert not destination.with_suffix(".partial").exists()


def test_a_download_with_another_hash_is_not_cached(raw_bytes, tmp_path, monkeypatch):
    serve(monkeypatch, raw_bytes)
    destination = tmp_path / "raw" / "criteo.csv.gz"
    with pytest.raises(RuntimeError, match="does not match"):
        load_criteo(path=destination)
    assert not destination.exists()
    assert not destination.with_suffix(".partial").exists()


def test_a_failed_download_says_where_to_put_the_file(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("network disabled in tests")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    destination = tmp_path / "raw" / "criteo.csv.gz"
    with pytest.raises(RuntimeError, match="Download it manually"):
        load_criteo(path=destination)
    assert not destination.exists()
