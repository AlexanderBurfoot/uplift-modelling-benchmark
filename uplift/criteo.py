"""Loader for Criteo's uplift prediction dataset (v2.1).

About 14 million users from Criteo's incrementality tests, in which an
advertiser's ads were withheld at random from a share of users (Diemert
et al., "A Large Scale Benchmark for Uplift Modeling", AdKDD 2018). Each
row has 12 anonymised features, the treatment flag, and whether the user
then visited the advertiser's site or converted.

Licensed CC BY-NC-SA 4.0, so it is not committed: it is downloaded on
first use to ``data/raw`` and checked against a pinned SHA-256. Criteo's
own link no longer resolves; Criteo's Hugging Face copy is the source.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

__all__ = [
    "load_criteo",
    "subsample",
    "CRITEO_URL",
    "CRITEO_SHA256",
    "VERSION",
    "FEATURES",
    "CACHE",
]

CRITEO_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
# The release the URL and hash pin.
VERSION = "2.1"
CRITEO_SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"

CACHE = (
    Path(__file__).resolve().parent.parent / "data" / "raw" / "criteo-uplift-v2.1.csv.gz"
)
_CHUNK_BYTES = 1 << 20
_TIMEOUT_SECONDS = 60

FEATURES = tuple(f"f{i}" for i in range(12))
# Only visit is offered as the outcome. Conversion fires for about 0.3% of
# users, which leaves too few converters in a held-out control arm to rank
# on. Exposure (whether an ad was actually shown) happens after assignment
# and only in the treated arm, so it can be neither feature nor outcome.
_OUTCOME = "visit"
_DTYPES = {**dict.fromkeys(FEATURES, "float32"), "treatment": "int8", _OUTCOME: "int8"}


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(destination: Path) -> None:
    """Fetch the file beside ``destination`` and move it there once it checks out.

    A partial or altered download never reaches the cache, so a failed
    first run cannot leave later runs reading a broken file.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial")
    try:
        with urllib.request.urlopen(CRITEO_URL, timeout=_TIMEOUT_SECONDS) as response:
            with open(partial, "wb") as handle:
                shutil.copyfileobj(response, handle, _CHUNK_BYTES)
        found = sha256_of(partial)
        if found != CRITEO_SHA256:
            raise ValueError(f"SHA-256 {found} does not match {CRITEO_SHA256}")
    except Exception as exc:  # noqa: BLE001 - surface the cause plainly
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the Criteo uplift dataset from {CRITEO_URL}. "
            f"Download it manually and save it to {destination}. Cause: {exc}"
        ) from exc
    partial.replace(destination)


def subsample(frame: pd.DataFrame, rows: int, seed: int) -> pd.DataFrame:
    """``rows`` users drawn at random without replacement, renumbered from 0."""
    return frame.sample(n=rows, random_state=seed).reset_index(drop=True)


def load_criteo(
    rows: int | None = None, seed: int = 0, path: Path | None = None
) -> pd.DataFrame:
    """Load Criteo as a two-arm experiment with ``visit`` as the outcome.

    Args:
        rows: Draw this many users at random, without replacement, using
            ``seed``. None keeps all of them. Duplicate rows are kept: they
            are distinct users who share a feature profile, and dropping
            them would remove mostly treated non-visitors and bias the
            comparison between the arms.
        seed: Seed for the draw.
        path: Override the cache location.

    Returns:
        A frame with the 12 feature columns plus ``treatment`` and ``outcome``.
    """
    destination = Path(path) if path else CACHE
    if not destination.exists():
        _download(destination)

    frame = pd.read_csv(destination, usecols=list(_DTYPES), dtype=_DTYPES)
    frame = frame.rename(columns={_OUTCOME: "outcome"})[
        [*FEATURES, "treatment", "outcome"]
    ]
    return frame if rows is None else subsample(frame, rows, seed)
