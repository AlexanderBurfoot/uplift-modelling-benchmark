"""The code in docs/USING_ON_YOUR_CAMPAIGN.md runs as written.

The guide's blocks are run in order, as a reader would paste them, on a
synthetic campaign.csv in a temporary directory. Code in a guide that
nobody runs goes stale without anyone noticing.
"""

import re
from pathlib import Path

import pytest

from uplift.dgp import feature_columns, generate

GUIDE = Path(__file__).resolve().parent.parent / "docs" / "USING_ON_YOUR_CAMPAIGN.md"
CODE_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
# Small enough to keep the test quick, large enough for every learner to fit.
CUSTOMERS = 4_000
BLOCKS_IN_GUIDE = 3


def guide_blocks() -> list[str]:
    return CODE_BLOCK.findall(GUIDE.read_text())


@pytest.fixture
def campaign_csv(tmp_path, monkeypatch):
    frame = generate(n=CUSTOMERS, seed=0)
    columns = [*feature_columns(frame), "treatment", "outcome"]
    frame[columns].to_csv(tmp_path / "campaign.csv", index=False)
    monkeypatch.chdir(tmp_path)


def test_the_guide_has_its_three_code_blocks():
    assert len(guide_blocks()) == BLOCKS_IN_GUIDE


def test_the_guide_code_runs_and_picks_a_depth(campaign_csv, capsys):
    namespace: dict = {}
    for block in guide_blocks():
        exec(compile(block, str(GUIDE), "exec"), namespace)

    assert set(namespace["scores"]) == {
        "response",
        "s-learner",
        "t-learner",
        "x-learner",
        "dr-learner",
        "uplift-forest",
    }
    assert 0 < namespace["best"] <= 1
    assert "Contact the top" in capsys.readouterr().out
