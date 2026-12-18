# Reproducing the results

Install the package and run the tests as the
[README](../README.md#running-it) describes. This covers what that leaves
out: which tests skip and why, regenerating the results under the exact
library versions they were produced with, redrawing the charts, and how
the results were checked on Linux, macOS and Windows.

## Tests that skip

A fresh clone skips 9 tests. 8 of them refit a committed run and compare
it with the stored results, which holds only under the library versions
that produced them. With the lock installed (see below) they run, the
random-forest ones only on macOS on Apple silicon, where the results were
produced; there the count becomes 439 passed, 3 skipped. Two of those
three wait for Criteo's file to be downloaded, which the Criteo run does;
the third is [the causalml check](#the-causalml-check).

## Regenerating the results

Regenerating the results needs the exact library versions they were
produced with, because a different scikit-learn fits different models and
shifts every number. The run scripts stop until the installed versions
match `requirements-results.txt`:

```bash
pip install -r requirements-results.txt
python scripts/run_synthetic.py             # the synthetic section
python scripts/run_hillstrom.py             # the Hillstrom section
python scripts/run_power.py                 # the sample-size section, synthetic
python scripts/run_hillstrom_power.py       # the sample-size section, Hillstrom
python scripts/run_base_models.py           # the base-model section, synthetic
python scripts/run_hillstrom_base_models.py # the base-model section, Hillstrom
python scripts/run_criteo.py                # the Criteo section
python scripts/run_criteo_power.py          # the sample-size section, Criteo
```

The synthetic power run fits every learner but the uplift forest on
populations of up to 1,280,000 and takes the best part of an hour. The
two base-model runs take about ten minutes together, nearly all of it the
random forests.

Hillstrom and Criteo download on first run to `data/raw` and are not
committed. Criteo's file is 311 MB and checked against a pinned SHA-256;
its run took 17 minutes here, over half of it the uplift forest, and the
Criteo sample-size run 22 minutes, most of it the draws of 1,280,000.

## Redrawing the charts

The charts are drawn from the committed results and fit nothing, so
redraw them after regenerating. Under the matplotlib version they were
drawn with, `tests/test_charts.py` fails when they no longer match:

```bash
pip install -e ".[charts]"
python scripts/make_charts.py               # docs/charts, light and dark
```

## Reproduction on other platforms

The lock needs Python 3.12 or later, because its numpy and scipy do; it
was produced on 3.14. Each run records the library versions, Python and
operating system in `results/*_environment.csv`, and the README check fails
if those records stop matching the lock. Python and the operating system
are recorded but not enforced, so results can be regenerated on Windows,
macOS or Linux, but not every number then matches. The committed results
come from macOS on Apple silicon. The first full regeneration, on
GitHub's Linux, macOS and Windows runners in December 2026, reproduced
every file outside the base-model check exactly on all three. Within it:

- The random forests give different numbers on x86, the same on Linux
  as on Windows. Single runs move a long way (one Hillstrom profit by
  17), but no comparison changes significance, no significant one
  changes direction, and no power verdict changes. The Hillstrom
  forest means move by up to 0.086, so the base-model section of
  [RESULTS.md](RESULTS.md) quotes them with an allowance of 0.1; without
  it, the DR-learner's would read 29.7 rather than 29.8.
- The linear models on Hillstrom differ in 9 of 140 rows, by at most
  0.001 of a Qini area, on all three runners, macOS included; rerun on
  the machine that produced them, they reproduce exactly. No number the
  README or RESULTS.md quotes changes.

The tests that refit a committed run therefore run only under the lock,
and the forest ones only on the operating system and processor that
produced them. The uplift forest was added after that regeneration and
checked by a second, on 16 December 2026: every file it appears in
reproduced exactly on all three runners, so its numbers do not depend on
the processor, and the differences above were the only ones. A third,
after Criteo was added, reproduced every Criteo file exactly on all three
as well. A fourth, after the Qini curves and the Criteo sample-size check,
reproduced both on all three: exactly, but for the last digits of some
Criteo sample-size p-values on Linux and Windows, which change no verdict.

The `regenerate results` workflow in `.github/workflows/regenerate.yml`
reruns the check. Started by hand from the Actions tab, it reruns every
script under the lock on Linux, macOS and Windows, compares each
platform's results with the committed ones file by file, and checks the
README and [RESULTS.md](RESULTS.md) against them. Row-level differences
like those above are reported on the run's summary page, by file, column
and size, but do not fail it. It fails only when a conclusion changes: a
comparison's significance after Holm, the direction of a significant one,
a power verdict, or a number the README or RESULTS.md quotes. It takes
about an hour and a half: the second run took 91 minutes, nearly all of
it the synthetic sample-size run on Windows.

## The causalml check

The skipped test file, `tests/test_reference.py`, checks the meta-learners
and the uplift tree and forest against causalml. causalml supports only
Python 3.11 and 3.12 and breaks under scikit-learn 1.10, so it runs in its
own environment on the lock; the commands are at the top of that file.
