# Decisions

Append as calls are made. The point is that a decision made for a reason in
week one is not quietly reversed in week three because the reason was
forgotten.

## 2026-10-10 — Effect defined on the probability scale

`tau` is set directly as `P(Y=1|treated) - P(Y=1|untreated)` rather than as a
shift in the logit. A logit shift produces an effect that varies with the
baseline rate even when no heterogeneity was intended, which would make the
`heterogeneity=0` scenario dishonest.

## 2026-10-10 — Response and effect features are disjoint

Baseline conversion and treatment effect are driven by different features. If
they shared features, a response model would score well on uplift metrics for
the wrong reason and the central comparison in the README would be worthless.

Addendum 2026-12-11: disjoint features do not make the response model blind
to the effect. It is fitted to everyone's outcomes, ignoring treatment, so
it learns the baseline rate plus the treated share times the effect, and
the treated outcomes leak part of the effect in. That is why its synthetic
Qini ratio is positive. A one-off check outside the benchmark fitted it on
the control arm only and its ratio fell to about zero or slightly below in
every measurable scenario. The same leak applies on Hillstrom, so the
README gives it there as one of two explanations for the positive Qini.
The one-off check has since become part of the benchmark; see "Control-only
response model run as a diagnostic" below.

## 2026-10-10 — Qini definition pinned and documented

`Q(k) = Y_t(k) - Y_c(k) * N_t(k)/N_c(k)`. Several incompatible definitions
circulate. The docstring in `uplift/metrics.py` states which is in use so
numbers here are not compared with numbers computed under another.

## 2026-10-10 — `qini_coefficient` requires an explicit reference

There is no agreed way to construct an optimal Qini curve from observed
outcomes alone, so the function refuses to guess and takes the reference
ranking as an argument. On real data this means no normalised coefficient is
reported, which is the honest position.

## 2026-10-10 — Summary ratios pooled before division

Averaging per-seed ratios across seeds is wrong when the denominator is near
zero: the mean is dominated by whichever seed had the smallest oracle area.
Raw metrics are averaged first, then the ratio is formed. The small-effect
scenario is where this matters and it changed the reported numbers materially.

## 2026-10-10 — Small-effect scenario reported as a null result

Ratios above 1.0 there are division by noise, not learners beating the
oracle. Reported as "nothing is measurable at this effect size" rather than
dropped, because the failure is the finding.

## 2026-10-10 — Hillstrom not committed

Downloaded on first run. Redistribution terms are the author's to set.

## 2026-10-10 — README numbers checked against results, not trusted

`scripts/check_readme_claims.py` parses the README table and compares every
cell with the summary recomputed from `results/synthetic_results.csv`. Two
cells were wrong when the check was first run. Prose drifting from the data
it claims to report is the most common way a repo of this kind embarrasses
its author, and it is cheap to make impossible.

## 2026-10-10 — Python floor is 3.10, development on 3.14

A portfolio repo is cloned and run by people on whatever interpreter they
already have, so the floor stays low. Nothing here needs syntax newer than
3.10. Development happens on 3.14 and CI tests 3.10, 3.12, 3.13 and 3.14, so
both ends of the claim are checked rather than assumed.

`tests/test_packaging.py` enforces it: every source file must parse under the
declared floor, and the dependency floors are checked against the APIs the
code actually calls. That caught a real bug — `numpy>=1.24` was declared while
`metrics.py` calls `np.trapezoid`, which only exists from numpy 2.0. The
declared floor would have installed a numpy that cannot run the code.

## 2026-10-10 — Tests importable without installing first

`pythonpath = ["."]` in the pytest config, so a bare `pytest` on a fresh
clone finds the package. Without it the first thing a reader sees is
`ModuleNotFoundError: No module named 'uplift'`, which reads as broken code
rather than an uninstalled package.

A root `conftest.py` was tried first and does not work: pytest inserts the
test file's own directory, not the rootdir, so `tests/` landed on `sys.path`
and the repo root did not. The `pythonpath` setting is the documented
mechanism.

## 2026-10-11 — Continuous outcomes rejected, not supported

`load_hillstrom(outcome="spend")` raises, and `BaseLearner._check` raises on
any outcome that is not 0/1. Previously the cast to `int` truncated spend
into dozens of classes and the classifiers fitted them without complaint.
Guarding was chosen over adding regression variants of the learners: spend
is zero for over 99% of customers, so it carries less signal than
conversion, which is already underpowered, and a second family of learners
would need its own synthetic validation to be worth trusting.

## 2026-10-11 — Profit charged on the treated arm's footing

`Q(k)` counts incremental conversions among the treated customers in the top
k, not among everyone in the top k. The Hillstrom profit figure therefore
charges the contact cost for the treated customers only
(`metrics.treated_at_k`). As first written it charged for the whole top k,
about twice as many contacts as the conversions were measured over, which
made every row lose money. The cost and value themselves are invented;
Hillstrom publishes neither.

## 2026-10-11 — Downloaded file validated before caching

A response without the expected columns is rejected rather than written to
`data/raw`. A moved or parked page still returns 200, and caching it left
every later run failing on a `KeyError` with no hint to fetch the file by
hand.

## 2026-10-11 — Hillstrom evaluated over 20 splits, not one

On a single 70/30 split the S-, T- and X-learners came out in a different
order depending on the seed, so any ordering quoted from one split would
have been a claim about the seed. The script now repeats the split over 20
seeds, writes one row per split and learner, and reports the mean, the
spread, and the paired per-split difference between each pair of learners.

The spread is a standard deviation across splits and is not presented as a
standard error or a confidence interval. The splits reuse the same 42,693
customers, so they are not independent and no significance test is run on
them. The paired differences carry the comparison instead: both learners are
scored on the same test customers, and the count of splits on which one
leads is reported as it is.

The average treatment effect is computed on the full sample rather than a
training split. It involves no model, so there is nothing to hold out for.

## 2026-12-10 — Target-everyone has no Qini area, and depth is a column

Targeting everyone ranks nobody, so its `qini_auc` is NaN, not 0. Qini
measures a ranking; 0 would assert a ranking no better than random, and
would enter means, sorts and plots as if it were one. The NaN is kept
through the summary rather than filled or dropped, and the README shows the
cell as "—". Its incremental visits and profit are real numbers and are
reported.

The columns `incremental_top_30pct` and `profit_top_30pct` became
`incremental_at_depth` and `profit_at_depth`, with a `depth` column beside
them: 0.3 for the learners, 1.0 for target-everyone. The old names
mislabelled the target-everyone row, which was never measured at 30%.

## 2026-12-10 — A/B result and stability ranges written to their own files

`results/hillstrom_ate.csv` holds the full-sample average effect, its 95%
half-width and the sample it came from, so the README's headline number is
checked against a file rather than copied from terminal output. It is kept
apart from the per-learner files because it involves no model and no split.

`results/hillstrom_stability.csv` gives each learner's minimum, maximum,
mean and spread across the existing 20 splits. A separate run over fewer
splits was considered and rejected: it would put two Hillstrom runs behind
one README section, and the extremes of five draws depend on which five
seeds are picked, which is the problem the 20-split change was made to fix.

## 2026-12-11 — Synthetic benchmark run over 20 seeds, with paired intervals

Three seeds were too few: several README findings were artefacts of them.
With 20, the X-learner's baseline lead became a tie, its expected win on
unbalanced arms reversed into a loss to the S-learner, the response model's
"at or below zero" became positive everywhere, and the constant-effect row
turned out to be a null by construction, since with one effect for
everyone even the oracle has nothing to rank.

Each synthetic seed draws a fresh population as well as a fresh split, so
unlike the Hillstrom splits the seeds are independent repetitions. That
makes a t-interval on the paired per-seed difference a genuine confidence
interval, and `results/synthetic_comparisons.csv` holds one for every pair
of learners in every scenario. Comparisons use raw Qini area, not the
oracle ratio, so nothing is divided by a denominator near zero. The pooled
ratio table is kept as it was, per the pooling decision above.

Bold in the ratio table now means a learner whose paired interval against
every other learner excludes zero, not the largest number in the row; the
largest number bolded noise. With 30 intervals, about 1.5 exclude zero by
chance at 95%, and the README says so where a lone interval does.

## 2026-12-11 — README checks cover the synthetic prose and the bold rule

The synthetic prose quoted numbers no check covered, and they were the ones
that changed with 20 seeds. The synthetic section now follows the Hillstrom
rule: every number is matched by a claim or the check fails, including
numbers in table row labels, and each bold cell must satisfy the bold rule.
The checker was split into `readme_common.py`, `readme_synthetic.py` and
`readme_hillstrom.py`, with `check_readme_claims.py` as the entry point,
to keep each file to one job.

## 2026-12-11 — Control-only response model run as a diagnostic

The leak explanation rested on a one-off script, so the README quoted no
numbers for it. `ControlResponseModel` makes it part of the benchmark: the
response model fitted on control rows only, so no treated outcome reaches
it. A test flips every treated outcome and requires its predictions to stay
identical, and requires the ordinary response model's to change.

It is a diagnostic, not a learner. It lives in `DIAGNOSTICS`, not
`LEARNERS`, so it is fitted and scored on every seed and split but never
enters the learner comparisons, the bold rule, the "30 intervals" count or
the targeting claims. Adding it to `LEARNERS` would have added 20 synthetic
intervals and 4 Hillstrom pairs that answer no question anyone asked. Its
one comparison, response minus control-only, is written to
`results/synthetic_leak.csv` rather than appended to the comparisons file,
for the same reason. On Hillstrom it appears in the stability file and the
leak comparison is printed.

Result: on synthetic data the control-only ratio is slightly below zero in
every measurable scenario, and the gap to the ordinary response model has
an interval above zero in each. On Hillstrom the control-only Qini is above
zero on 8 of 20 splits, and the ordinary response model beats it on all 20.
Of the README's two explanations for the positive Hillstrom Qini, the leak
accounts for it and the overlap explanation finds no support, so the
README now says that.

Results must be regenerated with `.venv/bin/python`. The system interpreter
has a different scikit-learn, which shifts every fitted model's numbers by
several points; the README check cannot catch this because it never refits.
Superseded by "Result runs held to a lock file" below, which enforces it.

## 2026-12-12 — Result runs held to a lock file

`pyproject.toml` sets minimum versions, which is right for a package but
let a rerun under a different scikit-learn shift every result without any
check noticing. `requirements-results.txt` now pins the runtime libraries
and their dependencies exactly, to the versions that produced the committed
results.

A mismatch stops a run; it does not warn. Both run scripts check the
installed versions against the lock before fitting anything and exit with
the list of differences and the command that fixes them. A warning would
have scrolled past, and the fix is one install. To upgrade, the lock is
edited first and every script rerun.

Each run writes `results/<dataset>_environment.csv` with the package
versions, Python and the platform: one per script, so rerunning one
dataset cannot leave a shared record claiming both. The README check
fails if a record differs from the lock, so CI catches a lock changed
without regenerating the results.

Python and the platform are recorded, not enforced. Results are
regenerated on Windows, macOS and Linux alike, and gradient boosting may
differ in the last digits between them; enforcing the platform would let
only one machine ever regenerate the results. Whether results match across
platforms is untested.

CI still installs from `pyproject.toml`, not the lock: its job is to prove
the package works across Python 3.10 to 3.14, and the lock's numpy and scipy
need Python 3.12 or later. It never refits, so the lock would not change
what it checks. A CI job that regenerates the results under the lock
remains possible.

## 2026-12-12 — A constant effect is exactly constant, and its ratio undefined

The generator recomputed `tau = p1 - p0` for every row to record the
effect after clipping. For rows that were never clipped that adds rounding
noise, so the constant-effect scenario held 6 values about 1e-17 apart, and
the oracle ranked on them. Its Spearman was hard-coded to 1.0 and the
learners' Spearman measured correlation with the rounding. `tau` is now
recomputed only where clipping moved `p1`, so a constant effect is one
value. `p1` is unchanged, so every outcome and fitted model is too:
regenerating left every learner's Qini area, the comparisons and the leak
file bit-for-bit identical, and moved only oracle-based numbers.

With no ordering, `effect_correlation` returns NaN directly instead of
through a scipy warning, and the oracle's Spearman is computed, so it is
NaN there as well. `summarise` returns a NaN ratio where the oracle's
Spearman is NaN on every seed: its area is then zero by construction, and
dividing by the observed noise gave ratios of 6 to 12. The README shows a
dash, which the checker accepts only against NaN. The rule is no ordering,
not low signal: the small-effect oracle has a real if noisy gain, so its
ratios stay, reported as a null in the prose as before. The row stays in
the table because the scenario was run and its result, that no learner can
be told apart from another, is reported from the raw areas.

## 2026-12-12 — Learner comparisons Holm-corrected as one family of 30

The README picked its findings by scanning 30 paired intervals at once,
and said itself that about 1.5 would exclude zero by chance. Each paired
difference now gets a t-test p-value, and `p_holm` in
`results/synthetic_comparisons.csv` is Holm-corrected across all 30
learner-against-learner comparisons in all five scenarios. A difference is
claimed, and a cell bolded, only where the corrected value is below 0.05.
This supersedes the bold rule in the 2026-12-11 entry above.

One family of 30 was chosen over one family per scenario. The findings
are drawn from all scenarios together, so correcting per scenario would
hold each row to 5% but let the chance of a false claim somewhere in the
README rise towards a quarter. The null scenarios stay in the family:
any positive there is false by construction, which is exactly the risk
being counted. The leak comparisons answer a separate question and form
their own family of five.

What it removed: the S-learner's bold on unbalanced arms (corrected p 0.21
and 0.38 against X and T), its lead over T with sleeping dogs (0.19), and
the T- and X-learners' leads over the response model with sleeping dogs
(0.31 and 0.11). What survives: X over T on the baseline (0.03), seven of
the nine uplift-against-response gaps, and every leak gap in the three
measurable scenarios. The removed findings may be real; 20 seeds cannot
show it once 30 comparisons were looked at. Running more seeds, not
shrinking the family, is the way to test them.

The power analysis does not apply the correction: it asks about one
pre-specified gap at a time.

## 2026-12-12 — Power analysis judged per experiment, at 80% power

`scripts/run_power.py` reruns the baseline and small-effect scenarios at
5,000, 20,000, 80,000, 320,000 and 1,280,000 people over the same 20
seeds. Its rows at 20,000 reproduce the main run exactly, and a test
holds them to it.

The question is how many customers one experiment needs, so a gap counts
as detectable when one experiment would find it with 80% power in a
two-sided 5% test: its mean at least 2.8 per-experiment standard
deviations from zero. The 20-seed interval was rejected as the headline:
it describes 20 pooled experiments, and it narrows with the number of
seeds as well as with size. It is kept in `results/power_summary.csv`.

Qini area counts conversions on the test set and grows with size, so
areas are given per 1,000 test customers. On that scale the spread
shrinks roughly as one over the square root of size.

The required size is projected as well as observed. The projection holds
for gaps against random, which barely move with size, but not for gaps
between learners, which shrink as every learner improves with more
training data. Those are reported as observed at each size only.

1,280,000 was added because at 1pp nothing but the oracle is detectable at
320,000, which would have left every learner row reading "more than
320,000".

## 2026-12-13 — Doubly robust learner added, cross-fitted

`DRLearner` fits outcome models per arm, forms the pseudo-outcome
`mu1 - mu0 + (T - e)/(e(1 - e)) * (Y - mu_T)` with e the treated share,
which randomisation makes known, and fits an effect model to it. The
outcome models are cross-fitted on two folds stratified by treatment: an
observation's pseudo-outcome comes from models that never saw its outcome.
Fitted in-sample, the residual would shrink and part of the correction
would be lost.

It was expected to help on unbalanced arms and with sleeping dogs. It does
not: its ratio is 0.46 on unbalanced arms against the S-learner's 0.60, and
mid-pack elsewhere. The weight 1/(e(1-e)) is about 7.8 at 15% treated
against 4 when balanced, so its pseudo-outcomes are noisiest exactly where
it was meant to help. On Hillstrom it beats the response model on all 20
splits but trails the S- and X-learners on most.

Adding it took the Holm family from 30 comparisons to 50. X over T on the
baseline, the one gap between uplift learners that had survived, moved to
a corrected p of 0.06, so none survives now. That is the cost of a larger
family, recorded rather than avoided: the family is still every
comparison the README draws findings from.

## 2026-12-13 — Learners checked against causalml in a side environment

`tests/test_reference.py` fits causalml's T-, X- and DR-learners with the
same base models on the same data. The T- and X-learners agree to the last
digit at 50% and at 15% treated; the X-learner is given the known treated
share, which removes causalml's propensity model from the comparison.

The DR-learners cannot be compared directly. causalml rotates three folds,
fits each effect model on a third of the data and averages three, and
calls `predict` on its outcome models, so they must be regressors; ours
uses two folds and classifier probabilities. Their predictions correlate
only about 0.5, as two noisy but valid designs would. The test instead
places our pseudo-outcome in causalml's fold layout and requires causalml's
predictions exactly, which checks the formula, and requires our design to
rank the true effect at least as well as causalml's, give or take 0.05.

causalml 0.18 ships wheels for Python 3.11 and 3.12 only and fails on
import under scikit-learn 1.10, so it cannot share `.venv`. The tests run
in a gitignored `.venv-reference` on Python 3.12 with the result lock, and
are skipped anywhere causalml is missing, CI included. The unused
`scikit-uplift` was removed from the `reference` extra.

## 2026-12-13 — Hillstrom power analysis by subsampling, without intervals

`scripts/run_hillstrom_power.py` draws 5,000, 10,000 and 20,000 customers
without replacement and scores each draw as the main Hillstrom script
does; at the full 42,693 it uses the whole sample, so those rows reproduce
the main run exactly. The draws share customers, about half of them at
20,000 and all of them at full size, where only the split differs, so the
spread across draws understates the spread across real experiments. The
detectability verdicts are therefore optimistic, and as for the Hillstrom
splits no interval or p-value is reported.

The README's sample-size table gives the smallest size from which a gap is
detectable at every larger size run, because the grid is noisy and a
single passing size can be followed by a failing one.

## 2026-12-13 — Unused synthetic column dropped

`incremental_top_30pct` was computed for every synthetic row and never
summarised or quoted. It was dropped rather than reported: Qini area
already measures the ranking, and the Hillstrom section is where
incremental visits at a depth feed a targeting decision.

## 2026-12-14 — Synthetic benchmark rerun on two other base models

Every learner used the same untuned gradient-boosted trees, so an ordering
between learners could have belonged to that model. `run_base_models.py`
reruns the 5 scenarios and 20 seeds with logistic and ridge regression
("linear") and with random forests of 200 trees and at least 50 customers
per leaf ("forest"). Linear was chosen because it is the model the
S-learner's bad reputation comes from, forest because it is a different
flexible family; deeper boosting would only have tested capacity within
one family. The leaf size keeps forest probabilities off 0 and 1; it is a
setting chosen once, not tuned.

Each base model's 50 comparisons are a Holm family of their own. The
question per base model is the same one the main table answers, so each
is corrected the same way; pooling all three into a family of 150 would
make every finding harder to claim because more models were tried.

The result changed the README's conclusions. Beating the response model,
the leak, and the two nulls hold on every base model. The S-learner's
strength, the X-learner trailing on unbalanced arms, and the absence of
any surviving gap between uplift learners all belong to boosting: on
linear models the S-learner ranks almost exactly as the response model does,
and on forests the X-learner leads on unbalanced arms with every gap
surviving the correction. The README's stated mechanism for the
S-learner's failure was also wrong. The treatment term is not dropped:
on the first seed of the baseline its coefficient is 0.57 per unit of
treatment, 0.29 per standard deviation against 0.59 for the largest
feature. A shared logit shift ranks customers by baseline conversion, so
the S-learner's ranking correlates 0.9999 with the response model's.

Linear X- and DR-learners score highest of all, because the generator's
effect is linear on the probability scale apart from one interaction
term. The README says so rather than presenting it as a finding about
linear models.

Passing a random forest exposed a latent bug: the learners chose their
default with `model or default()`, and an unfitted forest raises when
asked for its truth value. They now test for None.

## 2026-12-14 — Base-model check extended to Hillstrom

`run_hillstrom_base_models.py` runs the same linear and forest base models
on the 20 Hillstrom splits. Only boosting is in the main section's
headline that all four uplift learners beat the response model on every
split: on linear models the S-learner collapses as it does on synthetic
data, ahead on 6 of 20, and on forests the DR-learner is ahead on 16 and
trails the S- and X-learners on every split. The leak, and profit ranking
the learners differently from Qini, hold on all three. As in the main
Hillstrom section, the splits share customers, so the comparison is split
counts, not tests.

Linear T-, X- and DR-learners have the highest mean Qini areas on
Hillstrom too. The synthetic section had put their lead down to the
generator; Hillstrom shows that is not the whole story, and the README now
says both.

Two changes to the base models came with it, and the synthetic base-model
results were regenerated for both:

- The linear models standardise their features first. Hillstrom's
  purchase history runs to $3,346 beside 0/1 flags, and without scaling
  the penalty would fall unevenly across features. One definition of
  linear serves both datasets; synthetic features are already unit
  variance, so every number the README quotes held to its rounding.
- The forests predict serially. In parallel, scikit-learn sums the trees'
  predictions in the order the threads finish, so the last bits vary
  between runs. Hillstrom's many identical customers tie on predicted
  uplift, those bits decided the tie order, and a committed split did not
  reproduce: Qini areas moved in the third decimal. Fitting stays parallel,
  since every tree is seeded. A test checks that repeated predictions are
  identical on tied data, which a plain parallel forest fails.

## 2026-12-14 — Forest results depend on the platform

The first CI run of the base-model tests failed: refitted on Linux on
x86, the forest seed and split differed from the committed results,
produced on macOS on Apple silicon. Spearman moved in the fourth decimal
and one Hillstrom Qini area by 0.5. The libraries are not the cause: the
same tests pass on macOS with CI's exact versions (scikit-learn 1.10.0,
numpy 2.5.5, pandas 3.1.2). The boosted and linear refits matched on
Linux under scikit-learn 1.10; on Python 3.10, where CI gets 1.7.2, the
boosted ones did not.

The tests that refit a committed run now skip off the lock, and the forest
ones also skip unless the operating system and processor match those in
the run's environment record. Skipping was chosen over a tolerance: a
tolerance loose enough for 0.5 on a Qini area would no longer catch a
change in the code. The platform stays recorded rather than enforced
for runs, so results can still be regenerated anywhere; the README now
says the forest numbers may differ off macOS.

## 2026-12-14 — A manual job regenerates the results on three platforms

`.github/workflows/regenerate.yml` reruns each of the six results scripts
under the lock on Linux, macOS and Windows, one job per script and
platform, all in parallel. A compare job per platform then runs
`scripts/compare_results.py` against the committed files and the README
check against the regenerated ones.

- Started by hand only. The synthetic power run takes hours, and nothing
  in a push changes what the lock produces on another platform.
- Python 3.14, the version the lock was produced on, everywhere.
- A file reproduces when its shape matches and every number agrees to a
  relative 1e-12, the tolerance the reproduction tests use. Environment
  records are left out, since they differ in Python and platform by
  design; the README check holds their library versions to the lock.
- Any difference fails the run, on every platform. Linux is expected to
  fail while its forest numbers differ, so a red run there says nothing
  new until its summary is read; the strict rule was chosen so that any
  new difference shows rather than being absorbed by a known one.
- macOS on Apple silicon should reproduce the committed files exactly,
  which tests the job itself: a difference there points at the job or the
  runner, not at the platform.

## 2026-12-15 — First regeneration: what differs off this machine

Run 49487735949 regenerated all six scripts on all three runners in an
hour and a half. Every file outside the base-model check reproduced
exactly everywhere: the synthetic benchmark, Hillstrom, both power runs
and the A/B estimate. Linux and Windows agreed with each other on every
file, so the differences below follow the processor, not the operating
system.

- Forests on x86 differ in nearly every row of the three base-model
  files: up to 3.8 on a single synthetic qini_vs_oracle and 17 on a
  Hillstrom profit. None of the 50 synthetic forest comparisons crosses
  0.05 after Holm, and the README check fails on one number only, the
  Hillstrom forest DR-learner Qini area (29.72 against 29.8 quoted).
- Linear models on Hillstrom differ in 9 of 140 rows by at most 0.00095
  of a Qini area, on all three runners, macOS included, and identically
  on each. Rerun on the machine that produced them, the committed results
  reproduce exactly, so the macOS control caught a machine difference
  rather than a fault in the job. The synthetic linear runs reproduce
  everywhere. The refit test uses split 2, which is not among the
  affected splits (5, 14, 15, 17, 18, 19), so its guard stands.

The committed results and the README stay as produced on macOS on Apple
silicon, which the README states. Under the fail-on-any-difference rule
the job failed on every platform for these known reasons, including the
macOS control, which left a red run saying nothing; the next two entries
change that.

## 2026-12-15 — Regeneration judged on conclusions, not rows

The regenerate job now fails only when a conclusion changes.
`scripts/compare_conclusions.py` checks, row by row and matched on their
identifying columns, that each comparison in the three comparison files
keeps its significance after Holm, that each significant one keeps its
direction, and that each gap in the two power summaries keeps its
detectable verdict. The README check, run on the regenerated results,
covers every number the README quotes. The row comparison still runs and
appears on the summary page, but no longer fails the run.

- Direction is checked only where a comparison is significant on both
  sides. On x86 one forest comparison that is not significant
  (constant_effect, x-learner minus t-learner, p_holm 1.0) changes sign,
  and the sign of a null difference is not a finding.
- No tolerance on averages beyond the README's: the averages the project
  relies on are the ones it quotes, and those are held to their quoted
  precision. A bug that moves single runs but no quoted number or verdict
  is reported, not failed; that is the cost of this rule.
- Libraries in this area (causalml, EconML) test the same way: estimates
  against the truth within a tolerance, never against numbers stored from
  another machine.

On the first run's files, all 375 conclusions match on all three
platforms, and the README check fails only on the forest mean below.

## 2026-12-15 — Forest means in the Hillstrom table allowed 0.1

On x86 the five Hillstrom forest means move by up to 0.086, and the
DR-learner's crosses a rounding boundary (29.80 to 29.72, quoted 29.8);
the X- and T-learners' sit within 0.02 of one. Fixing the one cell would
leave the next to fail on other hardware, and quoting the column in whole
numbers would lose the decimal that separates the T- and X-learners. The
README check instead allows those means 0.1, the README states that
allowance under the table, and the check ties the stated figure to the
constant. The counts of splits won stay exact, as do the boosted and
linear columns. With it, the README check passes on all three platforms.

## 2026-12-16 — Uplift forest added, on the ED criterion

`uplift/trees.py` adds an uplift tree and an uplift random forest, written
from their definitions like the meta-learners. A split is chosen to
maximise the Euclidean distance between treated and control conversion
rates (Rzepakowski and Jaroszewicz 2012), with causalml's shrinkage,
normalisation and minimum-size rules term for term. Euclidean distance was
chosen over KL divergence and DDP: it is bounded and symmetric, so a leaf
with a conversion rate near zero cannot dominate the gain as it can under
KL, and unlike DDP it weighs each side of a split by how many customers it
holds. causalml itself defaults to KL, so the criterion is one of two
departures from its defaults; the other is 100 trees rather than 10, so
that the forest's average is not itself noisy.

Splits are searched over at most 255 quantile bins per feature, as
scikit-learn's histogram boosting does, rather than between every pair of
distinct values. On features with fewer distinct values the thresholds are
the same, and `tests/test_reference.py` requires a tree on such data to
match causalml's to 1e-12 at depths 1, 3 and 5. On continuous synthetic
data the forest must rank the true effect at least as well as causalml's,
give or take 0.05; it does, and fits about three times faster.

Only the forest is benchmarked. A single tree of depth 3 is a coarse
ranking whose value is that it can be read, which a benchmark of rankings
does not use, and it would add six comparisons per scenario to the Holm
family. `UpliftTree` is a full learner, so
adding it later as a diagnostic is one entry in `DIAGNOSTICS`.

## 2026-12-16 — Uplift forest left out of synthetic power and the base-model check

At the synthetic power sizes one forest fit takes 0.6, 1.0, 2.5, 9.0 and
43 seconds; at 100 fits per size that adds about an hour and a half to a
run that already takes most of one. The forest is fitted on Hillstrom's
power subsamples, which are smaller, and its synthetic cells in the
README's sample-size table are dashes. `scripts/run_power.py` names it in
`LEFT_OUT`.

It has no base model to swap, so `uplift/registry.py` separates
`BASE_MODEL_LEARNERS` from `LEARNERS` and the base-model runs fit only the
former. The base-model check compares boosting with the other two over
the same learners: its boosting rows come from the main results without
the forest, and its comparisons are Holm-corrected as a family of 50, as
on the other base models, rather than read from the synthetic section's
family of 75. Corrected p-values in that family are no larger, and the
same nine comparisons survive.

## 2026-12-16 — Holm family grows from 50 to 75 with the uplift forest

Adding a learner adds five comparisons per scenario, and the family is
still every comparison the README draws findings from. Every meta-learner
p-value below 1 rose, none across 0.05: X over T on the baseline moved from 0.06
to 0.089, and the uplift learners' leads over the response model still
survive in 9 of 12 cases, now 11 of 15 with the forest. The forest
survives over the T-learner on the baseline (0.021) and on unbalanced arms
(0.015), and over the X-learner on unbalanced arms (0.003); over the
DR-learner on unbalanced arms it misses at 0.053. No meta-learner number
changed: their rows are identical to the previous run.

On Hillstrom the forest has the highest mean Qini area (50.5) and mean
profit (104.1), and leads the S- and X-learners on 12 and 11 of 20
splits. The README's "at least twice the incremental visits" no longer
held (294.8 against 148.4) and now reads "nearly twice"; it is not
machine-checked, which is how it would have gone stale.

## 2026-12-16 — Project scoped to marketing and advertising

The benchmark is now specifically about marketing and advertising uplift:
which methods a marketing team can trust, the "likely to buy" response
model as the mistake to avoid, and how large a test campaign must be. The
methods and results are unchanged; what changed is who the README is
written for and what is in scope.

- The README opens on campaigns, ads and discounts, and a summary, "What
  this tells a marketing team", restates three findings from later
  sections. It is held to the rule every section is held to: each number
  is recomputed from the results by `scripts/readme_marketing.py`, which
  reuses the other sections' loaders, so the summary cannot drift from the
  sections it summarises.
- The sample-size section reads its table as the questions a test
  campaign answers. The sizes it quotes there are computed once, in
  `readme_power.campaign_sizes`, and the summary uses the same values.
- Scope states two limits as deliberate: 0/1 outcomes only (2026-10-11),
  and one campaign against none, not a choice between several offers.
- `docs/USING_ON_YOUR_CAMPAIGN.md` explains how to apply the learners to a
  team's own test. It quotes no results, pointing to the README instead,
  so it has nothing to drift; `tests/test_campaign_guide.py` runs its code
  blocks in order on synthetic data, so the code cannot drift either.

## 2026-12-16 — Tick Size Pilot feasible, but outside the marketing focus

The Open list carried the Tick Size Pilot, a randomised US equity
tick-size experiment run from 2016 to 2018, as a candidate second real
dataset. A spike found it feasible. It is dropped because the project is
now a marketing and advertising uplift benchmark, and which small-cap
stocks a wider tick changes says nothing about which customers a campaign
should contact.

What the spike found:

- Assignment. FINRA's assignment file is free: 2,396 stocks, 1,199 in
  control and about 400 in each test group. The randomisation was
  stratified, and it checks out: within each of the 21 strata the test
  groups got equal counts, and the treated share runs from 0.44 to 0.52.
- Outcomes. FINRA's monthly Appendix B.I files are public from April
  2016, about 410 MB compressed per month, with the NBBO and effective
  spread for each stock.
- Attrition. Mergers and delistings removed 12 to 14% of each group,
  balanced across groups, and 59 test stocks moved to control after
  falling below $1.
- Result. Group 1 against control, September 2016 to March 2017, on a
  0/1 outcome: uplift of +0.84 for stocks quoting under 2 cents, +0.68 at
  2 to 5 cents, −0.02 at 5 to 10 cents and −0.11 over 10 cents, with
  standard errors of 0.03 to 0.05. The effect is largely mechanical,
  driven by the spread a stock had before the pilot. Half-month reruns
  reproduced the pattern, and individual 0/1 labels agreed for 74% of
  stocks.
- Terms. FINRA's site terms restrict use to non-commercial purposes and
  bar robots and derivative databases, so the data could not have been
  committed.

## 2026-12-16 — Second regeneration: the uplift forest does not depend on the processor

Run 49738263231 regenerated every script on all three runners after the
uplift forest was added, in 91 minutes, nearly all of it the synthetic
power run on Windows. Every file the forest appears in (the synthetic
results and comparisons, Hillstrom, its stability file and Hillstrom
power) reproduced exactly on Linux and Windows on x86 as well as on
macOS. Its split gains take logarithms in the normalisation term, which
could have differed in the last bit between processors and flipped a
near-tie split; on this data none did. The Holm p of 0.053 for the
forest over the DR-learner on unbalanced arms, the comparison nearest
the line, is therefore the same on every platform.

The only differences were the kinds the first run found: the base-model
random forests on x86 (largest 3.84 on a synthetic qini_vs_oracle, 17.2
on a Hillstrom profit), and on macOS 9 Hillstrom base-model rows by at
most 0.00095 of a Qini area. No conclusion changed on any platform,
the README check passed on all three, and the marketing summary and
campaign paragraph, added after the run started, pass against the Linux
and Windows results too. No new allowance was needed.

## 2026-12-16 — Uplift trees refuse missing feature values

Writing the campaign guide showed that the uplift tree and forest
accepted NaN in X without complaint. Binning has no place for it: a NaN
became a cut point of its own and sorted into an arbitrary bin. Both now
raise on missing or infinite values, when fitting and when scoring, as
the learners already raise on an outcome that is not 0/1. The
meta-learners' gradient-boosted models handle missing values themselves
and are left alone. Neither dataset has any, so no result changed; the
guide tells readers to fill them.

## 2026-12-16 — Criteo added as a second real dataset

Criteo's uplift dataset (v2.1) is the standard public advertising uplift
experiment: 13,979,592 users from advertisers' tests in which ads were
withheld at random, 85% eligible for ads. A spike found it usable with
conditions, and `uplift/criteo.py` and `scripts/run_criteo.py` add it.

- **Source and licence.** CC BY-NC-SA 4.0, so it is not committed. Criteo's
  own link (go.criteo.net) returns 404; the loader downloads Criteo's
  Hugging Face copy, which needs no login, and refuses it unless its
  SHA-256 matches the one Hugging Face publishes. A failed or altered
  download never reaches the cache.
- **Outcome.** `visit`. Conversion fires for about 0.3% of users, which
  leaves too few converters in a held-out control arm. `exposure` (whether
  an ad was shown) happens after assignment and only in the treated arm,
  so it is neither feature nor outcome.
- **A fixed draw of 1,000,000 users.** At that size one split fits every
  learner in about 46 seconds, 28 of them the uplift forest, and the run
  takes 17 minutes. All 14 million would take many hours for 20 splits,
  and the draw already holds about 150,000 held-back users. The A/B
  result uses every user.
- **Duplicates kept.** The spike suggested removing the 11.8% of rows that
  duplicate another exactly. They are 95.4% treated and none visited, so
  removing them would cut the treated share to 0.82 and inflate the
  effect. They are distinct users who share a feature profile: rows that
  share features but not outcomes are treated at 0.848, as the
  randomisation intends.
- **Balance is measured, not assumed.** Criteo pooled several advertisers'
  tests. `criteo_balance.csv` records a classifier predicting treatment
  from the features: held-out AUC 0.510, against 0.500 on shuffled labels.
  The treated share varies slightly with the features, which the X- and
  DR-learners, built on one known share, do not allow for; the README
  says so.
- **No profit.** Criteo publishes no costs, and Hillstrom's invented email
  costs would mean nothing for display ads, so the Criteo files carry Qini
  area and incremental visits only.
- **Not in the power or base-model runs.** Both answer their question on
  the synthetic data and Hillstrom already; adding Criteo would multiply
  its run time for no new question.

The result changed the README's headline. On Criteo the response model
ranks within the uplift learners' range (mean Qini area 928.8, against
872.7 to 956.5), and its control-only version scores nearly the same, so
the leak does not explain it: the users likeliest to visit anyway are
also those the ads move most. On Hillstrom the same model ranks worst. The
summary therefore no longer says "don't target the customers most likely
to buy" but "don't assume they are the ones a campaign moves": only a
test with a held-back group tells the two cases apart. The T-learner
trails on Criteo, as it does on unbalanced synthetic arms, where one arm
is equally small.

`scripts/readme_criteo.py` checks the new section the way the Hillstrom
section is checked, and the marketing summary's Criteo claim with it. A
test refits one committed split of the boosted learners; it runs only
under the lock and when the file has been downloaded. The regenerate job
runs the Criteo script on all three platforms.

## 2026-12-16 — Third regeneration: Criteo reproduces on every platform

Run 49778834257 regenerated all seven scripts on all three runners after
Criteo was added. Every Criteo file (results, stability, A/B result and
balance check) reproduced exactly on Linux, macOS and Windows, so none of
its numbers depends on the processor; the 311 MB download, checked
against the pinned hash, succeeded on each. Every other file matched the
second run: exact everywhere but the known base-model differences. No
conclusion changed and the README check passed on all three.

Two macOS jobs were cancelled on the first attempt because GitHub could
not acquire a macOS runner ("not acquired by Runner of type hosted even
after multiple attempts"); they never started. Rerunning the failed jobs
on the same commit passed. A missing file counts as a changed conclusion
in the compare step, which is why a capacity failure turned the run red;
that is the intended strictness, and the rerun is the remedy.

## 2026-12-17 — Charts in the README

Three charts, each in a light and a dark version that the README picks by
the reader's GitHub theme: Qini curves on one split of each real dataset,
Qini area on every split, and how clearly one synthetic test shows each
gap against its size. `scripts/make_charts.py` draws them from `results/`
alone and fits nothing.

The curves needed data the results did not hold, only one area per
split. `run_hillstrom.py` and `run_criteo.py` now also write
`*_qini_curve.csv`: every learner's curve on the first split, read at
each percentage point contacted. The curves refit that split rather than
keep the scores `evaluate` computes, so `evaluate` and its six callers
are unchanged; the cost is one more fit of each learner, about a minute
on Criteo. Both runs were repeated under the lock: every existing results
file came out byte for byte the same, and a test holds the committed
curves to the per-split results at the 30% depth and at the endpoint.

matplotlib is an optional extra, not part of the lock, because no number
in the README depends on it. The committed charts record the version that
drew them (`CHARTS_MATPLOTLIB`) and a test redraws and compares them byte
for byte under that version only. matplotlib names each clip region by
hashing its corners at full precision, and a newer numpy and pandas
changed those ids with nothing drawn differently; the script numbers the
ids in order of appearance, so the files depend only on what is drawn.

The three series colours pass the palette check against both GitHub
backgrounds. Orange and aqua are below 3:1 contrast on white, so every
series also has a legend entry or a row label. The alt text and captions
carry no digits and so add no claims to the README check; what they say
was checked against the drawn charts.

## 2026-12-17 — README split into three documents

The README had grown to 829 lines, most of them evidence a marketing
reader does not need first. It now holds the opening, the marketing
summary with the Qini-curve and sample-size charts, a list of the
evidence, the quick start, Scope and Licence: about 200 lines.
`docs/RESULTS.md` holds the five results sections, moved word for word
apart from chart paths and cross-references, and `docs/REPRODUCING.md`
the lock, the skipped tests, regeneration, the charts and the
cross-platform record that "Running it" used to carry.

The README check now reads each section from the document that holds it:
the marketing summary from the README, every other section from
RESULTS.md. Each section checks exactly as many numbers as before the
move, and every line of the old README is in one of the three documents
except the cross-references that had to change. Splitting the prose
further, or shortening it, was left for later: every sentence with a
number is tied to a check, so shortening is slow work, and the split
alone brings the README to a quarter of its length.

## 2026-12-18 — Criteo sample sizes, from separate tests

The README's sizing for a 1-point lift came from synthetic data alone.
Hillstrom could not test it: its 42,693 customers only stretch to draws
that overlap, so their spread understates how much separate experiments
differ. Criteo's 14 million users and its 1.03-point effect on visits
make a real test of it possible. `scripts/run_criteo_power.py` draws
tests at the five synthetic sizes, shuffling the users once per size and
cutting them into blocks, so no user is in two draws of one size. Twenty
draws of 1,280,000 would need 25.6 million users, so that size has the
ten that fit rather than overlapping draws; the text says so. Each draw
is split and scored as in the Criteo run, the uplift forest included,
and the 95% interval is kept because the draws are independent. The run
took 22 minutes.

Every ranking, the response model included, beats random from 320,000
users and at no smaller size, as the synthetic X- and DR-learners do on
the small effect; the synthetic S- and T-learners need 1,280,000. No
uplift learner beats the response model, and no two are told apart, at
any size up to 1,280,000, which fits the Criteo section's finding that
the response model ranks among the uplift learners there. The sizing
claim stands, and the README now says Criteo bears it out.

The sample-size table gains a Criteo column, checked like the others,
and the section a paragraph whose numbers each have a claim; those claims
fail if any ranking is detected below 320,000 or any gap beyond random
is detected at all. The sample-size chart gains a Criteo panel. A test
refits one committed draw of 20,000 for the boosted learners, under the
lock and with the data downloaded.

## 2026-12-18 — Fourth regeneration: curves and Criteo sample sizes reproduce

Run 50204608300 regenerated all eight scripts on all three runners after
the charts and the Criteo sample-size check were added. Both Qini-curve
files and the three Criteo sample-size files reproduced on Linux, macOS
and Windows, byte for byte but for one column: in the Criteo sample-size
summary, about 50 of the 105 p-values on Linux and on Windows differ in
the last digits, by at most 4e-16 (a relative 3e-14), which is
rounding in the t distribution. Every interval, effect-to-noise ratio
and verdict there is exact, so the sizes RESULTS.md quotes do not
depend on the processor. Every other file matched the third run: exact
everywhere but the known base-model differences, with the same largest
values (3.84, 17.2 and 0.00095). No conclusion changed in any of the 529
rows checked, and the README and RESULTS.md checks passed on all three.

The Criteo sample-size job took 24 minutes on Linux, 35 on macOS and 48
on Windows, so it did not lengthen the run: that took 90 minutes, set as
before by the synthetic sample-size run on Windows (89). The push CI for
the same commits redrew every chart under matplotlib 3.11.2 on Linux and
matched the committed SVGs byte for byte, on Python 3.12, 3.13 and 3.14;
on 3.10, where pip offers matplotlib 3.10.9 at most, that test skips as
intended.

## Open

Nothing open.
