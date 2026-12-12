# Uplift modelling benchmark

Estimating who a treatment actually changes, and measuring when the estimate
can be trusted.

A standard A/B test returns one number: the average effect across everyone.
That number hides the thing a targeting decision needs, which is that most
populations contain people the treatment persuades, people who would have
converted regardless, people who never convert, and people the treatment
puts off. Uplift modelling estimates the effect per individual so those
groups can be separated.

The difficulty is that the per-individual effect is never observable. Each
person is either treated or not, so there is no ground truth to score
against, and uplift models are normally evaluated only on ranking quality.
**This repo adds a synthetic generator where the true per-person effect is
known exactly**, which makes estimation error measurable and turns "which
learner ranks best" into "which learner fails, when, and why".

## What is here

| Module | Contents |
|---|---|
| `uplift/dgp.py` | Synthetic randomised experiment with known individual effects |
| `uplift/learners.py` | S-, T- and X-learners, plus a response model as the comparison |
| `uplift/metrics.py` | Qini curve and area; PEHE and effect correlation as oracle metrics |
| `uplift/data.py` | Hillstrom email experiment loader |

The learners are written from their definitions rather than imported. The
response model is not an uplift model at all: it predicts who converts, which
is what gets built when nobody has thought about the difference, and showing
where it misleads is the most useful single result below.

## Results on synthetic data

20,000 individuals, 70/30 train-test split, averaged over 20 seeds. Each
seed draws a fresh population as well as a fresh split, so the seeds are
independent repetitions of the experiment. `qini_vs_oracle` is Qini area as
a fraction of the area achieved by ranking on the true effect, so 1.0 is
perfect ranking and 0 is no better than random. Bold would mark a learner
that beats every other learner in its row after the Holm correction
explained below; at this sample size none does. A dash marks a ratio that
does not exist, because the oracle has nothing to rank.

| Scenario | Response | S-learner | T-learner | X-learner |
|---|---|---|---|---|
| Baseline (5pp effect, balanced arms) | 0.26 | 0.66 | 0.56 | 0.69 |
| Constant effect for everyone | — | — | — | — |
| Unbalanced arms (15% treated) | 0.02 | 0.60 | 0.42 | 0.43 |
| 25% sleeping dogs | 0.04 | 0.31 | 0.19 | 0.24 |
| Small effect (1pp) | 0.28 | 0.15 | 0.52 | 0.64 |

The ratios say how good each ranking is, not whether two learners differ.
For that, the table below takes the difference in raw Qini area between two
learners scored on the same population and test set, averages it over the
20 seeds, and gives a 95% interval. Raw areas are used so that nothing is
divided by an oracle area that can sit near zero. It covers the three
scenarios where anything is measurable; the other two are nulls, explained
below.

Each difference also gets a paired t-test, and its p-value is
Holm-corrected across all 30 learner-against-learner comparisons in the 5
scenarios together, because the findings below are picked from all of them
at once. Uncorrected, about 1.5 of the 30 would fall below 5% by chance.
The last column is the corrected p-value, and a difference is claimed only
where it is below 0.05.

| Scenario | Comparison | Mean difference | Interval | Seeds ahead | Holm p |
|---|---|---|---|---|---|
| Baseline | T − S | −4.2 | ±4.8 | 7 of 20 | 1.00 |
| Baseline | X − S | 1.4 | ±3.7 | 12 of 20 | 1.00 |
| Baseline | X − T | 5.6 | ±3.2 | 14 of 20 | 0.03 |
| Unbalanced arms | T − S | −2.3 | ±1.9 | 6 of 20 | 0.38 |
| Unbalanced arms | X − S | −2.2 | ±1.6 | 5 of 20 | 0.21 |
| Unbalanced arms | X − T | 0.1 | ±1.4 | 11 of 20 | 1.00 |
| Sleeping dogs | T − S | −6.0 | ±4.3 | 6 of 20 | 0.19 |
| Sleeping dogs | X − S | −3.7 | ±4.6 | 6 of 20 | 1.00 |
| Sleeping dogs | X − T | 2.3 | ±2.6 | 14 of 20 | 1.00 |

Reading these honestly:

**The uplift learners beat the response model, but not because the
response model scores zero.** In the three measurable scenarios each uplift
learner captures more incremental conversions than the response model on
average, and 7 of those 9 differences survive the Holm correction; the T-
and X-learners' leads with sleeping dogs are the two that do not. The response model's ratio is
still positive, which needs explaining, because the features that drive
conversion and the features that drive the effect are disjoint by
construction. The cause is how it is fitted: it learns from everyone's
outcomes and ignores treatment, so the treated customers' outcomes leak
part of the effect into it. The benchmark tests this with a diagnostic:
the same model fitted on the control arm alone, which never sees a treated
outcome. It is not a targeting candidate, so it is left out of the tables
above and of the bold rule.

| Scenario | Control-only ratio | Response minus control-only | Interval | Seeds ahead |
|---|---|---|---|---|
| Baseline | −0.03 | 12.2 | ±2.0 | 20 of 20 |
| Unbalanced arms | −0.07 | 1.0 | ±0.5 | 16 of 20 |
| Sleeping dogs | −0.03 | 3.9 | ±2.0 | 17 of 20 |

Without the treated outcomes the ratio falls slightly below zero in all 3
scenarios, and all 3 gaps to the ordinary response model stay above zero
after a Holm correction across the leak comparisons. The gap, in raw Qini area as in the comparison table, is
largest on the baseline, where half are treated, and smallest when only
15% are treated, as a leak through the treated outcomes predicts. Ranking
purely on likelihood to convert captures nothing here; what the response
model gets, it gets through the leak.

**The X-learner does not lead where theory says it should.** It is designed
for unbalanced arms, and there it trails the S-learner on average, though
that gap does not survive the Holm correction. On the baseline it beats the
T-learner, the only gap between two uplift learners that survives the
correction in any scenario, and is indistinguishable from the S-learner. Three seeds had put it ahead on the
baseline; 20 seeds do not support that, which is the case for
running them.

**The S-learner is not the weak baseline it is usually described as.** It
has the lowest PEHE in every scenario, and the highest mean Qini area of
the three uplift learners on unbalanced arms and with sleeping dogs, though
none of those leads survives the Holm correction. Its reputation
comes from regularised linear models dropping the treatment term; with
gradient boosting over a 5-percentage-point effect, that failure mode does
not appear.

**The small-effect row is a null result.** With a 1-percentage-point effect
the oracle's own Qini area averages 8.5 incremental conversions per
experiment, with a standard deviation of 8.4 across seeds, so in any one
experiment the denominator is no larger than the noise and every ratio in
that row is division by noise. The 20 seeds together amount to 400,000
individuals, which is why the pooled ratios look tidier than any single
experiment could; they do not show that a 20,000-person experiment can
measure this effect. One of its six paired intervals excludes zero on its
own, and it does not survive the Holm correction.

**The constant-effect row is a null by construction.** When everyone's
effect is the same there is nothing to rank: every ordering captures the
same gain, so the oracle's Qini area is zero in expectation and what is
observed is noise. It averages 0.2 with a standard deviation of 6.4. A
ratio against that would measure the noise, so the table shows none. The
raw areas say the same: all 6 of this scenario's paired intervals between
learners span zero.

Full per-seed numbers are in `results/synthetic_results.csv`, the paired
comparisons for every scenario in `results/synthetic_comparisons.csv`, and
the control-only gap for every scenario in `results/synthetic_leak.csv`.

## Results on Hillstrom

**At the illustrative costs used here, targeting everyone maximises
incremental visits but minimises profit, and it does so on all 20 splits.**
Mailing every customer produces on average at least twice the incremental
visits of any model's top 30%, and loses money doing it, because most of those emails go
to people whose behaviour they do not change.

The data is Kevin Hillstrom's email experiment, restricted to the women's
email against no email: 42,693 customers, 50.1% treated, with a website
visit in the following two weeks as the outcome and an overall visit rate
of 12.9%.

**The plain A/B result comes first.** On the full sample the email raised
the probability of a visit by **0.0452 (95% CI ±0.0063)**. The interval is
far from zero, so there is a real average effect for a model to find
heterogeneity in. It says nothing about who that effect comes from, which
is the question the rest of this section asks.

Learners are fitted on 70% of customers and scored on the held-out 30%,
repeated over 20 train/test splits. Qini area here is raw (incremental
visits above random targeting, integrated over depth), not a fraction of
the oracle as in the synthetic table: real data has no oracle to divide by,
so the magnitudes are not comparable with that table, only the signs.

| Strategy | Targets | Qini area, range | Beats response | Incremental visits, mean | Profit, mean | Profit, range |
|---|---|---|---|---|---|---|
| Response model | Top 30% | 0.9 to 32.0 | — | 113.0 | 34.4 | −73.0 to 99.9 |
| S-learner | Top 30% | 35.4 to 60.3 | 20 of 20 | 145.6 | 99.1 | 55.9 to 147.4 |
| T-learner | Top 30% | 36.1 to 61.3 | 20 of 20 | 146.3 | 100.0 | 35.2 to 153.4 |
| X-learner | Top 30% | 40.3 to 62.9 | 20 of 20 | 143.9 | 94.2 | 49.1 to 155.1 |
| Target everyone | Everyone | — | — | 294.8 | −52.6 | −149.8 to 32.9 |

Targeting everyone has no Qini area because it ranks nobody, and Qini
measures a ranking. "Beats response" counts the splits on which a learner's
Qini area exceeds the response model's on the same test customers.

**All three uplift learners beat the response model on every split, and
the ordering among them is unresolved at this sample size.** Their Qini
ranges overlap almost entirely. Paired on the same test customers, the
X-learner is ahead of the S-learner on 10 of the 20 splits, ahead of the
T-learner on 14, and the S-learner is ahead of the T-learner on 15. That
last count leans one way, but the splits reuse the same customers, so they
are not independent results and the lean is not evidence that one learner
is better.

**The response model's Qini area is positive here, and the leak accounts
for it.** It is above zero on all 20 splits. As on synthetic data, the
response model learns from everyone's outcomes and ignores treatment, so
with half the customers emailed, the treated customers' outcomes leak part
of the effect into it. The same diagnostic tests this: fitted on the
control arm alone, the model's Qini area runs from −19.1 to 11.2 across
splits and is above zero on only 8 of the 20, while the ordinary response
model is ahead of it on all 20, by 18.3 on average. Ranking by likelihood
to visit without an email does no better than random targeting, so the
other possible explanation, that the customers likeliest to visit anyway
are also those an email moves, finds no support here. The response model
still captures the fewest incremental visits of any ranking in the table.

**Profit ranks the learners differently from Qini.** The T-learner has the
highest mean profit of the three while trailing the S-learner on Qini in
most splits. Profit reads the curve at one depth, the top 30%, while Qini
integrates over every depth, so a learner can be best at one cut-off and
worse across the rest. The profit gaps between the three learners are well
inside their split-to-split ranges, so profit does not settle the ordering
either.

**The costs and values are invented.** Hillstrom publishes neither. At
$0.10 per email and $2.00 per visit, break-even is 0.05 incremental visits
per email sent; the average effect is 0.0452, so mailing everyone loses
money in expectation, and a model profits only by finding the customers
above that line. A value per visit of about $2.21 would bring mailing
everyone to break-even. The visits half of the headline does not depend on
these numbers; the profit half does. The profit columns show the shape of
the decision, not a forecast.

**What this cannot show.** Each customer was either emailed or not, so
their individual effect is never observed, and on real data there is no
PEHE, no effect correlation and no normalised Qini: only how rankings
compare with each other and with random targeting. Whether any learner
estimates individual effects accurately cannot be checked here. That is the
question the synthetic benchmark exists to answer.

Per-split numbers are in `results/hillstrom_results.csv`, the ranges
(including the control-only diagnostic) in `results/hillstrom_stability.csv`
and the A/B result in `results/hillstrom_ate.csv`.

## Running it

Python 3.10 or later. Developed on 3.14; CI runs 3.10, 3.12, 3.13 and 3.14,
so the declared floor is tested rather than assumed.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # 187 tests
```

The editable install matters: the tests import `uplift`, and bare `pytest`
without it will fail at collection.

Regenerating the results needs the exact library versions they were
produced with, because a different scikit-learn fits different models and
shifts every number. The run scripts stop until the installed versions
match `requirements-results.txt`:

```bash
pip install -r requirements-results.txt
python scripts/run_synthetic.py # the synthetic section
python scripts/run_hillstrom.py # the Hillstrom section
```

The lock needs Python 3.12 or later, because its numpy and scipy do; it
was produced on 3.14. Each run records the library versions, Python and
operating system in `results/*_environment.csv`, and the README check fails
if those records stop matching the lock. Python and the operating system
are recorded but not enforced, so results can be regenerated on Windows,
macOS or Linux; whether they then match to the last digit is untested.

Hillstrom downloads on first run to `data/raw` and is not committed.

## Scope

Everything here assumes randomised assignment. None of these learners
corrects for confounding, and applying them to observational data (ad
exposure logs, self-selected enrolments) produces confident nonsense. The
Qini definition used is stated in `uplift/metrics.py`, because several
incompatible ones circulate and comparing numbers across implementations
without checking which is in use is a common error.

Not included: propensity-score methods, difference-in-differences,
instrumental variables, or anything else aimed at observational data.
