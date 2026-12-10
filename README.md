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

20,000 individuals, 70/30 train-test split, averaged over three seeds.
`qini_vs_oracle` is Qini area as a fraction of the area achieved by ranking
on the true effect, so 1.0 is perfect ranking and 0 is no better than random.

| Scenario | Response | S-learner | T-learner | X-learner |
|---|---|---|---|---|
| Baseline (5pp effect, balanced arms) | 0.27 | 0.70 | 0.64 | **0.79** |
| Constant effect for everyone | −0.12 | 0.84 | 0.24 | 0.38 |
| Unbalanced arms (15% treated) | −0.04 | 0.49 | 0.46 | **0.52** |
| 25% sleeping dogs | 0.00 | **0.43** | 0.28 | 0.23 |
| Small effect (1pp) | 0.29 | 0.01 | 1.07 | 1.35 |

Reading these honestly:

**The response model is worse than useless for targeting.** In three of five
scenarios its Qini area is at or below zero, meaning targeting its top-ranked
customers captures no more incremental conversions than targeting at random,
and sometimes fewer. It ranks people by baseline conversion probability,
which is exactly the group that would have converted anyway.

**The X-learner leads where theory says it should**, on the baseline and with
unbalanced arms, but the margin over the S-learner on unbalanced arms is 0.03,
well inside seed-to-seed variation. Three seeds cannot support a claim that
one beats the other there.

**The S-learner is not the weak baseline it is usually described as.** It wins
on three of the five scenarios and has the lowest PEHE throughout. Its
reputation comes from regularised linear models dropping the treatment term;
with gradient boosting over a 5-percentage-point effect, that failure mode
does not appear.

**The small-effect row is a null result, not a win.** Ratios above 1.0 are not
a learner beating the oracle. With a 1-percentage-point effect the oracle's
own Qini area is 4.7 incremental conversions against a sampling standard
deviation of roughly 7, so the denominator is smaller than the noise and every
ratio in that row is division by noise. The correct conclusion is that at this
effect size and sample size nothing is measurable, and the normalised
coefficient should not be reported at all. Raw areas and a power calculation
are the honest output.

Full per-seed numbers are in `results/synthetic_results.csv`.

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

**The response model's Qini area is positive here, unlike on synthetic
data.** It is above zero on all 20 splits, where on synthetic data it sat
at or below zero in three of the five scenarios. The difference is in how
the data was built. The synthetic generator makes the features that drive
conversion disjoint from the features that drive the effect, by
construction: an adversarial setting in which ranking by likelihood to
convert carries no information about who the treatment changes. Real
customers have no such wall, and the people likeliest to visit anyway are
plausibly also among those an email moves, so ranking by response picks up
some uplift by accident. That is a plausible reading, not a tested one,
since the real data cannot show which features drive the effect. The
response model still captures the fewest incremental visits of any ranking,
and the synthetic result is the warning that the overlap it relies on
cannot be counted on.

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

Per-split numbers are in `results/hillstrom_results.csv`, the ranges in
`results/hillstrom_stability.csv` and the A/B result in
`results/hillstrom_ate.csv`.

## Running it

Python 3.10 or later. Developed on 3.14; CI runs 3.10, 3.12, 3.13 and 3.14,
so the declared floor is tested rather than assumed.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # 117 tests
python scripts/run_synthetic.py # the table above
python scripts/run_hillstrom.py # the Hillstrom section
```

The editable install matters: the tests import `uplift`, and bare `pytest`
without it will fail at collection.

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
