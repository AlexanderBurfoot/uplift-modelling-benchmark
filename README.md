# Uplift modelling benchmark for marketing

Which customers a campaign actually changes, and when a model's answer can
be trusted.

A test campaign (an email, an ad, a discount, sent to some customers and
held back from others) returns one number: the average lift. That number
hides what a targeting decision needs. Most customer bases contain people
the campaign persuades, people who would have bought anyway, people who
never buy, and people the campaign puts off. Uplift modelling estimates
the effect customer by customer, so the campaign can go where it changes
behaviour rather than to everyone.

The difficulty is that a customer's own effect is never observable. Each
customer was either contacted or not, so there is no ground truth to score
against, and uplift models are normally judged only on how they rank.
**This repo adds a synthetic generator where every customer's true effect
is known exactly**, which makes estimation error measurable and turns
"which method ranks best" into "which method fails, when, and why". It
answers three questions a marketing team has to settle before trusting an
uplift model: which methods hold up, why the usual "likely to buy" model
cannot be trusted untested, and how large a test campaign has to be.

## What this tells a marketing team

**Don't assume the customers most likely to buy are the ones a campaign
moves.** The usual shortcut is a "likely to buy" model: rank customers by
how likely they are to convert and contact the top of the list. That
ranks the wrong thing whenever the customers likeliest to buy would mostly
buy anyway, and whether they would differs from one campaign to the next.
On Hillstrom's email experiment, contacting the top 30% by likelihood to
visit brought 113.0 incremental visits on average, against 142.8 to 148.4
for the five uplift learners. What it did capture came through a leak: it
is fitted on contacted and uncontacted customers together, so the
contacted customers' responses carry part of the effect into it. Fitted
on the uncontacted customers alone, it beats random targeting on only 8 of
the 20 splits. On Criteo's advertising experiment the same model ranks
about as well as the uplift learners, with a mean Qini area of 928.8
against their 872.7 to 956.5, and without the leak: there the users
likeliest to visit anyway were also, in the main, those the ads moved
most. Only a test with a held-back group tells the two cases apart.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/qini-curves-dark.svg">
  <img alt="Qini curves on one train-test split of each dataset: incremental visits against the share of customers contacted, for the five uplift learners, the response model and random targeting." src="docs/charts/qini-curves-light.svg">
</picture>

*Incremental visits as more customers are contacted, in the order each
model ranks them, on one train-test split of each dataset. The higher a
curve rises above the dashed line, the earlier the model found the
customers the campaign moves. One split is noisy; the Hillstrom and Criteo
sections below use all of them.*

**Size the test campaign for the decision.** In a campaign that lifts
conversion by 5 points on average, a test of 20,000 customers is enough
for the S-, X- and DR-learners to beat random targeting reliably, and
80,000 for all four meta-learners to beat the response model. A 1-point
lift needs roughly 25 times as many customers. Hillstrom's email lifted
visits by 4.5 points, and with 10,000 customers no learner reliably beat
random. Telling two uplift methods apart takes far more: 320,000
customers at the earliest, and some pairs were never told apart up to
1,280,000.

**No method is best on every model.** Which uplift learner ranks customers
best depends on the prediction model it is built on, so a benchmark on one
model cannot name a winner. On gradient-boosted trees none of the 18
comparisons between two meta-learners survives the correction for multiple
comparisons; on random forests the X-learner leads when few customers are
treated; on linear models the S-learner ranks customers almost exactly as
the response model does. What holds on all three is that the uplift
learners, the linear S-learner apart, rank better than the response model
on average.

The sections below give the evidence.
[Using this on your own campaign](docs/USING_ON_YOUR_CAMPAIGN.md) shows
how to apply the methods to a team's own test: the data needed, running
the learners, reading the Qini curve and choosing how many to contact.

## What is here

| Module | Contents |
|---|---|
| `uplift/dgp.py` | Synthetic randomised experiment with known individual effects |
| `uplift/learners.py` | S-, T-, X- and doubly robust (DR) meta-learners, plus a response model as the comparison |
| `uplift/trees.py` | Uplift tree and uplift forest, split on the gap between treated and control conversion rates |
| `uplift/registry.py` | Which learners each run fits |
| `uplift/metrics.py` | Qini curve and area; PEHE and effect correlation as oracle metrics |
| `uplift/data.py` | Hillstrom email experiment loader |
| `uplift/criteo.py` | Criteo advertising experiment loader |
| `docs/USING_ON_YOUR_CAMPAIGN.md` | Applying the learners to a team's own test campaign |
| `docs/charts/` | The charts below, drawn from `results/` by `scripts/make_charts.py` |

The learners are written from their definitions rather than imported, and
`tests/test_reference.py` checks them against causalml's implementations:
the T- and X-learners agree with causalml's to the last digit, and the
DR-learner's pseudo-outcome reproduces causalml's predictions exactly when
placed in causalml's fold layout, and a single uplift tree grows the same
splits and leaf values as causalml's on discrete features. The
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

| Scenario | Response | S-learner | T-learner | X-learner | DR-learner | Uplift forest |
|---|---|---|---|---|---|---|
| Baseline (5pp effect, balanced arms) | 0.26 | 0.66 | 0.56 | 0.69 | 0.69 | 0.76 |
| Constant effect for everyone | — | — | — | — | — | — |
| Unbalanced arms (15% treated) | 0.02 | 0.60 | 0.42 | 0.43 | 0.46 | 0.64 |
| 25% sleeping dogs | 0.04 | 0.31 | 0.19 | 0.24 | 0.26 | 0.31 |
| Small effect (1pp) | 0.28 | 0.15 | 0.52 | 0.64 | 0.56 | 0.69 |

The ratios say how good each ranking is, not whether two learners differ.
For that, the table below takes the difference in raw Qini area between two
learners scored on the same population and test set, averages it over the
20 seeds, and gives a 95% interval. Raw areas are used so that nothing is
divided by an oracle area that can sit near zero. It covers the three
scenarios where anything is measurable; the other two are nulls, explained
below.

Each difference also gets a paired t-test, and its p-value is
Holm-corrected across all 75 learner-against-learner comparisons in the 5
scenarios together, because the findings below are picked from all of them
at once. Uncorrected, on average 3.75 of the 75 would fall below 5% by
chance. The last column is the corrected p-value, and a difference is claimed only
where it is below 0.05.

| Scenario | Comparison | Mean difference | Interval | Seeds ahead | Holm p |
|---|---|---|---|---|---|
| Baseline | T − S | −4.2 | ±4.8 | 7 of 20 | 1.00 |
| Baseline | X − S | 1.4 | ±3.7 | 12 of 20 | 1.00 |
| Baseline | X − T | 5.6 | ±3.2 | 14 of 20 | 0.089 |
| Baseline | DR − S | 1.2 | ±3.4 | 11 of 20 | 1.00 |
| Baseline | DR − T | 5.4 | ±4.2 | 13 of 20 | 0.73 |
| Baseline | DR − X | −0.2 | ±3.1 | 10 of 20 | 1.00 |
| Baseline | Uplift forest − S | 4.0 | ±4.2 | 15 of 20 | 1.00 |
| Baseline | Uplift forest − T | 8.3 | ±4.0 | 16 of 20 | 0.021 |
| Baseline | Uplift forest − X | 2.6 | ±2.8 | 14 of 20 | 1.00 |
| Baseline | Uplift forest − DR | 2.9 | ±2.0 | 16 of 20 | 0.41 |
| Unbalanced arms | T − S | −2.3 | ±1.9 | 6 of 20 | 1.00 |
| Unbalanced arms | X − S | −2.2 | ±1.6 | 5 of 20 | 0.55 |
| Unbalanced arms | X − T | 0.1 | ±1.4 | 11 of 20 | 1.00 |
| Unbalanced arms | DR − S | −1.8 | ±1.7 | 6 of 20 | 1.00 |
| Unbalanced arms | DR − T | 0.5 | ±1.6 | 11 of 20 | 1.00 |
| Unbalanced arms | DR − X | 0.4 | ±1.8 | 11 of 20 | 1.00 |
| Unbalanced arms | Uplift forest − S | 0.4 | ±1.2 | 12 of 20 | 1.00 |
| Unbalanced arms | Uplift forest − T | 2.7 | ±1.2 | 16 of 20 | 0.015 |
| Unbalanced arms | Uplift forest − X | 2.6 | ±1.0 | 18 of 20 | 0.003 |
| Unbalanced arms | Uplift forest − DR | 2.2 | ±1.2 | 18 of 20 | 0.053 |
| Sleeping dogs | T − S | −6.0 | ±4.3 | 6 of 20 | 0.48 |
| Sleeping dogs | X − S | −3.7 | ±4.6 | 6 of 20 | 1.00 |
| Sleeping dogs | X − T | 2.3 | ±2.6 | 14 of 20 | 1.00 |
| Sleeping dogs | DR − S | −2.6 | ±6.4 | 7 of 20 | 1.00 |
| Sleeping dogs | DR − T | 3.4 | ±4.6 | 12 of 20 | 1.00 |
| Sleeping dogs | DR − X | 1.1 | ±3.6 | 12 of 20 | 1.00 |
| Sleeping dogs | Uplift forest − S | −0.1 | ±4.2 | 8 of 20 | 1.00 |
| Sleeping dogs | Uplift forest − T | 5.9 | ±3.6 | 16 of 20 | 0.15 |
| Sleeping dogs | Uplift forest − X | 3.6 | ±2.8 | 13 of 20 | 0.71 |
| Sleeping dogs | Uplift forest − DR | 2.5 | ±4.0 | 13 of 20 | 1.00 |

Reading these honestly:

**The uplift learners beat the response model, but not because the
response model scores zero.** In the three measurable scenarios each uplift
learner captures more incremental conversions than the response model on
average, and 11 of those 15 differences survive the Holm correction; the
leads of the T-, X- and DR-learners and the uplift forest with sleeping
dogs are the four that do not. The response model's ratio is still
positive, which needs explaining, because the features that drive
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

**The uplift forest has the highest ratios, but is told apart only from
the T- and X-learners.** The other four uplift learners are meta-learners: they
assemble an effect estimate from ordinary prediction models. The uplift
forest grows trees whose splits separate the treated and control
conversion rates directly, using the Euclidean-distance criterion of
Rzepakowski and Jaroszewicz as causalml implements it. It has the highest
ratio in 3 of the 4 rows that have one, and is level with the S-learner
with sleeping dogs. 3 of its 12 gaps to a meta-learner survive the
correction, all in its favour: over the T-learner on the baseline and on
unbalanced arms, and over the X-learner on unbalanced arms. Its lead over
the DR-learner on unbalanced arms falls just short, and it is never told
apart from the S-learner. It also has the lowest PEHE of the five uplift
learners in 4 of the 5 scenarios; the S-learner's is lower with a small
effect.

**The X-learner does not lead where theory says it should.** It is designed
for unbalanced arms, and there it trails the S-learner on average, though
that gap does not survive the Holm correction. On the baseline it leads the
T-learner on 14 of 20 seeds, but none of the 18 gaps between two of the
four meta-learners survives the correction in the three measurable
scenarios, that one included. Three seeds had put it ahead on the
baseline; 20 seeds do not support that, which is the case for running
them. On random forests instead of boosting it does lead on unbalanced
arms, which the base-model section below covers.

**The S-learner is not the weak baseline it is usually described as.** It
has the lowest PEHE of the four meta-learners in every scenario but the
constant-effect one, where the DR-learner's is slightly lower, and the
highest mean Qini area of the four on unbalanced arms and with sleeping
dogs, though none of those leads survives the Holm correction. Its
reputation comes from linear models, on which it ranks customers as the
response model does; with gradient boosting over a 5-percentage-point
effect, that failure mode does not appear. Its strength here belongs to
gradient boosting, though, as the base-model section below shows: on the
two other base models tried, it is not the S-learner that does well. Only
the uplift forest, which uses no base model, does better on PEHE outside
the small-effect scenario, and on mean Qini area with unbalanced arms.

**The DR-learner does not rescue the unbalanced case either.** It corrects
its outcome models with each observed outcome, weighted by 1/(e(1−e)),
which is 4 on balanced arms but about 7.8 at 15% treated, so its estimates
are noisiest exactly where the arms are unbalanced. Its ratio there is
0.46 against the S-learner's 0.60. On the baseline it is level with the
X-learner, and none of its gaps to another uplift learner survives the
Holm correction.

**The small-effect row is a null result.** With a 1-percentage-point effect
the oracle's own Qini area averages 8.5 incremental conversions per
experiment, with a standard deviation of 8.4 across seeds, so in any one
experiment the denominator is no larger than the noise and every ratio in
that row is division by noise. The 20 seeds together amount to 400,000
individuals, which is why the pooled ratios look tidier than any single
experiment could; they do not show that a 20,000-person experiment can
measure this effect. 2 of its 15 paired intervals between learners exclude
zero on their own, and neither survives the Holm correction. The
sample-size section below says how large an experiment this effect needs.

**The constant-effect row is a null by construction.** When everyone's
effect is the same there is nothing to rank: every ordering captures the
same gain, so the oracle's Qini area is zero in expectation and what is
observed is noise. It averages 0.2 with a standard deviation of 6.4. A
ratio against that would measure the noise, so the table shows none. The
raw areas say the same: all 15 of this scenario's paired intervals between
learners span zero.

Full per-seed numbers are in `results/synthetic_results.csv`, the paired
comparisons for every scenario in `results/synthetic_comparisons.csv`, and
the control-only gap for every scenario in `results/synthetic_leak.csv`.

## Results on Hillstrom

**At the illustrative costs used here, targeting everyone maximises
incremental visits but minimises profit, and it does so on all 20 splits.**
Mailing every customer produces on average nearly twice the incremental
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
| DR-learner | Top 30% | 24.6 to 63.3 | 20 of 20 | 142.8 | 92.0 | 41.7 to 160.4 |
| Uplift forest | Top 30% | 36.7 to 65.6 | 20 of 20 | 148.4 | 104.1 | 45.6 to 155.2 |
| Target everyone | Everyone | — | — | 294.8 | −52.6 | −149.8 to 32.9 |

Targeting everyone has no Qini area because it ranks nobody, and Qini
measures a ranking. "Beats response" counts the splits on which a learner's
Qini area exceeds the response model's on the same test customers.

**All five uplift learners beat the response model on every split, and
the ordering among them is unresolved at this sample size.** Their Qini
ranges overlap almost entirely. Paired on the same test customers, the
X-learner is ahead of the S-learner on 10 of the 20 splits, ahead of the
T-learner on 14, and the S-learner is ahead of the T-learner on 15. The
DR-learner is ahead of the S-learner on only 4 and of the X-learner on
only 3. The uplift forest has the highest mean Qini area, 50.5, but is
ahead of the S-learner on only 12 of the splits and of the X-learner on 11.
Those counts lean, but the splits reuse the same customers, so they are not
independent results and a lean is not evidence that one learner is better.
The four meta-learners here are all built on gradient-boosted trees; the
base-model section below shows which of their results survive other base
models.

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

**Profit and Qini do not rank the learners the same way.** The uplift
forest has the highest mean of both, but the highest profit of the five on
only 6 of the 20 splits. Among the four meta-learners, the T-learner has
the highest mean profit while trailing the S-learner on Qini in most
splits. Profit reads the curve at one depth, the top 30%, while Qini
integrates over every depth, so a learner can be best at one cut-off and
worse across the rest. The profit gaps between the five learners are well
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
(including the control-only diagnostic) in `results/hillstrom_stability.csv`,
the Qini curves of the first split in `results/hillstrom_qini_curve.csv`
and the A/B result in `results/hillstrom_ate.csv`.

## Results on Criteo

**On an advertising experiment, ranking users by how likely they are to
visit works about as well as the uplift learners, and here that is not a
leak.** The users a "likely to buy" model puts first are not always the
wrong ones. Whether they are is a property of the campaign, and only a
test with a held-back group shows it.

The data is Criteo's uplift dataset, version 2.1, drawn from advertisers'
tests in which ads were withheld at random from some users: 13,979,592
users, 85.0% of them eligible for ads, with a visit to the advertiser's
site as the outcome and an overall visit rate of 4.7%. The features are
anonymised. Criteo pooled several advertisers' tests and subsampled the
data before release, so the rates and the size of the effect are not
those of one real campaign. It is licensed for non-commercial use only
(CC BY-NC-SA), downloads on first run and is not committed.

**The plain A/B result.** Across every user, ads raised the probability
of a visit by **0.0103 (95% CI ±0.0003)**.

Learners are fitted on a fixed random draw of 1,000,000 users, on 70% of
them and scored on the held-out 30%, repeated over 20 splits as on
Hillstrom; fitting every learner 20 times on all of them would take many
hours. Profit is left out: Criteo publishes no costs, and Hillstrom's
invented email costs would mean nothing for display advertising.

| Strategy | Targets | Qini area, range | Beats response | Incremental visits, mean |
|---|---|---|---|---|
| Response model | Top 30% | 652.9 to 1097.7 | — | 2302.5 |
| S-learner | Top 30% | 654.6 to 1138.2 | 18 of 20 | 2267.4 |
| T-learner | Top 30% | 727.2 to 1026.0 | 5 of 20 | 2260.4 |
| X-learner | Top 30% | 736.9 to 1094.4 | 9 of 20 | 2237.9 |
| DR-learner | Top 30% | 776.4 to 1120.4 | 8 of 20 | 2228.8 |
| Uplift forest | Top 30% | 703.8 to 1153.7 | 13 of 20 | 2246.3 |
| Target everyone | Everyone | — | — | 2786.2 |

**The response model is mid-pack, not last.** Its mean Qini area, 928.8,
sits inside the range of the five uplift learners' means, 872.7 to 956.5.
The S-learner is ahead of it on 18 of the 20 splits and the uplift forest
on 13, but the X- and DR-learners on only 9 and 8, and the T-learner on 5.
At the top 30% it brings more incremental visits on average than any
uplift learner, 2302.5 against at most 2267.4.

**The leak does not explain it.** Fitted on the held-back users alone, the
response model's Qini area averages 926.7, and the ordinary model is ahead
of it on only 11 of the 20 splits, by 2.2 on average. The ranking comes
from the users themselves: those likeliest to visit without ads are also,
in the main, those the ads move most. On Hillstrom that explanation found
no support; here it is the one left.

**The T-learner trails, as on unbalanced synthetic arms.** With only 15%
of users held back, its model of the held-back arm is fitted on far fewer
users than its model of the other. It has the lowest mean Qini area,
872.7, and the S-learner is ahead of it on 17 of the 20 splits. With 15%
treated, the synthetic scenario in which one arm is equally small, it also
had the lowest ratio of the uplift learners.

**Targeting everyone brings the most visits, on all 20 splits.** As on
Hillstrom, contacting every user brings more incremental visits than any
model's top 30%, 2786.2 on average. Without costs that says nothing about
whether it pays.

**What this cannot show.** As on Hillstrom, the splits share users, so
the counts above are not tests. The randomisation is also not quite
clean: given the features, a classifier predicts who was eligible for
ads with a held-out AUC of 0.510, against 0.500 when the labels are
shuffled. The share eligible varies a little with the features, which
the X- and DR-learners, built on one known share, do not allow for, and
which could flatter any ranking that follows the same features.

**What the two datasets say together.** On Hillstrom the "likely to buy"
model captured the fewest incremental visits of any ranking; on Criteo it
is among the best. Neither could have been told in advance. A team that
holds back a random group can compare the two kinds of model directly, as
here, and should, before choosing one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/qini-areas-dark.svg">
  <img alt="Qini area on every train-test split of Hillstrom and of Criteo, one row per strategy. On Hillstrom the response model sits well to the left of every uplift learner; on Criteo it sits among them." src="docs/charts/qini-areas-light.svg">
</picture>

*Each dot is one train-test split and the bar marks the mean. The spread
within a row is as wide as the gaps between rows, which is why one split
cannot rank the learners.*

Per-split numbers are in `results/criteo_results.csv`, the ranges
(including the control-only diagnostic) in `results/criteo_stability.csv`,
the Qini curves of the first split in `results/criteo_qini_curve.csv`,
the A/B result in `results/criteo_ate.csv` and the balance check in
`results/criteo_balance.csv`.

## Does the base model matter?

Every meta-learner above is built on the same base model: gradient-boosted
trees with untuned settings. An ordering found that way could belong to the base
model rather than to the learners, so the same 5 scenarios and 20 seeds
were rerun on two others, with everything else unchanged. **Linear** is
logistic regression for outcomes and ridge regression for effects, which
cannot represent the interaction term in the true effect. **Forest** is
random forests of 200 trees with at least 50 customers in each leaf, a
different flexible model family. The uplift forest grows its own trees and
has no base model to swap, so it is left out of this section, boosting
included. Each base model's 50 comparisons are Holm-corrected as a family
of their own, so its corrected p-values read like those in the synthetic
section. Boosting's are no larger here than there, where the uplift
forest's comparisons join the family, and the same ones survive. Bold
marks the same thing: a learner that beats every other learner in its row
after the correction.

| Scenario | Base model | Response | S-learner | T-learner | X-learner | DR-learner |
|---|---|---|---|---|---|---|
| Baseline | Boosting | 0.26 | 0.66 | 0.56 | 0.69 | 0.69 |
| Baseline | Linear | 0.23 | 0.23 | 0.75 | 0.82 | 0.82 |
| Baseline | Forest | 0.25 | 0.66 | 0.66 | 0.75 | 0.64 |
| Unbalanced arms | Boosting | 0.02 | 0.60 | 0.42 | 0.43 | 0.46 |
| Unbalanced arms | Linear | 0.03 | 0.03 | 0.75 | 0.81 | 0.81 |
| Unbalanced arms | Forest | 0.06 | 0.43 | 0.47 | **0.70** | 0.47 |
| Sleeping dogs | Boosting | 0.04 | 0.31 | 0.19 | 0.24 | 0.26 |
| Sleeping dogs | Linear | 0.03 | 0.03 | 0.34 | 0.40 | 0.40 |
| Sleeping dogs | Forest | 0.04 | 0.31 | 0.28 | 0.34 | 0.30 |

Counted over the same three scenarios, the differences that survive the
correction:

| Surviving differences | Boosting | Linear | Forest |
|---|---|---|---|
| Uplift learner over the response model | 9 of 12 | 9 of 12 | 12 of 12 |
| Between two uplift learners | 0 of 18 | 11 of 18 | 5 of 18 |

**What holds on every base model.** Leaving out the linear S-learner, all
33 gaps between an uplift learner and the response model in these
scenarios are positive, and 30 of them survive the correction. The
response model still owes its score to the leak: fitted on the control arm
alone, its ratio is below zero in all 9 combinations of scenario and base
model. The two null scenarios stay null: none of the 60 comparisons in
them survives the correction on any base model.

**What belongs to boosting.** Three findings of the synthetic section do
not survive a change of base model.

- *The S-learner's strength.* On linear models it is level with the
  response model, with a paired gap to it of at most 0.03 in any scenario.
  The treatment term is not dropped: a logistic model adds the same shift
  on the logit scale for everyone, which raises the conversion probability
  most for whoever is already most likely to convert, so its estimates
  rank customers as the response model does. That is the failure behind
  the S-learner's reputation. On forests it is mid-pack. Its lowest PEHE is
  a boosting result too: it has the lowest of the four meta-learners in
  4 of the 5 scenarios on boosting, 1 on linear models and 2 on forests.
- *The X-learner on unbalanced arms.* On forests it does what theory
  predicts, with a ratio of 0.70 against at most 0.47 for any other
  learner, and its gaps to all four others survive the correction. On
  boosting it trails the S-learner.
- *No gap between two uplift learners.* On boosting none of the 18
  survives the correction. On forests 5 do, every one of them involving
  the X-learner. On linear models 11 do, 9 of them the collapsed S-learner
  losing to the other three.

**Linear models look best here, partly because of how the data is made.**
The linear X- and DR-learners have the highest ratios in the table, 0.82
on the baseline and 0.81 on unbalanced arms. The generator makes the true
effect a linear function of the effect features on the probability scale,
plus one interaction term, so a linear effect model is almost the true
one. Hillstrom, below, shows linear effect models doing well on real data
too, so the generator is not the whole story, but it flatters them here.

**On Hillstrom.** The same two base models were run on the 20 Hillstrom
splits. Real data has no oracle, so the table gives each learner's mean
Qini area and, in brackets, the splits on which it beats the response
model on the same test customers. The splits share customers, so as in
the Hillstrom section these are counts, not tests.

| Learner | Mean Qini, boosting | Mean Qini, linear | Mean Qini, forest |
|---|---|---|---|
| Response model | 16.5 | 15.1 | 18.6 |
| S-learner | 49.3 (20 of 20) | 15.1 (6 of 20) | 46.0 (20 of 20) |
| T-learner | 45.3 (20 of 20) | 54.1 (20 of 20) | 45.4 (20 of 20) |
| X-learner | 49.6 (20 of 20) | 52.3 (20 of 20) | 45.8 (20 of 20) |
| DR-learner | 45.9 (20 of 20) | 52.4 (20 of 20) | 29.8 (16 of 20) |

The forest column depends on the processor. It comes from Apple silicon;
on the Intel-compatible processors of GitHub's Linux and Windows runners,
each mean differs by up to 0.1 from these, so the README check allows that
much in this column (see Running it).

The Hillstrom section's headline, that every uplift learner beats the
response model on every split, holds for the meta-learners only on
boosting. On linear models
the S-learner collapses here as it does on synthetic data, ahead of the
response model on only 6 of the 20 splits, and on forests the DR-learner
is ahead on 16, and it trails the S- and X-learners on all 20 splits and
the T-learner on 19.

Two findings hold on every base model. The response model is ahead of its
control-only version on all 20 splits on each of them, so the leak
explains its score whatever it is built on. And profit ranks the learners
differently from Qini: on none of the 3 base models does the learner with
the highest mean Qini area also have the highest mean profit.

Linear effect models do well here too: the linear T-, X- and DR-learners
have mean Qini areas of 52.3 to 54.1, against at most 49.6 for any other
learner in this table, and 50.5 for the uplift forest. The generator cannot explain that, though with
splits that share customers it is a lean, not a result.

**What to take from it.** Which uplift learner ranks best is a property of
the learner and its base model together, on both datasets, and a benchmark
on one base model, this one included, cannot name a best learner. What
carries across base models is the comparison with the response model,
with the linear S-learner the exception, and the leak that explains the
response model's score.

Per-seed numbers for the two added base models are in
`results/base_model_results.csv` and
`results/hillstrom_base_model_results.csv`, and the synthetic paired
comparisons in `results/base_model_comparisons.csv`.

## How large an experiment needs to be

The small-effect row above is a null at 20,000 people. To say how large an
experiment would have to be, `scripts/run_power.py` reruns the baseline and
small-effect scenarios at 5,000, 20,000, 80,000, 320,000 and 1,280,000
people, 20 seeds each, and `scripts/run_hillstrom_power.py` draws Hillstrom
subsamples of 5,000, 10,000 and 20,000 customers beside the full 42,693.
The question is what one experiment of a given size can detect, so a gap
counts as detectable when a single experiment would find it with 80% power
in a two-sided 5% test: its mean must be at least 2.8 of its
per-experiment standard deviations from zero. Qini areas are taken per
1,000 test customers so that sizes compare.

The table gives the smallest size from which each gap is detectable at
every larger size run. "Not by" means it is not detectable at the largest.
The uplift forest is run on Hillstrom only: fitting it at every synthetic
size would add about an hour and a half to a run that already takes most
of one, so its synthetic cells are dashes.

| Gap | Baseline (5pp) | Small effect (1pp) | Hillstrom |
|---|---|---|---|
| Ranking on the true effect beats random | 5,000 | 320,000 | — |
| Response model beats random | 320,000 | not by 1,280,000 | not by 42,693 |
| S-learner beats random | 20,000 | 1,280,000 | 20,000 |
| T-learner beats random | 80,000 | 1,280,000 | 42,693 |
| X-learner beats random | 20,000 | 320,000 | 42,693 |
| DR-learner beats random | 20,000 | 320,000 | 42,693 |
| Uplift forest beats random | — | — | 20,000 |
| S-learner beats the response model | 80,000 | 1,280,000 | 42,693 |
| T-learner beats the response model | 80,000 | not by 1,280,000 | 42,693 |
| X-learner beats the response model | 80,000 | 1,280,000 | 42,693 |
| DR-learner beats the response model | 80,000 | 1,280,000 | 42,693 |
| Uplift forest beats the response model | — | — | 42,693 |
| S-learner against T-learner | not by 1,280,000 | not by 1,280,000 | not by 42,693 |
| S-learner against X-learner | 1,280,000 | not by 1,280,000 | not by 42,693 |
| T-learner against X-learner | 320,000 | 1,280,000 | not by 42,693 |
| S-learner against DR-learner | 1,280,000 | not by 1,280,000 | not by 42,693 |
| T-learner against DR-learner | 320,000 | not by 1,280,000 | not by 42,693 |
| X-learner against DR-learner | not by 1,280,000 | not by 1,280,000 | not by 42,693 |
| S-learner against the uplift forest | — | — | not by 42,693 |
| T-learner against the uplift forest | — | — | not by 42,693 |
| X-learner against the uplift forest | — | — | not by 42,693 |
| DR-learner against the uplift forest | — | — | not by 42,693 |

**Reading this for a test campaign.** Each size counts every customer in
the test, contacted and held back together. The rows ask three questions
a team puts to its test. "Beats random" asks whether contacting the
customers a model ranks highest brings more incremental conversions than
contacting as many chosen at random, that is, whether the model is worth
using at all. "Beats the response model" asks whether it is worth
replacing a "likely to buy" model. "Against" asks which of two uplift
methods to use. For a campaign lifting conversion by about 5 points, a
test of 20,000 customers answers the first for the S-, X- and
DR-learners, the second needs 80,000 for every meta-learner, and the
third needs 320,000 for the first pair to separate, while others stay
unresolved at 1,280,000. A campaign lifting conversion by 1 point needs
roughly 25 times as many customers, for the reason the next paragraph
gives, so with a small expected lift and an ordinary test, the honest
plan is a larger test or no model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/sample-size-dark.svg">
  <img alt="How clearly one synthetic test shows each gap, against the number of customers in the test, for a large and a small campaign lift." src="docs/charts/sample-size-light.svg">
</picture>

*Each line is one synthetic gap from the table, divided by how much it
varies from one test to the next; a single test finds the gap reliably
once its line is above the dashed threshold. On the large lift, beating
random and beating the response model clear it early, while telling two
uplift learners apart takes far larger tests and some pairs never get
there. On the small lift the lines stay near the threshold until the
largest sizes.*

**A 1pp effect needs roughly 25 times the sample of a 5pp one.** Detection
depends on the effect against noise that shrinks as one over the square
root of the sample, so a fifth of the effect needs 25 times the people.
The sizes run quadruple at each step, so they can only bracket that: 64
times for ranking on the true effect, 16 times for the X-learner.

**Telling learners apart needs far more data than beating random, and more
data does not settle it.** At 5pp the first pair of uplift learners to
separate does so at 320,000, and the S- and T-learners are never told apart
up to 1,280,000. More data shrinks the gaps themselves, because every
learner improves with more training data: the X-learner is ahead of the
T-learner by 1.2 per 1,000 test customers at 80,000 and by 0.4 at
1,280,000. A size projected from one run therefore does not hold for gaps
between learners, and the table reports only sizes actually run.

**On Hillstrom no learner beats random at 10,000 customers, and no two
learners are told apart at any size.** At 20,000 only the S-learner and
the uplift forest do; at the full 42,693 every uplift learner does, but that verdict is
optimistic. The draws share customers, about half of them at 20,000, and
at the full size they are the same customers split differently, so their
spread understates how much two separate experiments would differ. At
5,000 the overlap is about an eighth. With an average effect of 4.5
points, close to the 5pp baseline, the S-learner beats random from the
same size on both.

Per-seed numbers are in `results/power_results.csv` and
`results/hillstrom_power_results.csv`, and every gap at every size,
including the 20-seed interval for the synthetic runs, in
`results/power_summary.csv` and `results/hillstrom_power_summary.csv`.

## Running it

Python 3.10 or later. Developed on 3.14; CI runs 3.10, 3.12, 3.13 and 3.14,
so the declared floor is tested rather than assumed.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,charts]"
pytest                          # 406 passed, 8 skipped
```

The editable install matters: the tests import `uplift`, and bare `pytest`
without it will fail at collection.

Of the 8 skipped, 7 refit a committed run and compare it with the stored
results, which holds only under the library versions that produced them.
With the lock below installed they run, the random-forest ones only on
macOS on Apple silicon, where the results were produced; there the count
becomes 412 passed, 2 skipped. One of those two waits for Criteo's file to be downloaded,
which the Criteo run does; the other is the causalml check described at
the end of this section.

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
```

The charts are drawn from the committed results and fit nothing, so
redraw them after regenerating. Under the matplotlib version they were
drawn with, `tests/test_charts.py` fails when they no longer match:

```bash
pip install -e ".[charts]"
python scripts/make_charts.py               # docs/charts, light and dark
```

The synthetic power run fits every learner but the uplift forest on
populations of up to 1,280,000 and takes the best part of an hour. The two base-model runs
take about ten minutes together, nearly all of it the random forests.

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
  forest means move by up to 0.086, so the base-model section quotes
  them with an allowance of 0.1; without it, the DR-learner's would
  read 29.7 rather than 29.8.
- The linear models on Hillstrom differ in 9 of 140 rows, by at most
  0.001 of a Qini area, on all three runners, macOS included; rerun on
  the machine that produced them, they reproduce exactly. No number
  quoted here changes.

The tests that refit a committed run therefore run only under the lock,
and the forest ones only on the operating system and processor that
produced them. The uplift forest was added after that regeneration and
checked by a second, on 16 December 2026: every file it appears in
reproduced exactly on all three runners, so its numbers do not depend on
the processor, and the differences above were the only ones. A third,
after Criteo was added, reproduced every Criteo file exactly on all three
as well.

The `regenerate results` workflow in `.github/workflows/regenerate.yml`
reruns the check. Started by hand from the Actions tab, it reruns every
script under the lock on Linux, macOS and Windows, compares each
platform's results with the committed ones file by file, and checks this
README against them. Row-level differences like those above are
reported on the run's summary page, by file, column and size, but do
not fail it. It fails only when a conclusion changes: a comparison's
significance after Holm, the direction of a significant one, a power
verdict, or a number this README quotes. It takes about an hour and
a half: the second run took 91 minutes, nearly all of it the synthetic
sample-size run on Windows.

Hillstrom and Criteo download on first run to `data/raw` and are not
committed. Criteo's file is 311 MB and checked against a pinned SHA-256;
its run took 17 minutes here, over half of it the uplift forest.

The skipped test file, `tests/test_reference.py`, checks the meta-learners
and the uplift tree and forest against causalml. causalml supports only
Python 3.11 and 3.12 and breaks under scikit-learn 1.10, so it runs in its
own environment on the lock; the commands are at the top of that file.

## Scope

This is a benchmark for marketing and advertising decisions: which
customers to send a campaign, show an ad or offer a discount, learned from
a test in which some customers were held back at random.

Everything here assumes randomised assignment. None of these learners
corrects for confounding, and applying them to observational data (ad
exposure logs, customers who opted in, past campaigns aimed at chosen
segments) produces confident nonsense. The
Qini definition used is stated in `uplift/metrics.py`, because several
incompatible ones circulate and comparing numbers across implementations
without checking which is in use is a common error.

Two limits are deliberate:

- **Outcomes are 0/1: bought or not, visited or not.** Revenue and spend
  are not supported, and the learners raise an error on any outcome that
  is not 0/1 rather than quietly treating spend as categories. Spend is
  zero for nearly every Hillstrom customer, so it carries less signal than
  conversion, which is already hard to measure, and a second family of
  learners for it would need its own synthetic validation
  (`docs/DECISIONS.md`, 2026-10-11).
- **One campaign against no campaign.** Every experiment here compares a
  single treatment with a held-back control group. Choosing between
  several offers for each customer (which discount, which creative) is a
  different problem, needing an effect estimate per offer, and is not
  covered.

Not included: methods that estimate a propensity score to correct for
confounding, difference-in-differences, instrumental variables, or anything
else aimed at observational data. The DR-learner's correction uses the known
assignment rate from the randomisation, not an estimated score, so it is not
an exception.

## Licence

The code is MIT-licensed; see `LICENSE`. The datasets are not part of
the repo and keep their own terms: Hillstrom's are its author's to set,
and Criteo's uplift dataset is licensed CC BY-NC-SA 4.0, for
non-commercial use with attribution to Diemert et al. (2018).
