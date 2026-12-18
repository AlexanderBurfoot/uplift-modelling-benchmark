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
sections of [the results](docs/RESULTS.md) use all of them.*

**Size the test campaign for the decision.** In a campaign that lifts
conversion by 5 points on average, a test of 20,000 customers is enough
for the S-, X- and DR-learners to beat random targeting reliably, and
80,000 for all four meta-learners to beat the response model. A 1-point
lift needs roughly 25 times as many customers. Criteo's ads, a real lift
of about 1 point, bear this out: in separate tests of its users, no model
beat random reliably below 320,000, and none beat the "likely to buy"
model at any size up to 1,280,000. Hillstrom's email lifted
visits by 4.5 points, and with 10,000 customers no learner reliably beat
random. Telling two uplift methods apart takes far more: 320,000
customers at the earliest, and some pairs were never told apart up to
1,280,000.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/sample-size-dark.svg">
  <img alt="How clearly one test shows each gap, against the number of customers in the test, for a large and a small synthetic campaign lift and for separate tests of Criteo's advertising." src="docs/charts/sample-size-light.svg">
</picture>

*Each line is one gap from the sample-size table in
[the results](docs/RESULTS.md#how-large-an-experiment-needs-to-be),
divided by how much it varies from one test to the next; a single test
finds the gap reliably once its line is above the dashed threshold. On
the large lift, beating random and beating the response model clear it
early, while telling two uplift learners apart takes far larger tests and
some pairs never get there. On the small lift the lines stay near the
threshold until the largest sizes, and on Criteo's real tests only
beating random clears it, from the second-largest size.*

**No method is best on every model.** Which uplift learner ranks customers
best depends on the prediction model it is built on, so a benchmark on one
model cannot name a winner. On gradient-boosted trees none of the 18
comparisons between two meta-learners survives the correction for multiple
comparisons; on random forests the X-learner leads when few customers are
treated; on linear models the S-learner ranks customers almost exactly as
the response model does. What holds on all three is that the uplift
learners, the linear S-learner apart, rank better than the response model
on average.

[Using this on your own campaign](docs/USING_ON_YOUR_CAMPAIGN.md) shows
how to apply the methods to a team's own test: the data needed, running
the learners, reading the Qini curve and choosing how many to contact.

## The evidence

[docs/RESULTS.md](docs/RESULTS.md) gives the full results, every number in
it checked against the committed results files:

- [Results on synthetic data](docs/RESULTS.md#results-on-synthetic-data):
  where every customer's true effect is known, so each method's estimates
  and rankings are scored against the truth.
- [Results on Hillstrom](docs/RESULTS.md#results-on-hillstrom): an email
  campaign, where the "likely to buy" model trails every uplift learner.
- [Results on Criteo](docs/RESULTS.md#results-on-criteo): an advertising
  test with millions of users, where it ranks about as well as they do.
- [Does the base model matter?](docs/RESULTS.md#does-the-base-model-matter):
  which findings survive replacing gradient boosting with linear models or
  random forests.
- [How large an experiment needs to be](docs/RESULTS.md#how-large-an-experiment-needs-to-be):
  the test sizes at which each comparison becomes reliable.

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
| `docs/RESULTS.md` | The full results on synthetic data, Hillstrom and Criteo |
| `docs/REPRODUCING.md` | Regenerating the results and how they were checked |
| `docs/charts/` | The charts, drawn from `results/` by `scripts/make_charts.py` |

The learners are written from their definitions rather than imported, and
`tests/test_reference.py` checks them against causalml's implementations:
the T- and X-learners agree with causalml's to the last digit, and the
DR-learner's pseudo-outcome reproduces causalml's predictions exactly when
placed in causalml's fold layout, and a single uplift tree grows the same
splits and leaf values as causalml's on discrete features. The
response model is not an uplift model at all: it predicts who converts, which
is what gets built when nobody has thought about the difference, and showing
where it misleads is the most useful single result in
[the results](docs/RESULTS.md).

## Running it

Python 3.10 or later. Developed on 3.14; CI runs 3.10, 3.12, 3.13 and 3.14,
so the declared floor is tested rather than assumed.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,charts]"
pytest                          # 433 passed, 9 skipped
```

The editable install matters: the tests import `uplift`, and bare `pytest`
without it will fail at collection.

`python scripts/check_readme_claims.py` checks every number in this README
and in `docs/RESULTS.md` against the committed results.
[docs/REPRODUCING.md](docs/REPRODUCING.md) explains why 9 tests skip on a
fresh clone, how to regenerate the results under the exact library
versions that produced them, and how they were reproduced on Linux, macOS
and Windows.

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
