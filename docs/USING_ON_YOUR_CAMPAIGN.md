# Using this on your own campaign

For an analyst who has run a test campaign and wants to know whom the next
one should reach. It assumes Python and pandas. The [README](../README.md)
and [the results](RESULTS.md) say which methods to trust and why; this
guide says how to apply them to a team's own data.

The code below runs as written on a file called `campaign.csv`, and a test
(`tests/test_campaign_guide.py`) runs it on synthetic data so that it
stays correct.

## 1. The data you need

**A randomised test.** Before the campaign, customers were split at random
into a group that got it and a group held back. A past campaign aimed at
chosen segments will not do, and neither will comparing customers who
opened an email with those who did not: if anything other than chance
decided who was contacted, these methods produce confident nonsense (see
the README's Scope).

**One row per customer in the test**, with:

| Column | What it holds |
|---|---|
| `treatment` | 1 if the customer was assigned the campaign, 0 if held back. Assignment, not delivery: a customer whose email bounced is still 1. |
| `outcome` | 1 if the customer converted within a fixed window after the send, 0 if not, with the same window for both groups. One yes/no event (a purchase, a visit, a sign-up), not revenue. |
| anything else | What was known about the customer before the send: recency, past purchases, tenure, channel, region. Text categories are fine; the code turns them into 0/1 columns. |

**Nothing recorded after the send.** Opens, clicks and visits during the
campaign are partly caused by it. A model that uses them learns the
campaign's effect from its own consequences, and ranks customers on
information that will not exist before the next send.

**Missing values filled.** Fill gaps before fitting, for example with the
median and a 0/1 column marking where a value was missing. The
gradient-boosted models handle gaps themselves; the uplift forest does
not, and stops with an error if given them.

**One hold-back rate for everyone.** The X- and DR-learners use the share
of customers assigned the campaign, which they take from the data. If
different segments were held back at different rates, that share differs
by segment and the estimates are biased: analyse each segment on its own.

**Enough customers.** Read the
[sample-size section](RESULTS.md#how-large-an-experiment-needs-to-be)
of the results before fitting anything. Below the sizes it gives, the
ranking a model produces is mostly noise, however good the model.

## 2. Running the learners

Install the package from a clone as the README's "Running it" describes,
then:

```python
import pandas as pd
from sklearn.model_selection import train_test_split

from uplift import (
    DRLearner,
    ResponseModel,
    SLearner,
    TLearner,
    UpliftForest,
    XLearner,
)

data = pd.read_csv("campaign.csv")
features = pd.get_dummies(data.drop(columns=["treatment", "outcome"]), dtype=float)
train, test = train_test_split(
    data.index, test_size=0.3, stratify=data["treatment"], random_state=0
)

learners = [
    ResponseModel(),
    SLearner(),
    TLearner(),
    XLearner(),
    DRLearner(),
    UpliftForest(),
]
scores = {}
for learner in learners:
    learner.fit(
        features.loc[train], data.loc[train, "treatment"], data.loc[train, "outcome"]
    )
    scores[learner.name] = learner.predict_uplift(features.loc[test])
```

The learners are fitted on 70% of the customers and judged on the other
30%, which they never saw. Judging a model on the customers it was fitted
on flatters it.

`predict_uplift` gives each held-out customer a score: for the five uplift
learners, the estimated rise in their chance of converting if contacted.
The response model is there as the comparison. It is the "likely to buy"
model a team would otherwise use, and its score is the chance of
converting, campaign or not. The uplift forest is the slowest to fit.

## 3. Reading the Qini curve

```python
from uplift.metrics import qini_auc, qini_curve

y = data.loc[test, "outcome"]
t = data.loc[test, "treatment"]
for name, score in scores.items():
    print(f"{name:22} Qini area {qini_auc(y, t, score):8.1f}")

fraction, gains = qini_curve(y, t, scores["x-learner"])
```

Plot `gains` against `fraction` with any charting tool. To read it:

- **The axes.** Held-out customers are sorted by score, highest first. The
  horizontal axis is the fraction contacted, from the top of the list
  down. The vertical axis is the incremental conversions gained so far:
  conversions among the campaign group in that top fraction, minus the
  held-back group's conversions scaled to the same number of customers.
  `uplift/metrics.py` states the definition exactly.
- **The straight line** from zero to the curve's last point is random
  targeting. The last point is what contacting every held-out customer
  brought.
- **The Qini area** is the area between the curve and that line. Above
  zero, the ranking beats random targeting; at zero it is no better; below
  zero it is worse. It is counted in conversions, so it grows with the
  number of held-out customers: compare learners on the same customers,
  never across datasets.
- **The shape.** A curve that climbs steeply and then flattens says the
  effect is concentrated at the top of the list. A curve that peaks and
  comes back down says the customers ranked last are put off by the
  campaign: contacting them cost conversions.
- **One split is one draw.** Rerun with several values of `random_state`
  and trust an ordering only if it holds on most of them. Expect the
  uplift learners to trade places: on the real data in
  [the results](RESULTS.md) no two are reliably told apart. The gaps to
  trust first are those to random targeting and to the response model.

## 4. Choosing how many to contact

The curve says where the incremental conversions are; costs say where to
stop.

```python
from uplift.metrics import incremental_at_k, treated_at_k

COST_PER_CONTACT = 0.10  # what one contact costs
VALUE_PER_CONVERSION = 2.00  # what one extra conversion is worth

score = scores["x-learner"]
depths = [step / 20 for step in range(1, 21)]
profit = {
    depth: incremental_at_k(y, t, score, depth) * VALUE_PER_CONVERSION
    - treated_at_k(t, score, depth) * COST_PER_CONTACT
    for depth in depths
}
best = max(profit, key=profit.get)
print(f"Contact the top {best:.0%}")
```

Replace the two constants with the campaign's own figures. Then:

- **The contacts charged** are the campaign-group customers in the top of
  the list, because the incremental conversions are counted among them.
  Charging for every customer in the top of the list would count the
  held-back customers' contacts too, which never happened.
- **The break-even.** A contact pays only if it adds more than cost
  divided by value conversions. If the test's average lift, the campaign
  group's conversion rate minus the held-back group's, is below that line,
  contacting everyone loses money and a model helps only by finding the
  customers above it; the
  [Hillstrom section](RESULTS.md#results-on-hillstrom) of the results
  shows this case. If the average lift is far above the line, contacting
  everyone may be the best plan, and a model adds little.
- **Choose the depth, not a threshold on the score.** Individual uplift
  estimates are noisy, so "contact everyone with an estimated uplift above
  the break-even" contacts the wrong number of people. The depth chosen
  on held-out customers is the safer rule; check that it holds on several
  splits before trusting it.
- **The best depth carries over; the profit figure scales.** The profit
  printed is for the held-out campaign group only. Contacting the same top
  fraction of the full customer base brings proportionally more.
- **Before the rollout,** refit the chosen learner on every customer in
  the test, score the customers to be contacted, and keep a random
  hold-back in the rollout, so that what targeting delivered is measured
  rather than assumed.
