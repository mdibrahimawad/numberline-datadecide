# E20 pre-registration: format exposure or the comma? (second ARR review, W2)

Written and pushed while the runs are in progress, before any end-of-training (t100) result exists.
Already seen at the time of writing: the t000 evaluations of the three control runs (the untrained
starting model), four of the 25 recipe readouts under the English and spaced prompts, and the
next-token test on the four public DataDecide models.

## Design

Continued pretraining of DataDecide no-code 300M exactly as E18-B (300M tokens, 2/3 replay, 1/3 arm),
three data seeds (0, 1, 2), three arms:

- `control`: more no-code text
- `code_commajoin`: the same code with every comma joined (`a,b`)
- `code_semijoin`: as `code_commajoin`, with each comma before a number replaced by `;`

Every run is read out at t000 and t100 on three test prompts with the copy filter (robust beta):

- `eq`: the comma prompt `c=c,c=c,c=c,n=`
- `eqsemi`: the same with semicolons `c=c;c=c;c=c;n=`
- `eqcsp`: the same with comma plus space `c=c, c=c, c=c, n=`

The effect of an arm on a prompt is beta(arm) - beta(control) at t100, same data seed.

## Competing accounts

- Format exposure: training on a separator teaches the model to read numbers after that separator.
  Predicts that `code_semijoin` raises beta on `eqsemi` about as much as `code_commajoin` raises beta on `eq`.
- Comma account (the paper's claim): the joined comma before a digit is what training changes.
  Predicts that `code_semijoin` changes beta on `eqsemi` little.

## Decision rule (fixed now)

Let J = mean effect of `code_commajoin` on `eq` and S = mean effect of `code_semijoin` on `eqsemi`
(3 seeds each).

- Comma account supported: S <= 0.04 and S < J in at least 2 of 3 seeds.
- Format exposure supported: S >= 0.03 and S >= J / 2.
- Otherwise: inconclusive, reported as such.

If both conditions hold (possible only when J is small), the result is reported as inconclusive.
If E19f's J (+0.087, 5 seeds) is not reproduced here (J < 0.03), the run is reported as a failed
replication and no conclusion is drawn about S.

## Also reported (exploratory, no decision rule)

The effects of all three arms on all three prompts; robust beta of the 25 DataDecide recipes under
the English and spaced prompts (W3); the next-token test (W1); non-numeric controls (W8);
probe readouts trained on prose, on a mix of formats, or on the same format (W6); and the comma
counts of the training data (W1).
