# Rebuttal GPU results: findings (updated as shards finish)

Reproduce: `.venv/bin/python -W ignore -m rebuttal.gpu_analyses` (GPU results) and
`.venv/bin/python -W ignore -m rebuttal.cpu_analyses` (existing data).

## R4 What orders the non-numeral controls (a1nj Q4) - POSITIVE

|rho| along PC1 at the joint layer, mean over 3 evaluation seeds (paper protocol):

| model | numerals | letters (paper control) | letters, equal token length |
|---|---|---|---|
| StarCoderBase-1B | .867 | .693 | .079 |
| StarCoderBase-3B | .839 | .839 | .086 |
| StarCoderBase-7B | .897 | .862 | .061 |
| StarCoderBase-15.5B | .899 | .853 | .112 |
| OLMo-3-32B | .913 | .530 | .076 |

The paper's letter control gives targets the token length of their group's numerals, so length
rises with group. With length held equal across groups, letters are not ordered (|rho| <= .11)
while numerals stay ordered. StarCoderBase was excluded for failing the control margin (.00-.05);
with the equal-length control the margin is ~.79. Token-matched numerals cannot be built for
StarCoder (digit-level tokenizer: numeral length is fully determined by magnitude).

Re-including The Stack (7 corpora; existing paper beta):
- paper alpha: r = .94 (p = .002, exact permutation p = .009), rho = .75 (perm p = .033); LOO r .81-.99
- matched alpha: r = .96 (perm p < .001), rho = .96 (perm p = .001); LOO r .88-.98
- model level (14 models): r = .94 / .95
Caveat: The Stack is the extreme point; re-inclusion is post hoc (but motivated by a control flaw).

## Layer selection (AI review) - joint vs variance-only

On 13 models (8 FineWeb + 5 ambiguous) variance-only picks a different layer in 7; in all 7 the joint
layer has higher |rho| at similar EV, and variance-only can pick a layer without number order
(OLMo-3-32B: layer 1, |rho| = .25). beta changes with the layer (e.g. OLMo-3 1.48 vs 0.91).

## R3 FineWeb ablation models, out of sample - NULL

8 HuggingFaceFW ablation models (1.8B, same architecture/tokenizer, 350B tokens, corpus differs).
Corpus counts exist for 6 (no counts for FineWeb v1, RedPajama-2; Dolma 1.6 approximated by
DataDecide dolma1_6plus, The Pile by the uncopyrighted Pile). alpha definitions fixed in advance.

- paper alpha vs beta (3 gaps, joint layer): r = -.10, rho = -.03 (n = 6)
- matched alpha vs beta: r = +.06, rho = +.31
- vs 10-group beta (E06 continuous fit, R^2 .89-.97, so beta itself is well measured):
  paper alpha r = -.18, matched alpha r = -.46 (n.s.)
So the null is not a measurement failure of beta; alpha does not predict beta across these corpora.
Count sources are approximations for 3 of the 6 (Dolma 1.6 ~ dolma1_6plus, Pile ~ uncopyrighted
Pile, C4/FineWeb-Edu = DataDecide 100B samples).
Not pre-registered: beta was measured (and one value, fineweb-edu, seen) before this analysis was
written. The two alpha definitions are the paper's and E11's, unchanged; count sources were the
closest available, chosen before computing the correlation.

## R5 10-group beta on the paper's 22 models (a1nj Q3, AI review "saturated fit") - POSITIVE

Same protocol as E06 (10 log-spaced groups 10-10000, 100 accepted prompts per group, 3 seeds; beta
from one continuous fit through all prompts, PC1 = a + s * B^log10(n)), at each model's frozen layer L*.
- fit quality: median R^2 .90 (IQR .86-.91); seed s.d. median .029
- agreement with the paper's 3-gap beta: r = .98, rho = .98 (n = 22)
- alpha-beta with the new beta: 6 retained corpora r = .79 (paper alpha) / .94 (matched, p = .005);
  7 corpora incl. The Stack .92 / .98; all 10 corpora .53 / .75 (matched p = .013)
(The 9-gap geometric fit's own R^2 is uninformative when gaps are near-equal, beta ~ 1; its beta
agrees with the 3-gap beta at r = .96.)

## R2 DataDecide training seeds (VRQv/a1nj: is beta reproducible?) - MIXED -> POSITIVE at fixed layer

25 recipes x 3 training seeds (default + large-aux-2, large-aux-3), final step, E06 protocol.
- beta at each model's own selected layer: seed s.d. .10 vs between-recipe s.d. .18; only 31% of
  variance between recipes; seed-pair r .14-.51. Cause: per-model layer choice (near-tied layers).
- beta at a fixed layer: layer 8: seed s.d. .07, ICC .78, seed-pair r .76-.83; mean of layers 6-11:
  seed s.d. .06, ICC .80, seed-pair r .78-.84. So beta is reproducible across training seeds when
  read at the same depth.
- matched alpha vs seed-mean beta: selected layer r = .53 (p = .006), rho = .61; layer 8 r = .77
  (p < .001), rho = .48; layers 6-11 r = .81 (p < .001), rho = .52 (p = .008). Paper alpha: .34.
(The earlier "seed s.d. .015" in the colleague's write-up is the prompt-seed spread, not training seeds.)

## R1 DataDecide checkpoints (FoZw: effect of training) - relation emerges during training

matched alpha vs beta across 25 recipes, beta at fixed layers 6-11 (mean); selected-layer beta in ():
| tokens | 3.6B | 7.2B | 10.8B | 25B | 50B | 76B | 100B |
|---|---|---|---|---|---|---|---|
| r (layers 6-11) | .39 | -.02 | .09 | .41* | .69* | .80* | .81* |
| r (selected layer) | (.54*) | (.16) | (.35) | (.46*) | (.64*) | (.37) | (.60*) |
| between-recipe s.d. of beta (selected layer) | .18 | .11 | .13 | .12 | .14 | .21 | .22 |
(* p < .05.) The number line is present at every checkpoint (median |rho| .92-.95, R^2 ~ .90);
beta spreads out between recipes over training, and from ~10B tokens on its ordering increasingly
follows the corpus's number frequencies. Rank agreement with the final beta rises .17 -> .73.

## R6 Number comparison vs beta (a1nj "downstream", AI review "behaviour") - NEGATIVE beyond StarCoderBase

Appendix scoring (reproduces the appendix accuracies to 3 decimals, e.g. OLMo-7B-Twin .694/.614/.609/.596/.586).
All 22 paper models (OLMo-3-32B scored on 0- and 1-shot only: accuracy 1.000/1.000, beta 1.48):
- all: r = .40 (0-shot) to .51 (4-shot); partial on log params .53-.66 (p <= .013)
- without StarCoderBase (n = 18; 17 for 2-4 shot): r = +.02 to +.26 (n.s.); partial on log params -.04 to -.20
So the beta-accuracy link is carried by the four StarCoderBase models (high beta, high accuracy).
DataDecide 25 x 1B: accuracies near chance (.50-.60); no positive relation (rho -.52 to +.02).
Rebuttal: concede to a1nj, drop the behavioural claim / keep as code-model observation.
