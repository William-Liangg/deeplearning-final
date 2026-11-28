# Counterfactual Opponent Style Patching: Results

## Question

If we replace the model's internal representation of one opponent style with another, does its next-action prediction move toward the replacement style's behavior?

## Where we started

Our first experiment showed that opponent style was easy to read from the trained model's internal state after 20 hands:

- trained model: **96%**;
- simple action counts: **90%**;
- untrained model: **89%**;
- random labels: **25%**.

Our second experiment used LEACE to remove the linearly represented style information. Style accuracy fell from **96.19%** to **25.00%**, and opponent-action prediction loss increased by **0.11324**. This showed that the removed information contributed to prediction.

Erasure still left an important question unanswered. Deleting part of an activation can damage a model even if that part does not have a coherent meaning. To test whether the style component had directional meaning, we needed to replace it rather than merely remove it.

## What we did

We used the same frozen checkpoint and 10,000 validation sessions. No transformer weights were retrained or changed.

We worked with the internal state at `blocks.4.hook_resid_post` immediately before the first opponent action after 20 complete hands.

The sessions were divided as follows:

- **7,000 fitting sessions** for LEACE and all intervention choices;
- **3,000 held-out sessions** for evaluation only.

We divided the 7,000 fitting sessions again, within every style and immediate poker situation:

- **3,497 prototype sessions** estimated the replacement style components;
- **3,503 behavior-reference sessions** estimated how each style acted and trained an independent style classifier.

The two internal halves were disjoint. This prevented the same examples from defining both a style component and the behavior used to judge that component.

## How the patch worked

LEACE separates each activation conceptually into:

```text
retained information + style-related component
```

For each of the four opponent styles—tight, loose, bluffer, and random—we averaged the style-related components from the prototype sessions. This gave one replacement component per style.

For a held-out recipient, we performed:

```text
patched state = recipient's retained information + target style component
```

For example, a tight-to-loose patch kept the recipient's LEACE-retained information but replaced its tight component with the average loose component.

We used the same replacement component in three immediate poker situations:

- the opponent acts first;
- the opponent acts after the hero calls;
- the opponent acts after the hero raises.

This was important. A reusable opponent representation should combine with the current poker situation rather than always push the same action.

Style labels were used only to fit transformations and analyze results. Transformer execution received token sequences and numeric activation edits, never style labels.

## How we measured movement

Using only the behavior-reference sessions, we estimated the fold, check, call, and raise distribution for each style in each immediate situation.

We then compared the model's four-action distribution with the requested target style's distribution. Lower cross-entropy means the model is closer to that target policy.

Our primary measurement was:

```text
target-policy cross-entropy before patch
− target-policy cross-entropy after patch
```

A positive value means that the patch moved the model toward the requested style.

We evaluated all 12 ordered cross-style directions in all three situations, producing 36 cells. Every cell received equal weight, so the most common situation could not dominate the answer. Confidence intervals came from 1,000 paired bootstrap repetitions stratified by source style and situation.

These target-policy cross-entropies are not the model's ordinary next-token loss. They measure similarity to an alternative opponent policy.

## Controls

We compared the true style patch with:

- untouched execution;
- a shuffled-label patch inside the true LEACE component;
- ten random rank-three component patches;
- a same-style prototype patch.

The shuffled and random patches were scaled using only prototype sessions so that their mean squared activation changes matched the true patch. This addressed the concern that any sufficiently large rank-three intervention might move predictions.

The same-style patch replaced individual variation with the recipient's own class prototype. It tested whether prototype replacement alone caused a large effect.

## Results

| Condition | Target-policy cross-entropy improvement |
|---|---:|
| True style patch | **+0.39046** |
| Magnitude-matched shuffled-label patch | +0.26673 |
| Ten magnitude-matched random patches | -0.00943 to +0.05150 |
| Same-style prototype patch | +0.01110 toward the source policy |

For the true patch, target-policy cross-entropy changed from **1.42574** to **1.03528**.

The primary improvement was **0.39046**, with a 95% interval of **0.38524 to 0.39493**.

The true patch exceeded the magnitude-matched shuffled patch by **0.12373**, with a 95% interval of **0.12234 to 0.12512**.

It also exceeded every magnitude-matched random patch. The true-minus-random differences ranged from **0.33895 to 0.39989**, and every 95% interval remained above zero.

## Did the same component work in different situations?

Yes at the aggregate level.

| Immediate situation | Target-policy cross-entropy improvement |
|---|---:|
| Opponent acts first | +0.38046 |
| Opponent acts after hero call | +0.38539 |
| Opponent acts after hero raise | +0.40551 |

All 12 ordered source-to-target style pairs were also positive after averaging across the three situations:

| Source | Target | Mean improvement |
|---|---|---:|
| tight | loose | +0.70475 |
| tight | bluffer | +0.34837 |
| tight | random | +0.31877 |
| loose | tight | +0.73191 |
| loose | bluffer | +0.35473 |
| loose | random | +0.64498 |
| bluffer | tight | +0.32352 |
| bluffer | loose | +0.41753 |
| bluffer | random | +0.23649 |
| random | tight | +0.21036 |
| random | loose | +0.32637 |
| random | bluffer | +0.06769 |

## Examples of situation-appropriate changes

After the hero raised, a tight-to-loose patch changed the model's probabilities by:

- fold: **-63.0 percentage points**;
- call: **+56.7 points**;
- raise: **+6.3 points**.

The reciprocal loose-to-tight patch changed them by:

- fold: **+58.2 points**;
- call: **-52.4 points**;
- raise: **-5.8 points**.

After the hero called, a tight-to-bluffer patch decreased check probability by **19.6 points** and increased raise probability by **19.6 points**. The reciprocal bluffer-to-tight patch increased check by **19.3 points** and decreased raise by **19.6 points**.

The intervention therefore did not merely increase one action everywhere. The same style component interacted with the visible poker situation.

## Checking that the internal state changed as intended

We trained a standardized multinomial classifier on untouched activations from the behavior-reference half. Those sessions were separate from the sessions used to estimate the prototypes.

| Measurement | Value |
|---|---:|
| Untouched held-out style accuracy | 96.03% |
| Target classification after true patch | 96.02% |
| Target classification after matched shuffled patch | 31.04% |
| Target classification after random patches | 2.73%–16.75% |
| Target-probability increase after true patch | +92.79 points |
| Target-probability increase after matched shuffled patch | +29.24 points |
| Target-probability increase after random patches | +1.76 to +15.62 points |

This classifier check is not the primary causal result because style labels helped define the intervention. It is a manipulation check showing that the patched state looked like the intended target style internally.

## An important complication

The magnitude-matched shuffled patch produced a substantial improvement of **0.26673** even though its replacement labels were wrong.

This means we should not attribute the entire **0.39046** true-patch effect to inserting the correct target style. Removing or overwriting a strongly source-specific component can move the model away from its original policy and therefore closer, on average, to other policies.

The clearest target-specific evidence is the additional **0.12373** improvement over the matched shuffled patch, together with the true patch's superiority to every matched random control.

Because the transformer is nonlinear, these values should not be interpreted as a perfect additive decomposition of source removal and target insertion.

## Imperfect cells

Thirty-two of the 36 individual source-target-situation cells moved in the intended direction. Four did not:

- random to bluffer when the opponent acts first: **-0.01330**;
- random to bluffer after hero raise: **-0.04480**;
- loose to tight after hero call: **-0.00540**;
- bluffer to random after hero raise: **-0.00251**.

These failures show that the component does not perfectly specify behavior in every detailed case. The pre-registered decision used aggregate situation and source-target results rather than requiring every individual cell to be positive.

## What this means

The model does not merely contain readable opponent-style information.

Erasure showed that the information was useful. Replacement now shows that changing the component causes predictable, reciprocal, and situation-dependent changes in the model's next-opponent-action prediction.

The strongest supported claim is:

> In one synthetic poker predictor, a rank-three opponent-style component is causally useful and directionally sufficient for substantial changes in next-opponent-action prediction.

It is reasonable to say that the model behaves as if the patched activation represented the requested opponent type.

## What this does not mean

This experiment does not establish conscious belief or a human-like understanding of poker personalities.

It does not prove complete style disentanglement. Style may remain elsewhere in the network or in nonlinear features.

The replacement components are class averages. They may not correspond to the activation of any individual opponent, so this experiment is stronger evidence of prototype-level steering than of natural one-opponent-to-another transplantation.

The target policies were empirical action distributions, not the simulator's hidden decision probabilities.

The four styles were synthetic and discrete. We do not yet know whether the representation generalizes to unseen or continuously varying opponents.

The model was evaluated on opponent-action prediction, not hero decisions. We did not measure winnings, regret, exploitability, or strategic adaptation.

Finally, the result comes from one checkpoint, one layer, one token position, and one independently trained model. Replication across model seeds is necessary before treating the mechanism as reliable across training runs.

## Validation

- LEACE rank: **3**
- Mean fitting patch displacement: **10.53285** squared activation units for true, shuffled, and random conditions
- Maximum hook/offline difference: `1.4868e-05`, below the `1e-4` tolerance
- Maximum change in the retained recipient part: `1.6520e-13`
- Every fitting and held-out style-by-situation cell was nonempty
- All five pre-registered decision criteria passed

## Detailed measurements

The complete measurements are in [`opponent_style_probing/measurements/counterfactual_style_component_seed0.json`](../../opponent_style_probing/measurements/counterfactual_style_component_seed0.json).

The earlier studies are documented in:

- [`docs/experiment-results/hand20-style-probe-results.md`](hand20-style-probe-results.md)
- [`docs/experiment-results/leace-opponent-action-intervention-results.md`](leace-opponent-action-intervention-results.md)
