# Report figure captions (paste under each figure)

**fig1_respondents.png** — Figure 1. Distribution of scenarios answered per respondent. The 12,079 cleaned observations come from 534 respondents (median 22 scenarios each), so observations are not independent and all validation is grouped by respondent.

**fig2_coupon_type.png** — Figure 2. Acceptance rate by coupon type. The dashed line marks the overall acceptance rate.

**fig3_context.png** — Figure 3. Acceptance rate by situational factor: (a) coupon expiry, (b) companion, (c) destination, (d) weather, (e) time of push and (f) distance to the venue. Dashed lines mark the overall acceptance rate. The raw difference by time of push disappears once the other factors are held constant (Figure 5).

**fig4_habit.png** — Figure 4. Acceptance rate by how often the respondent visits the type of venue the coupon is for.

**fig5_logistic_coefficients.png** — Figure 5. Standardised logistic regression coefficients for the eight interpretable factors. Positive values increase the probability of accepting the coupon, holding the other factors constant.

**fig6_decision_tree.png** — Figure 6. Decision tree (maximum depth 4, at least 300 observations per leaf). Each node shows the share of all observations and the [reject, accept] proportions. Visit frequency is coded never = 0, less than monthly = 0.5, 1–3 = 2, 4–8 = 6, more than 8 = 10.

**fig7_situations.png** — Figure 7. Acceptance rate in each of the 12 leaves (situations) of the decision tree in Figure 6, with the number of observations. Dark bars are above the overall acceptance rate.

**fig8_stability.png** — Figure 8. Stability of the tree's situations. A tree grown on 80% of respondents is applied to the remaining 20%; each circle is a leaf (area proportional to held-out observations). Points near the diagonal mean the situation has a similar acceptance rate for unseen respondents.

**fig9_model_comparison.png** — Figure 9. Classification accuracy of the baselines and the five models. Dark bars: mean accuracy of grouped 5-fold cross-validation on the training respondents (hyperparameters chosen by the same procedure); light bars: accuracy on the 20% of respondents held out for testing.

**fig10_strategy_comparison.png** — Figure 10. Acceptance among pushed coupons for three common-sense targeting rules and for the random forest pushing the same number of coupons (highest predicted probability first), evaluated on held-out respondents via grouped cross-validation. 'Wasted' counts coupons pushed but not accepted.

**fig11_grouped_cv.png** — Figure 11 (place in Section 4, Method; renumber in order of appearance). Each respondent answered about 22 scenarios. (a) A random split of rows puts the same respondent in both training and test sets, so the model can recognise returning respondents. (b) We split by respondent instead (GroupShuffleSplit / GroupKFold). (c) 20% of respondents are held out for the final test; hyperparameters are chosen by grouped 5-fold cross-validation on the remaining 80%. Under a random split, random-forest accuracy would be overstated by 4.8 percentage points (76.6% vs 71.8%).
