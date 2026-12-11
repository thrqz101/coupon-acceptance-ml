# Executive summary

**To:** Marketing / CRM team of a food & drink app **Re:** Who should receive in-car coupon pushes

## Situation
Pushing every coupon to every driver is accepted 56.9% of the time: 5,202 of 12,079 pushes in our data were wasted, and every unwanted push costs user goodwill.

## What we found
1. **Three levers decide most outcomes.** Cheap food coupons (takeaway or restaurant under $20), people who already visit that kind of venue, and a 1-day instead of 2-hour expiry. Sunny weather, travelling with friends or a partner, and having no urgent destination help less. **Time of day does not matter** once the other factors are known, although raw averages suggest a 16-point gap.
2. **Situations range from 13% to 81% acceptance.** Regular visitors with a 1-day coupon on a sunny day accept 81% of the time; people who never visit that venue type, driving alone with a 2-hour coupon, accept 13%.
3. **The patterns hold for new customers.** All models were tested only on people they had never seen; the best (random forest) is right 72% of the time, 15 points above guessing.

## Options at the same push volume

| Strategy | Acceptance | Wasted coupons |
|---|---|---|
| Push to everyone | 56.9% | 5,202 |
| Rule: cheap food coupons only | 72.2% | 1,370 |
| Model scores, same volume | 78.9% | 1,042 (−24%) |
| Rule: regular customers only | 69.6% | 2,128 |
| Model scores, same volume | 74.2% | 1,808 (−15%) |

## Recommendation
- **Now:** target cheap food coupons and existing visitors of that venue type, and lengthen expiry to one day. Expected acceptance ≈ 70% instead of 57%.
- **Next:** where budget or user fatigue matters, rank users by model score; it removes another 9–24% of wasted coupons.
- **Before scaling:** A/B test the rules on live push data. These results come from a hypothetical survey of US respondents (≈2017), so real acceptance levels will differ.

Details: [README](../README.md) · notebooks [01](../notebooks/01_data_and_respondents.ipynb)–[04](../notebooks/04_business_impact.ipynb)
