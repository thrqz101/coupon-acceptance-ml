# Data dictionary

UCI *In-Vehicle Coupon Recommendation*. One row = one coupon pushed to one respondent in one hypothetical driving scenario.

| Column | Values | Group | Used |
|---|---|---|---|
| `destination` | No Urgent Place, Home, Work | Situation | ✓ |
| `passanger` *(sic)* | Alone, Friend(s), Kid(s), Partner | Situation | ✓ |
| `weather` | Sunny, Rainy, Snowy | Situation | ✓ |
| `temperature` | 30, 55, 80 (°F) | Situation | ✓ |
| `time` | 7AM, 10AM, 2PM, 6PM, 10PM | Situation | ✓ |
| `coupon` | Restaurant(<20), Coffee House, Carry out & Take away, Bar, Restaurant(20-50) | Coupon | ✓ |
| `expiration` | 2h, 1d | Coupon | ✓ |
| `gender`, `age`, `maritalStatus`, `has_children`, `education`, `occupation`, `income` | categorical | Person | ✓ (also used to identify respondents) |
| `car` | car type, 99% missing | Person | ✗ dropped |
| `Bar`, `CoffeeHouse`, `CarryAway`, `RestaurantLessThan20`, `Restaurant20To50` | never, less1, 1~3, 4~8, gt8 visits per month | Person (habit) | ✓ |
| `toCoupon_GEQ5min` | always 1 | Situation | ✗ dropped |
| `toCoupon_GEQ15min`, `toCoupon_GEQ25min` | 0/1, venue at least 15 / 25 minutes away | Situation | ✓ |
| `direction_same`, `direction_opp` | 0/1, venue in the same / opposite direction | Situation | ✓ |
| `Y` | 1 = accepted, 0 = rejected | Outcome | target |

## Derived columns

| Column | Definition |
|---|---|
| `person_id` | Integer per distinct profile on the 13 person columns (no ID in the source data) |
| `visits_this_venue_per_month` | Visit band for the venue type of *this* coupon, mapped never=0, less1=0.5, 1~3=2, 4~8=6, gt8=10 |
| `coupon_cheap_food` | Coupon is Carry out & Take away or Restaurant(<20) |
| `expiry_1day` | expiration == 1d |
| `with_friends_or_partner` | passanger in {Friend(s), Partner} |
| `no_urgent_place` | destination == No Urgent Place |
| `sunny` | weather == Sunny |
| `midday_10am_2pm` | time in {10AM, 2PM} |
| `far_25min` | toCoupon_GEQ25min |
