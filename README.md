Dummy Classifier:
The DummyClassifier achieves 77.25% accuracy, but this number is misleading because it simply predicts the majority class, returned=0, for every order. Since only 22.75% of orders are returned, always predicting "not returned" gives a high accuracy despite completely failing to identify any actual returns. Its F1-score for the returned=1 class is 0.0, corresponding to zero recall for returned orders. This demonstrates why model performance must be compared against a baseline and evaluated using metrics aligned with the actual business problem rather than accuracy alone.

Logistic Regression:
Lowering the Logistic Regression decision threshold from 0.50 to 0.44 prioritizes recall over precision. The recall for returned orders increases from 57.88% to 75.82%, an improvement of 17.95 percentage points, meaning the model catches substantially more actual returns. The trade-off is a decrease in precision from 29.64% to 28.01%, so more orders are flagged as potential returns even though they ultimately may not be returned. In this business context, this threshold is appropriate when missing a genuinely return-prone order is considered more costly than investigating some additional false alarms.

Explain the Importance:
payment_method is highly predictive because COD orders have a substantially higher observed return rate than prepaid orders in this dataset. price_inr can influence return risk because higher-value purchases may involve greater customer expectations or hesitation. delivery_distance_km may appear important to the Random Forest because it is a continuous variable with many possible split points, although the permutation result suggests it contributes little genuine predictive signal in the held-out data. customer_tenure_days can plausibly represent differences in customer behaviour and purchasing history, although its near-zero permutation importance suggests that its impurity importance may not generalise strongly. delivery_days can plausibly affect return behaviour because longer delivery times may increase dissatisfaction or change the likelihood of keeping an order.

Root-cause Analysis
The Random Forest performs substantially worse for Prepaid_Card orders, with recall of only 2.04% compared with 54.95% overall. A specific next step would be to introduce a payment-method-specific decision threshold for Prepaid_Card orders, calibrated on validation data, so that the model flags these orders at a lower probability threshold and improves detection of returns without changing the model itself.
## Part 2 -- Product Image Categoriser

### Performance Results
* **Final Held-Out Test Set Accuracy:** **87.86%**

### Catalog Confusion Analysis

#### 1. Confusion Pair: Shirt (Class 6) vs. Coat (Class 4) / T-shirt (Class 0)
* **Misclassification Pattern:** 147 actual `Coat` images were predicted as `Shirt`, and 146 actual `Shirt` images were predicted as `T-shirt/top`.
* **Visual Silhouette Justification:** Shirts, coats, and T-shirts share nearly identical upper-torso outlines in low-resolution grayscale images. Distinguishing fine features like buttons or collars without color cues causes spatial overlap.

#### 2. Confusion Pair: Coat (Class 4) vs. Pullover (Class 2)
* **Misclassification Pattern:** 74 actual `Coat` images were predicted as `Pullover`, and 50 actual `Pullover` images were predicted as `Coat`.
* **Visual Silhouette Justification:** Both items represent long-sleeved outerwear covering the torso. Without fabric texture cues, an unbuttoned coat presents a silhouette nearly indistinguishable from a standard crewneck pullover.
