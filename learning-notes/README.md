# Project notes: model evaluation

The [car review project](../projects/car-review-analysis/README.md) contains the language-model experiments and mixed-sentiment challenge. The [purchase-prediction project](../projects/customer-purchase-prediction/README.md) explores evaluating models under class imbalance.

## Accuracy versus business usefulness

The revised synthetic dataset contains 10% purchasers. On the held-out 480 sessions, a majority-class baseline has 90% accuracy but detects none of the 48 purchasers. Logistic regression identifies 30 of those 48 at its validation-selected threshold, despite lower overall accuracy. Its ROC AUC is 0.7183, compared with the baseline's 0.5000.

This distinction matters if the objective is identifying promising sessions rather than simply predicting the most frequent outcome. The appropriate operating threshold in a real project would depend on the costs and benefits of false positives and false negatives.
