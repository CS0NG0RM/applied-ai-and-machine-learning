# Customer purchase prediction

Can browsing behaviour identify sessions more likely to end in a purchase? This project compares a logistic regression model with a small PyTorch network using simulated online retail data.

## Data and approach

The dataset contains 2,400 sessions and a 10% purchase rate. Features include browsing duration, cart size, repeat visits, traffic source and platform. The data is split into 1,440 training, 480 validation and 480 test sessions; preprocessing is fitted only on the training set.

The neural network uses LeakyReLU and compares standard and class-weighted binary cross-entropy. Validation ROC AUC determines the selected configuration and epoch. Classification thresholds are chosen on the validation set using balanced accuracy. The test set is reserved for final evaluation.

## Held-out results

Results on the 480 held-out test sessions:

| Model | ROC AUC | Average precision | Accuracy | Balanced accuracy | Purchase recall | F1 (purchase) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.5000 | 0.1000 | 0.9000 | 0.5000 | 0.0000 | 0.0000 |
| Logistic regression | 0.7183 | 0.2945 | 0.6104 | 0.6169 | 0.6250 | 0.2429 |
| Generator oracle | 0.7854 | 0.3677 | 0.7083 | 0.7083 | 0.7083 | 0.3269 |

ROC AUC and average precision are the primary ranking metrics. Classification metrics use thresholds chosen on the validation set (except for the fixed majority baseline).

The generator oracle has access to the true simulated probabilities, including information unavailable to either model. Its AUC is a useful reference, not a guaranteed upper bound on this finite test sample.

## What stood out

Predicting no purchase for every session achieves 90% accuracy but identifies none of the purchasers. Logistic regression sacrifices some accuracy at the validation-selected threshold, but identifies 62.5% of purchases and improves balanced accuracy to 0.617.

Because the data generator uses a linear logit, logistic regression is a natural benchmark. The neural network includes a check for nearly constant output, following the original ReLU model's collapse at seed 42.

## Run

From this project directory:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open `model.ipynb` and run all cells. The data is generated locally.

This simulation demonstrates an evaluation workflow; it does not establish performance on real customer data.
