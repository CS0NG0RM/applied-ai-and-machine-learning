# Applied AI and Machine Learning

Two small projects where I practised using pretrained language models and evaluating classifiers. Each project folder has its own notebook, data and README.

## What I learned

### [Car review analysis](projects/car-review-analysis/)

I used Hugging Face pipelines for four tasks on car reviews: sentiment classification, English–Spanish translation, extractive question answering and summarisation.

- **Mixed reviews are where sentiment models fail.** In the original five DataCamp reviews, DistilBERT read a review that praised the ride but reported repeated transmission failures as positive. SiEBERT classified it correctly (accuracy 80% → 100%).
- **Five examples can reveal a failure, but not choose a model.** I wrote a separate set of 12 mixed-sentiment reviews, with a reason for each label, to test the finding further.
- **A length limit doesn't guarantee a usable summary.** One BART summary stopped mid-sentence at "The engine delivers strong", so the notebook also checks for a complete ending.
- **BLEU on a single sentence says little**, so I report chrF alongside it.

### [Customer purchase prediction](projects/customer-purchase-prediction/)

I built a binary classifier on simulated retail sessions with a 10% purchase rate, comparing a majority baseline, logistic regression and a small PyTorch network.

- **Accuracy can mislead.** Predicting "no purchase" for every session scores 90% but finds none of the 48 purchasers in the test set. Logistic regression finds 30 of 48 (ROC AUC 0.718).
- **The simpler model is the benchmark.** The data has a linear structure, so the network has to beat logistic regression to justify itself.
- **A network can silently learn nothing.** My first ReLU version gave every session the same score at one seed; its loss simply matched the base rate. I switched to LeakyReLU and added a check that fails if the output is constant.
- **The test set is used once.** Thresholds, epochs and the loss weighting are all chosen on a separate validation split.

## Running the notebooks

From a project folder:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

For CPU-only PyTorch on Linux or Windows, first run `python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu`. The language models download several GB on the first run. The purchase project needs no external data.

## Sources

The car review project builds on DataCamp's [Analyzing Car Reviews with LLMs](https://www.datacamp.com/projects/2046). The reviews in this repository are my own fictional examples; the course data is not redistributed. The purchase data is generated in the notebook.
