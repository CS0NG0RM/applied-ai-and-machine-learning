# Car review analysis with language models

The idea behind this project is to explore how pretrained language models can help a car dealership process customer feedback and support customer service. Instead of training one model from scratch, the notebook uses task-specific models for four different NLP tasks.

## Approach

- Compare DistilBERT and SiEBERT for binary sentiment classification.
- Translate a review excerpt into Spanish and evaluate it against reference translations using BLEU and chrF.
- Extract an answer from a review with an extractive question-answering model.
- Summarize a longer review and check the number of generated tokens.

## What stood out

In the original DataCamp project, the initial sentiment model incorrectly classified a review containing both praise and mechanical complaints. The reviewer praised comfort and ride quality, but reported repeated transmission failures and said they would not purchase another vehicle from the brand. DistilBERT predicted positive; SiEBERT predicted negative.

| Metric | DistilBERT | SiEBERT |
| --- | ---: | ---: |
| Accuracy | 0.80 | 1.00 |
| F1 (positive class) | 0.8571 | 1.00 |

The translation BLEU score was approximately 0.7794, and MiniLM extracted “ride quality, reliability” in response to a question about the brand. These historical figures refer to the five course reviews; selecting a model on the same examples can overstate the improvement.

A second observation was that respecting a token budget does not guarantee a complete sentence. One earlier summary ended with “The engine delivers strong”; a later 53-token version reached “The engine delivers strong performance” but still lacked final punctuation. The notebook checks approximate decoded token count and ending punctuation.

## Testing the mixed-sentiment finding

The notebook compares the original five fictional examples and a separate set of 12 mixed-sentiment reviews, evenly split between positive and negative. These additional reviews deliberately combine favourable and unfavourable details, while the reference labels reflect the reviewer's overall verdict.

The comparison displays every challenge review, its reference label, the rationale for that label, and both model predictions.

<!-- bundled-results:start -->
<!-- bundled-results:end -->

## Run

Install the dependencies from `requirements.txt` and open `analysis.ipynb` in JupyterLab. The notebook reads a small set of original illustrative reviews in `data/reviews.csv` (not the original course dataset). Its translation references are illustrative human-written examples. The notebook also reads `data/mixed_sentiment_reviews.csv` and prints fresh metrics on both sets.

To execute the notebook and refresh the results above, run from this project's directory:

```bash
python run_project.py
```

The runner saves the executed notebook and updates the README after successful execution. It also writes `results.json` with the predictions, translation scores and package versions. The first run downloads several pretrained models and may take time on a CPU. To snapshot the installed environment, optionally run `python -m pip freeze > requirements-lock.txt`.

## Models and background

- [DistilBERT SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)
- [SiEBERT](https://huggingface.co/siebert/sentiment-roberta-large-english)
- [Marian English-to-Spanish](https://huggingface.co/Helsinki-NLP/opus-mt-en-es)
- [MiniLM question answering](https://huggingface.co/deepset/minilm-uncased-squad2)
- [BART CNN](https://huggingface.co/facebook/bart-large-cnn)
- Learning context: [DataCamp — Analyzing Car Reviews with LLMs](https://www.datacamp.com/projects/2046).

The text examples supplied here are fictional. The original course dataset is not redistributed.
