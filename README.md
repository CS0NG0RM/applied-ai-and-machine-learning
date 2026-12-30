# Applied AI and Machine Learning

A small collection of practical projects exploring how machine learning and language models can support business decisions and everyday workflows.

My background is in strategy consulting and analytics. I'm interested in connecting business problems with technical solutions, particularly in understanding how models perform, where they fail and what makes their outputs useful in practice.

## Projects

| Project | Focus | Tools |
| --- | --- | --- |
| [Car review analysis](projects/car-review-analysis/) | Sentiment classification, translation, question answering and summarization | Hugging Face Transformers, pandas, Evaluate |
| [Customer purchase prediction](projects/customer-purchase-prediction/) | Binary classification, neural networks and evaluation at a 10% conversion rate | PyTorch, pandas, scikit-learn |

The car review project builds on a DataCamp learning project. The purchase prediction notebook is a separate portfolio demonstration using generated customer-session data, not certification assessment material.

## Selected observations

- Switching from DistilBERT to SiEBERT corrected the mixed-sentiment error in the original five-review course experiment (80% to 100% accuracy). The repository includes a separate 12-review challenge for further testing.
- Predicting no purchase for every session achieves 90% accuracy but detects none of the purchasers in the simulated test set. Logistic regression achieves 0.7183 ROC AUC and identifies 30 of 48 purchasers at its validation-selected threshold. The revised neural network still needs an end-to-end run.

## Running the notebooks

Each project has its own requirements and instructions. From its project directory, create a Python environment, install the dependencies and launch JupyterLab:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

On Linux or Windows, if you only need CPU execution, install the CPU version of PyTorch in the activated environment *before* installing the project requirements:

```bash
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
```

See the [PyTorch installation guide](https://pytorch.org/get-started/locally/) for other platforms. The language models require internet access on the first run and several GB of storage. The purchase prediction project runs on CPU and needs no external dataset.

These are learning-oriented prototypes, not production systems.
