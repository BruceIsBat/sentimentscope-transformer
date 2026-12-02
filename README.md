# SentimentScope: Transformer Sentiment Analysis on IMDB

A transformer built from scratch in PyTorch to classify IMDB movie reviews as positive or
negative, with a reusable inference class and an optional improved architecture.

## Results

| Model | Validation accuracy | Test accuracy |
|---|---|---|
| DemoGPT (baseline, causal attention) | 79.32% | 76.70% |
| DemoGPTv2 (bidirectional, padding-aware) | n/a | 78.43% |

(Update these numbers to match the final run of the notebook.)

## What's inside

- Data loading and exploration (25,000 train / 25,000 test reviews)
- Custom PyTorch `Dataset` and `DataLoader`s using the `bert-base-uncased` tokenizer
- Transformer built from scratch: attention heads, multi-head attention, feed-forward layers,
  blocks, mean pooling and a classification head
- Training loop and accuracy function
- Checkpoint saving and a `SentimentPredictor` class for inference on new reviews
- Stretch goal: `DemoGPTv2` with bidirectional attention, padding-aware attention and pooling,
  weight decay, gradient clipping and early stopping

## Example

```python
predictor = SentimentPredictor("sentimentscope_checkpoint.pt")
predictor.predict(["A beautifully shot film with a moving story and great performances."])
# [{'label': 'positive', 'positive_prob': 0.92, ...}]
```

## How to run

1. Download `aclImdb_v1.tar.gz` (the Large Movie Review Dataset from Stanford) and place it
   next to the notebook.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `SentimentScope.ipynb` and run all cells.

## Limitations and next steps

- Context is limited to 128 tokens, so the end of longer reviews is cut off.
- Trained from scratch on 22,500 reviews, so accuracy plateaus in the high 70s.
- Next steps: longer context, more regularization, or fine-tuning a pretrained model such as
  DistilBERT.
