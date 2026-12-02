# Model checkpoints

Checkpoints are not stored in git. Running `SentimentScope.ipynb` top to bottom creates:

- `sentimentscope_checkpoint.pt`: baseline `DemoGPT`
- `sentimentscope_v2_checkpoint.pt`: upgraded `DemoGPTv2`

Each file holds the model weights and the config used to build the model, so it can be
reloaded with `SentimentPredictor` / `SentimentPredictorV2` without any other notebook state.
