# Training run records

The [primary logs](primary/) document the three training stages behind the **75.6%** checkpoint.

| Stage | Examples | Updates | GPU hours | Records |
| --- | ---: | ---: | ---: | --- |
| 1 | 59,794 | 1,869 | 6.781 | [Configuration](primary/stage-1/train_config.json) · [Loss and learning rate](primary/stage-1/log_history.jsonl) · [Compute](primary/stage-1/run_summary.json) |
| 2 | 37,678 | 1,178 | 7.331 | [Configuration](primary/stage-2/train_config.json) · [Loss and learning rate](primary/stage-2/log_history.jsonl) · [Compute](primary/stage-2/run_summary.json) |
| 3 | 26,257 | 821 | 4.978 | [Configuration](primary/stage-3/train_config.json) · [Loss and learning rate](primary/stage-3/log_history.jsonl) · [Compute](primary/stage-3/run_summary.json) |

The stage 3 configuration, loss history, and run summary came from the archived final training run. The [console log](primary/stage-3/stage3_full_kaggle_log.txt) is included with environment account identifiers redacted. The training figures, dataset fingerprints, and checkpoint hashes are preserved.

The [final weight record](primary/stage-3/final_weights.json) matches the SHA-256 of the publicly hosted merged checkpoint. [Official development evaluation](../evaluation/primary/official-score.txt)
