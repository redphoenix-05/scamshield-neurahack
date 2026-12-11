# ScamShield BD: NeuraHack 2026 Preliminary

Every experiment is a single self-contained notebook in its own folder, next to the predictions it produced:

```
notebookvN/
├── notebookvN.ipynb   # the notebook
└── submission.csv     # its test-set predictions (only for runs that finished)
```

All notebooks share the same data, validation split, metrics and output format, so they can be compared directly.
They fall into three families:

1. **TF-IDF + logistic regression** (CPU): v1, v12, v16, v18, v19, v20
2. **Fine-tuned encoder transformers** (GPU): v6, v7, v9, v10, v11, plus tuned variants v13, v14, v15
3. **QLoRA-fine-tuned LLMs** (GPU): v2, v3, v4, v5, v8

## Notebooks

| Folder | Built on | Approach | `submission.csv` | Public LB |
|---|---|---|---|---|
| `notebookv1` | scikit-learn | **Baseline.** Team-written synthetic data generator + word and char TF-IDF features + logistic regression (C = 8), one model per task | yes | **0.97183** |
| `notebookv2` | `Qwen/Qwen3-14B` | 4-bit NF4 QLoRA (r = 16), 12k training rows | no (cancelled) | – |
| `notebookv3` | `Qwen/Qwen3-8B` | 4-bit NF4 QLoRA (r = 16), 16k training rows | no | see note ¹ |
| `notebookv4` | `google/gemma-3-12b-it` | 4-bit NF4 QLoRA (r = 16), 8k training rows | no (not run) | – |
| `notebookv5` | `google/gemma-3-27b-it` | 4-bit NF4 QLoRA (r = 16), 4k training rows | no (not run) | – |
| `notebookv6` | `FacebookAI/xlm-roberta-large` | Full fine-tune, multi-task head, LR 1e-5, 1 epoch | yes | **0.96100** |
| `notebookv7` | `google/rembert` | Full fine-tune (batch 16 × accum 2 after an out-of-memory error at batch 32) | no (not run) | – |
| `notebookv8` | `google/mt5-xl` | 4-bit NF4 QLoRA (r = 16), 20k training rows, LR 3e-4 | no (not run) | – |
| `notebookv9` | `csebuetnlp/banglabert_large` | Full fine-tune, LR 1e-5 | yes | not submitted |
| `notebookv10` | `csebuetnlp/banglishbert` | Full fine-tune, LR 3e-5 | yes | **0.92974** |
| `notebookv11` | `microsoft/infoxlm-large` | Full fine-tune, LR 1e-5 | yes | **0.96230** |
| `notebookv12` | scikit-learn | v1 improved: 2 generator seeds (2 × 100k rows) + cross-word char 3–6 n-grams + C = 16 | yes | not submitted |
| `notebookv13` | `microsoft/infoxlm-large` | v11 tuned: `sample.csv` added to training (×40, half corrupted) + label smoothing 0.1 | yes | not submitted |
| `notebookv14` | `FacebookAI/xlm-roberta-large` | v6 tuned: same tuning as v13 | yes | **0.95288** |
| `notebookv15` | `csebuetnlp/banglishbert` | v10 tuned: same tuning as v13 | yes | not submitted |
| `notebookv16` | scikit-learn | v12 recipe with 4 generator seeds (400k rows) | yes | **0.95567** |
| `notebookv18` | scikit-learn | v1 with stronger regularisation, C = 4 | yes | **0.97172** |
| `notebookv19` | scikit-learn | v1 with stronger regularisation, C = 2 | yes | not submitted |
| `notebookv20` | scikit-learn | v1 features + soft-voting ensemble of logistic regressions (C = 2, 4, 8; probabilities averaged) | yes | **0.97179** |

There is no notebookv17. Version 17 was an analysis step (overfitting curve and retuning of v16), not a submission notebook.

¹ The leaderboard record has an entry named `notebook-v3` scoring 0.97205, but no notebookv3 run output exists, and the
run was still queued at the time. That entry probably came from a different submission. Check it before relying on it.

## Approach details

### TF-IDF family (v1, v12, v16, v18–v20)

* No labelled training data is provided (`test.csv` is unlabelled), so each notebook first generates labelled synthetic
  messages with a team-written compositional generator built from scenario templates.
* Features: word and character TF-IDF n-grams. Models: one logistic regression per task (Task A label, Task B
  techniques as one-vs-rest with tuned thresholds, Task C).
* v12 and v16 add generator data and cross-word character features. v18 and v19 vary only the regularisation strength.
  v20 averages three regularisation strengths.

### Encoder transformers (v6, v7, v9–v11, v13–v15)

* Backbone + one 18-output head: Task A softmax, Task B sigmoid, Task C softmax. The loss is
  `CE_A + BCE_B (fraud rows only) + 0.5 · CE_C`.
* AdamW, linear warmup (6%), 1 epoch, gradient clipping 1.0, fp16, seed 42, Kaggle 2× T4. Technique thresholds and the
  temperature are tuned on the holdout.
* **Tuned variants (v13–v15)** add the 86 `sample.csv` rows to training (40 copies, every second one corrupted) and use
  label smoothing 0.1. Both changes aim at the real test distribution instead of the generator.

### LLMs (v2–v5, v8)

* 4-bit NF4 quantisation + LoRA (r = 16) on the same multi-task objective. They are trained on a subset of the generator data
  because of GPU time limits, and long runs are sharded.

## Evaluation

* **Validation.** 20% of the scenario templates are held out (`GroupShuffleSplit`, seed 42), so the model has never seen
  their phrasing. `sample.csv` and 5 corrupted copies of it are also used.
* **Composite proxy.** The official metric weights, applied to these local metrics.

## Results and conclusion

* **The local proxy does not predict the leaderboard.** The transformers (v6, v11, v14) and v16 beat v1 locally by 2–4
  points, but lost 0.009–0.019 on the public leaderboard. They fit the team's own generator, while the test set was
  written by other authors.
* **v1, v18 and v20 tie** (within 0.00011 of each other), which is below the resolution of a 30% public split.
* **Final selection: notebookv1 (0.97183) and notebookv20 (0.97179).** v20 averages three regularisation strengths, so it
  depends less on any single setting. That makes it the safer choice for the private split.

## How to run

* **TF-IDF notebooks:** CPU only. Attach the competition data, then *Run All*.
* **Transformer and LLM notebooks:** enable **GPU** and **Internet**, attach the data (Gemma: also accept the licence and
  attach `google/gemma-3` from Kaggle Models), then *Run All*.

## Declarations

No external datasets and no APIs. Pretrained checkpoints (transformer and LLM notebooks only) are downloaded from
Hugging Face / Kaggle Models under their licences. `sample.csv` is used for training only where stated above. `test.csv`
is used for inference only: no pseudo-labelling and no fitting on test text. Seed 42 throughout. The TF-IDF variants add
generator seeds 4242, 424242 and 42424242.
