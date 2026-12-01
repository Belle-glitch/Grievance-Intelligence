# Model card

The live Complaint Lab and CLI check an exact phrase list when a complaint has four words or fewer after redaction. A known phrase receives a category without a model confidence score. An unknown short phrase goes to human review.

For longer text, the evaluated hybrid classifier uses `e5-small` and sends predictions below its calibrated 65% confidence threshold for review. The locally fitted character-only classifier can assign categories when the encoder is unavailable. Redaction and phrase matching remain available on a fresh checkout.

The Phase 3 numbers below measure the fitted classifiers. The later short-phrase behavior is covered by the [live Complaint Lab checks](NLP_LAB_CHECK.md). Both evaluations use synthetic grievances. Findings are advisory.

## Embedding bake-off

All candidates use the same 1,543 sampled synthetic reports. Development metrics rank the candidates and set duplicate thresholds. The table reports quality on held-out test templates. CPU timings are warm singleton means on development examples.

| Candidate | Style | Duplicate F1 | Probe accuracy | Cause purity | CPU ms |
| --- | --- | ---: | ---: | ---: | ---: |
| [minilm](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | overall | 0.654 | 0.649 | 0.305 | 51.94 |
| minilm | en | 0.667 | 0.763 | 0.375 | 45.88 |
| minilm | hi | 0.706 | 0.594 | 0.316 | 55.76 |
| minilm | hinglish | 0.588 | 0.596 | 0.227 | 54.17 |
| [e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | overall | 0.694 | 0.764 | 0.279 | 60.16 |
| e5-small | en | 0.706 | 0.828 | 0.194 | 58.97 |
| e5-small | hi | 0.625 | 0.751 | 0.418 | 57.63 |
| e5-small | hinglish | 0.750 | 0.717 | 0.213 | 63.89 |
| [e5-base](https://huggingface.co/intfloat/multilingual-e5-base) | overall | 0.737 | 0.807 | 0.283 | 156.91 |
| e5-base | en | 0.615 | 0.898 | 0.194 | 139.37 |
| e5-base | hi | 0.833 | 0.843 | 0.443 | 177.16 |
| e5-base | hinglish | 0.769 | 0.687 | 0.200 | 154.18 |
| [labse](https://huggingface.co/sentence-transformers/LaBSE) | overall | 0.680 | 0.670 | 0.226 | 138.48 |
| labse | en | 0.706 | 0.715 | 0.236 | 127.95 |
| labse | hi | 0.667 | 0.766 | 0.241 | 144.42 |
| labse | hinglish | 0.667 | 0.530 | 0.200 | 143.05 |

## Representation ablation

Each representation uses the same sampled training and clean calibration rows. Synthetic scores here use the same sampled held-out templates. The authored holdout is scored in full.

| Representation | Style | Synthetic macro-F1 | Authored holdout macro-F1 |
| --- | --- | ---: | ---: |
| char-ngram | overall | 0.969 | 0.463 |
| char-ngram | en | 0.972 | 0.355 |
| char-ngram | hi | 0.988 | 0.441 |
| char-ngram | hinglish | 0.949 | 0.524 |
| embedding | overall | 0.918 | 0.604 |
| embedding | en | 0.945 | 0.670 |
| embedding | hi | 0.896 | 0.573 |
| embedding | hinglish | 0.914 | 0.570 |
| hybrid | overall | 0.983 | 0.548 |
| hybrid | en | 0.980 | 0.545 |
| hybrid | hi | 0.984 | 0.437 |
| hybrid | hinglish | 0.984 | 0.641 |

## Classifier and calibration

Macro-F1 averages over labels with gold support in the relevant slice. The holdout covers water services. Coverage and precision use the configured confidence threshold. ECE is the 10-bin expected calibration error of top-label confidence.
Across the full synthetic test split, 0 rows have normalized text identical to a training row. Templates remain partitioned and draw from a shared phrase inventory.

| Model and partition | Rows | Macro-F1 | Prototype F1 | Coverage | Abstention | Precision at coverage | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| active synthetic · overall | 9,076 | 1.000 | 0.733 | 1.000 | 0.000 | 1.000 | 0.000 |
| active synthetic · en | 1,749 | 1.000 | 0.685 | 1.000 | 0.000 | 1.000 | 0.000 |
| active synthetic · hi | 3,972 | 1.000 | 0.748 | 1.000 | 0.000 | 1.000 | 0.000 |
| active synthetic · hinglish | 3,355 | 1.000 | 0.731 | 1.000 | 0.000 | 1.000 | 0.000 |
| active hard set · overall | 200 | 0.511 | 0.467 | 0.935 | 0.065 | 0.508 | 0.441 |
| active hard set · en | 50 | 0.476 | 0.360 | 0.940 | 0.060 | 0.511 | 0.428 |
| active hard set · hi | 80 | 0.443 | 0.505 | 0.950 | 0.050 | 0.474 | 0.493 |
| active hard set · hinglish | 70 | 0.578 | 0.463 | 0.914 | 0.086 | 0.547 | 0.427 |
| fallback synthetic · overall | 9,076 | 1.000 | 0.721 | 1.000 | 0.000 | 1.000 | 0.000 |
| fallback synthetic · en | 1,749 | 1.000 | 0.615 | 1.000 | 0.000 | 1.000 | 0.000 |
| fallback synthetic · hi | 3,972 | 1.000 | 0.758 | 1.000 | 0.000 | 1.000 | 0.000 |
| fallback synthetic · hinglish | 3,355 | 1.000 | 0.734 | 1.000 | 0.000 | 1.000 | 0.000 |
| fallback hard set · overall | 200 | 0.396 | 0.433 | 0.945 | 0.055 | 0.413 | 0.551 |
| fallback hard set · en | 50 | 0.325 | 0.272 | 0.880 | 0.120 | 0.409 | 0.554 |
| fallback hard set · hi | 80 | 0.372 | 0.465 | 0.963 | 0.037 | 0.390 | 0.567 |
| fallback hard set · hinglish | 70 | 0.445 | 0.472 | 0.971 | 0.029 | 0.441 | 0.531 |

The active macro-F1 fell by 0.489 from held-out synthetic templates to the authored holdout.

The fallback macro-F1 fell by 0.604 from held-out synthetic templates to the authored holdout.

The active pipeline took 84.49 ms on average and 129.64 ms at the 95th percentile over 24 warm single-complaint calls.

## Frequent errors and limits

- no water predicted as low yield in 6 authored examples.
- low yield predicted as mechanical failure in 3 authored examples.
- mechanical failure predicted as low yield in 2 authored examples.
- leak predicted as burst in 2 authored examples.
- low pressure predicted as irregular hours in 2 authored examples.

The JSON report includes confusion matrices, per-style support, abstention rates, and macro-F1 with abstentions counted as misses. The authored holdout is reserved for final scoring and has no mixed-script or street-lighting labels. Calibration on synthetic data may overstate confidence on other complaint text.
