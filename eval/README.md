# Retrieval evaluation

[Full experiments](../experiments/README.md) · [Run evaluations](RUNNING.md) · [Runtime settings](../pdf/retrieval_config.py)

## 1. Test sets

Main benchmark · 5 brochures · 200 questions · 270 reference passages · Qwen 2.5 3B · seed 42

Separate pilot · 24 questions

| Question type | [Development](datasets/testset200.dev.csv) | [Validation](datasets/testset200.validation.csv) | [Held-out test](datasets/testset200.test.csv) | Total |
|---|---:|---:|---:|---:|
| Factual | 30 | 15 | 15 | 60 |
| Multi-part | 20 | 10 | 10 | 40 |
| Comparison | 15 | 8 | 7 | 30 |
| Indirect | 15 | 7 | 8 | 30 |
| Numerical | 10 | 5 | 5 | 20 |
| Conversational | 10 | 5 | 5 | 20 |
| **Total** | **100** | **50** | **50** | **200** |

## 2. Original baseline

Hybrid MPNet + BM25 · K=3 · cutoff 0.3 · plain text

Parents targeted 1,000–2,000 characters. Children used 500 characters with 100 overlap.

| Split | Evidence recall | Complete | Hit rate |
|---|---:|---:|---:|
| Development | 57.5% | 46/100 | 69% |
| Validation | 67% | 27/50 | 80% |

## 3. Experiments

| Experiment | Result |
|---|---|
| Pilot cutoff at K=7 | Parent recall rose from 85.4% at 0.30 to 91.7% at 0.25 |
| Pilot query decomposition | Parent recall stayed at 91.7% |
| Hybrid K sweep | Parent recall at K=7, 10 and 20 was 72.5%, 77% and 88.5% |
| Search mode at K=20 | Parent recall was 88.5% dense, 86.5% sparse and 88% hybrid. Hybrid led MRR at 0.650 |
| Reranking at K=10 | Parent MRR was 0.638 without reranking, 0.586 with MiniLM and 0.566 with BGE |
| Context at K=20 | Parent recall was 88.5% plain, 93.5% parent, 94.5% document and 94.5% metadata |
| K and cutoff · 72 settings | K=25 without a cutoff reached 96.5% parent recall |
| Token children with fixed parents | 128 tokens with 25 overlap reached 97% parent recall at K=25 |
| Parent and child boundaries · 108 settings | Peak evidence recall was 97%. Selected settings reached 96% with 4,062 mean candidate tokens |

## 4. Final choice

| Setting | Selected value |
|---|---|
| Search | Hybrid MPNet + BM25, reciprocal rank fusion, K=25, no cutoff |
| Metadata | Filename and H1–H3 headings, up to 240 characters |
| Parents | 256-token target, 512 maximum, 0 overlap |
| Children | 128-token maximum, 50 overlap |
| Index | 77 parents, 294 children |
| Reranking and query decomposition | Off |

## 5. Baseline comparison

The character control uses the final search and metadata settings with the original chunk boundaries. Evidence recall measures reference text coverage. Complete counts questions with all references covered. Tokens include all distinct candidate parents.

| Split | Run | Evidence recall | Complete | Hit rate | Mean parents | Mean tokens |
|---|---|---:|---:|---:|---:|---:|
| Dev | Baseline | 57.5% | 46/100 | 69% | 2.59 | 948 |
| Dev | Control | 96.5% | 93/100 | 100% | 12.16 | 4,597 |
| Dev | Final | 96.0% | 92/100 | 100% | 12.78 | 4,062 |
| Validation | Baseline | 67.0% | 27/50 | 80% | 2.66 | 1,066 |
| Validation | Control | 98.0% | 48/50 | 100% | 12.52 | 4,731 |
| Validation | Final | 98.0% | 48/50 | 100% | 12.56 | 4,014 |

## 6. Held-out test results

[50 questions · 67 references · per-question scores](../experiments/test-comparison.json)

| Run | Evidence recall | Complete | Hit rate | Mean parents | Mean candidate tokens |
|---|---:|---:|---:|---:|---:|
| Original baseline, K=3 | 67% | 30/50 | 74% | 2.58 | 956.48 |
| Character control, K=25 | 97% | 47/50 | 100% | 12.54 | 4,729.18 |
| **Final token index, K=25** | **98%** | **48/50** | **100%** | **13.14** | **4,111.66** |

| Test question type | Baseline recall | Control recall | Final recall | Final complete |
|---|---:|---:|---:|---:|
| Factual | 73.3% | 100% | 100% | 15/15 |
| Multi-part | 70% | 95% | 95% | 9/10 |
| Comparison | 21.4% | 85.7% | 92.9% | 6/7 |
| Indirect | 87.5% | 100% | 100% | 8/8 |
| Numerical | 100% | 100% | 100% | 5/5 |
| Conversational | 40% | 100% | 100% | 5/5 |

**Final result** · 31 percentage points higher evidence recall than baseline · 18 more questions fully covered · 13.1% fewer candidate tokens than the character control.
