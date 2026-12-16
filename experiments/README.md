# Retrieval experiments · 16 December 2026

## 1. Test sets

### Main benchmark · 200 questions

The five property brochures supplied 270 passage references. Local Qwen 2.5 3B generated and reviewed questions in a RAGAS-compatible format with seed 42. We accepted 200 of 668 attempts after filtering for formatting, support, numeric accuracy, duplication, overlap and model review. See the [generation audit](testset200.quality.json).

| Question type | [Development](../eval/datasets/testset200.dev.csv) | [Validation](../eval/datasets/testset200.validation.csv) | [Held-out test](../eval/datasets/testset200.test.csv) | Total |
|---|---:|---:|---:|---:|
| Factual | 30 | 15 | 15 | 60 |
| Multi-part | 20 | 10 | 10 | 40 |
| Comparison | 15 | 8 | 7 | 30 |
| Indirect | 15 | 7 | 8 | 30 |
| Numerical | 10 | 5 | 5 | 20 |
| Conversational | 10 | 5 | 5 | 20 |
| **Total** | **100** | **50** | **50** | **200** |

Development guided selection. Validation checked shortlisted configurations several times. We evaluated the 50 test questions only after selecting the final settings. See the [held-out results](#held-out-test-results). The splits share brochures but have disjoint original reference parent IDs. Related questions and use of the same model for generation and review limit generalization.

### Pilot · 24 questions

Two earlier files contained 12 questions each. These questions were excluded from the main benchmark. Pilot results guided the experiments and are reported separately.

## 2. Original baseline

The reconstructed starting configuration uses hybrid MPNet and BM25 search with reciprocal rank fusion, **K=3 and a 0.3 score cutoff**. It indexes plain text without contextual prefixes or reranking. Markdown sections were packed around 1,000 characters with a 2,000-character splitting target. Children used 500 characters with 100 overlap. The index contained 296 children and 64 parents.

For the [baseline rerun](baseline-comparison.json), each query retrieves children and identifies their distinct parents. A reference counts when those parents cover its entire text in the correct brochure, ignoring whitespace. This works across changes to chunk IDs.

- **Evidence recall** averages the fraction of references covered per question.
- **Complete** counts questions with every reference covered. **Hit rate** counts questions with at least one.
- **Mean tokens** sums MPNet tokens across all distinct candidate parents per query, then averages across queries. The agent fetches parents selectively, so this estimates available context volume.

| Split | Run | Evidence recall | Complete | Hit rate | Mean parents | Mean tokens |
|---|---|---:|---:|---:|---:|---:|
| Dev | Baseline | 57.5% | 46/100 | 69% | 2.59 | 948 |
| Validation | Baseline | 67.0% | 27/50 | 80% | 2.66 | 1,066 |

## 3. Experiments

Detailed JSON files named below are local to `experiments/runs/`. Published graphs are in [plots](plots/).

### Pilot findings

- At K=7, lowering the cutoff from 0.30 to 0.25 increased parent ID recall from 85.42% to 91.67%. Lower cutoffs added no recall. On 23 successful RAGAS judgments, context recall rose from 81.59% to 84.06% and precision fell from 70.60% to 67.56%. `threshold-comparison.json` · `ragas.json`
- Qwen decomposed 17 of 24 queries into 44 subquestions. Parent recall stayed at 91.67% and MRR fell from 0.828 to 0.821. We kept the original query. `decomposition.json`
- Document descriptions achieved the highest judged context recall (89.14%). Parent descriptions led precision (64.66%). The model that generated labels also judged relevance. `contextual.json` · `contextual-ragas.json`

<details>
<summary>Earlier pilot runs and plots</summary>

[contextual-ragas.svg](plots/contextual-ragas.svg) · [contextual.svg](plots/contextual.svg) · [decomposition.svg](plots/decomposition.svg) · `reranking-all.json` · [reranking-all.svg](plots/reranking-all.svg) · `reranking.json` · [reranking.svg](plots/reranking.svg) · `retrieval-comparison.json` · [retrieval-comparison.svg](plots/retrieval-comparison.svg) · `retrieval-modes.json` · [retrieval-modes.svg](plots/retrieval-modes.svg) · `retrieval-report3.json` · `retrieval-report5.json` · [threshold-comparison.svg](plots/threshold-comparison.svg)

</details>

### Development comparisons · 100 questions

The next experiments use the original chunk IDs. Child and parent recall measure the fraction of labeled IDs retrieved per question. Parent hit measures at least one match. Parent MRR averages the reciprocal rank of the first match, scoring misses as zero. Compare rows within each run because local and server ranking can differ on ties.

### Hybrid K sweep

Increasing K from 7 to 20 raised complete parent coverage from 63 to 83 questions.

`dev-modes.json`  · [Graph 1](plots/dev-modes-k10-threshold-none.svg)  · [Graph 2](plots/dev-modes-k20-threshold-none.svg)  · [Graph 3](plots/dev-modes-k7-threshold-none.svg)  · [Graph 4](plots/dev-modes.svg)

| Setting | N | Child recall | Parent recall | Parent hit | Parent MRR |
| --- | --- | --- | --- | --- | --- |
| k=7, mode=hybrid | 100 | 67.50% | 72.50% | 82.00% | 0.607 |
| k=10, mode=hybrid | 100 | 70.50% | 77.00% | 86.00% | 0.633 |
| k=20, mode=hybrid | 100 | 78.00% | 88.50% | 94.00% | 0.636 |

### Dense, sparse and hybrid

Dense led parent recall narrowly. Hybrid ranked the first relevant parent highest.

`dev-retrieval-modes.json`  · [Graph 1](plots/dev-retrieval-modes.svg)

| Setting | N | Child recall | Parent recall | Parent hit | Parent MRR |
| --- | --- | --- | --- | --- | --- |
| k=20, mode=dense | 100 | 73.50% | 88.50% | 95.00% | 0.581 |
| k=20, mode=sparse | 100 | 78.00% | 86.50% | 91.00% | 0.604 |
| k=20, mode=hybrid | 100 | 78.00% | 88.00% | 93.00% | 0.65 |

### Cross-encoder reranking

All variants used the same 30 candidates per query. Neither reranker improved parent MRR.

`dev-reranking.json`  · [Graph 1](plots/dev-reranking-hybrid-k10-threshold-none.svg)  · [Graph 2](plots/dev-reranking-hybrid-k7-threshold-none.svg)

| Setting | N | Child recall | Parent recall | Parent hit | Parent MRR |
| --- | --- | --- | --- | --- | --- |
| k=7, mode=hybrid, candidates=30, reranker=none | 100 | 68.00% | 73.50% | 83.00% | 0.636 |
| k=7, mode=hybrid, candidates=30, reranker=minilm | 100 | 62.50% | 68.50% | 76.00% | 0.578 |
| k=7, mode=hybrid, candidates=30, reranker=bge | 100 | 62.00% | 72.00% | 81.00% | 0.562 |
| k=10, mode=hybrid, candidates=30, reranker=none | 100 | 71.00% | 77.00% | 85.00% | 0.638 |
| k=10, mode=hybrid, candidates=30, reranker=minilm | 100 | 68.50% | 77.00% | 84.00% | 0.586 |
| k=10, mode=hybrid, candidates=30, reranker=bge | 100 | 66.00% | 76.50% | 84.00% | 0.566 |

### Contextual indexing

Metadata and full-document labels each recovered five of six initial misses and reached complete coverage on 90 questions. Metadata had the best parent MRR.

`dev-contextual.json`  · [Graph 1](plots/dev-contextual.svg)

| Setting | N | Child recall | Parent recall | Parent hit | Parent MRR |
| --- | --- | --- | --- | --- | --- |
| k=20, mode=hybrid, context=baseline | 100 | 78.00% | 88.50% | 94.00% | 0.636 |
| k=20, mode=hybrid, context=metadata | 100 | 88.00% | 94.50% | 99.00% | 0.787 |
| k=20, mode=hybrid, context=parent | 100 | 88.00% | 93.50% | 97.00% | 0.738 |
| k=20, mode=hybrid, context=document | 100 | 88.00% | 94.50% | 99.00% | 0.756 |

### Review of the six hybrid K=20 misses

These six questions missed every labeled parent in dev-modes.json. I reran them against the configured hybrid store with no cutoff, checked the returned passages and ran local Qwen 2.5 3B RAGAS scoring. The same six missed all labeled parents in that rerun. The assessments below concern the returned child text. No parent expansion or answer generation was performed.

| Development row (1-based) | Topic | What the rerun retrieved | Assessment |
|---|---|---|---|
| 13 | 222 Rajpur exclusive features | Lychee orchards and terraced gardens in other descriptions | Partial support. The returned text misses the full residents-only list including walkways. |
| 30 | Max Towers air quality | The first result describes three-tier air treatment and CO₂ sensors. | Useful alternate answer. The reference specifically cites six air handling units per floor. |
| 44 | Max Towers LEED | The first result explicitly states LEED Platinum. | Correct answer despite an ID miss. Add equivalent references for this question. |
| 46 | Max Towers security | CCTV details for Max Square and general security descriptions | Wrong project for the relevant CCTV passage. The expected camera locations are missing. |
| 54 | Max Towers gym and rooftop garden | The fitness centre is documented. The assigned reference passage mentions wellness but neither requested facility. | Quarantine this question before tuning. The Max Towers Markdown does not substantiate the rooftop garden claim. |
| 79 | Max Square security | Security and CCTV information for 222 Rajpur | Wrong project. The expected passage specifies common areas and basement surveillance. |

The local metadata and full-document indexes each recovered the labeled parents for five cases, missing only row 54. The local baseline missed the same six as the original benchmark.

The judgments in `dev-misses.json` are diagnostic only. The judge gave full context recall to the unsupported rooftop claim and scored the explicit LEED answer below 0.4. Verify project attribution and equivalent passages before treating these scores as evidence of answer quality. The original dataset and benchmark scores are unchanged.

### Joint K and cutoff sweep with metadata

`metadata-grid.json` · `metadata-validation.json`

Eight K values and nine cutoff settings produce 72 combinations. Each local hybrid search uses its own K. Cutoffs are applied to the returned fusion scores, retaining scores at least equal to the cutoff. Each cell shows parent recall. Selection used the fewest average distinct parents within one percentage point of peak development parent recall, breaking ties by parent recall, child recall and then smaller K.

| K | None | .05 | .10 | .15 | .20 | .25 | .30 | .35 | .40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 73.50% | 73.50% | 73.50% | 73.50% | 73.50% | 73.50% | 73.50% | 66.00% | 66.00% |
| 5 | 82.00% | 82.00% | 82.00% | 82.00% | 82.00% | 82.00% | 75.50% | 69.00% | 69.00% |
| 7 | 88.00% | 88.00% | 88.00% | 88.00% | 88.00% | 87.00% | 77.00% | 71.00% | 71.00% |
| 10 | 88.50% | 88.50% | 88.50% | 88.00% | 88.00% | 87.00% | 79.00% | 71.50% | 71.50% |
| 15 | 91.50% | 91.50% | 91.50% | 89.50% | 88.00% | 87.00% | 80.00% | 73.00% | 72.50% |
| 20 | 94.50% | 94.50% | 93.50% | 89.50% | 88.00% | 88.00% | 80.00% | 73.00% | 72.50% |
| 25 | 96.50% | 96.50% | 93.50% | 89.50% | 88.00% | 88.00% | 80.00% | 73.00% | 72.50% |
| 30 | 97.00% | 97.00% | 93.50% | 89.50% | 88.00% | 88.00% | 80.00% | 74.00% | 72.50% |

The selected development run found every expected parent for 93/100 questions with 12.14 unique parents per question on average. The validation comparisons below used the frozen setting and the earlier K=20 control, both without a cutoff.

| Validation index | K | Child recall | Parent recall | Parent MRR | Complete | Avg parents |
| --- | --- | --- | --- | --- | --- | --- |
| metadata | 25 | 94.00% | 98.00% | 0.792 | 48 | 12.52 |
| metadata | 20 | 89.00% | 97.00% | 0.791 | 47 | 10.58 |
| baseline | 25 | 83.00% | 97.00% | 0.724 | 47 | 16.08 |
| baseline | 20 | 79.00% | 95.00% | 0.737 | 45 | 13.54 |

### Token-based child chunking

`token-chunks.json`

The character splitter targets 500 characters with 100 overlap. It merges Markdown sections around 1,000 characters and splits long parents around 2,000. Final merging can exceed that target. The experiment kept all 64 parent boundaries fixed and changed the child splitter to use the embedding model's MPNet tokenizer. The two token settings use target overlaps of 25 and 50 tokens. The table includes special tokens and metadata in peak length. The embedding limit is 384 tokens. Token children have new IDs, so only parent scores are comparable. All rows use the development set with no cutoff.

| Child size | Children | Peak tokens | Over limit | K | Parent recall | Parent MRR | Complete | Avg parents |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metadata | 296 | 503 | 1 | 20 | 94.50% | 0.787 | 90 | 10.28 |
| metadata | 296 | 503 | 1 | 25 | 96.50% | 0.787 | 93 | 12.14 |
| mpnet_128_25 | 277 | 198 | 0 | 20 | 94.50% | 0.788 | 90 | 10.54 |
| mpnet_128_25 | 277 | 198 | 0 | 25 | 97.00% | 0.788 | 94 | 12.45 |
| mpnet_256_50 | 141 | 308 | 0 | 20 | 96.00% | 0.79 | 93 | 13.54 |
| mpnet_256_50 | 141 | 308 | 0 | 25 | 96.50% | 0.791 | 94 | 16.27 |

**Validation follow-up.** The 128-token variant had the highest development parent recall at K=25, so it was the only new chunk size taken to validation. It recovered all labeled parents for 48/50 questions, with 98% parent recall, 100% hit rate and 12.58 parents per query. This matched character-based metadata coverage but lowered parent MRR from 0.792 to 0.740. Both token sizes avoided truncation on this corpus. This earlier trial held parents fixed. The later joint sweep below changed both boundaries and therefore uses source-span coverage. Reindexing also requires new child labels for child-level comparisons.

### Joint token boundary sweep

`chunk-grid.json`

Each row uses hybrid search with metadata, K=25 and no threshold. Parent settings are the soft packing target, hard maximum and overlap. Child settings are the maximum and overlap. All use MPNet tokens. Overlap applies inside oversized sections and recursive splitting may produce less than requested. Some settings produce identical chunks.

Each reference must occur in full within the union of the retrieved parents from the correct source, ignoring whitespace. Evidence recall averages each question’s fraction of covered references. Complete means every reference was covered. This differs from matching positional IDs. The token cost sums distinct retrieved parents before prompt formatting, using MPNet as a proxy for the generation tokenizer.

Development selection minimizes average returned parent tokens within one percentage point of peak recall, excluding configurations over the 384-token embedding budget. Only the selected configuration and character control were run on validation. The held-out set was excluded.

| Run | Parent | Child | Recall | Complete | Avg parents | Avg tokens | Peak embedding tokens |
|---|---|---|---:|---:|---:|---:|---:|
| Development control | characters | 500/100 chars | 96.50% | 93/100 | 12.16 | 4,597 | 503 |
| Development peak | 256/512/25 | 256/50 | 97.00% | 94/100 | 17.42 | 5,444 | 308 |
| Development selection | 256/512/0 | 128/50 | 96.00% | 92/100 | 12.78 | 4,062 | 199 |
| Proposed starting point | 256/512/50 | 128/25 | 96.50% | 93/100 | 13.63 | 4,342 | 198 |
| Validation control | characters | 500/100 chars | 98.00% | 48/50 | 12.52 | 4,731 | 503 |
| Validation selection | 256/512/0 | 128/50 | 98.00% | 48/50 | 12.56 | 4,014 | 199 |

#### Development averages by parameter

Each line averages every combination that used that value. Interactions can change which combination wins.

| Parameter | Tokens | Mean recall | Mean returned tokens |
|---|---:|---:|---:|
| Parent target | 128 | 94.21% | 4,196 |
| Parent target | 256 | 95.28% | 4,725 |
| Parent cap | 256 | 93.44% | 3,749 |
| Parent cap | 512 | 95.25% | 4,550 |
| Parent cap | 768 | 95.54% | 5,082 |
| Parent overlap | 0 | 94.42% | 4,456 |
| Parent overlap | 25 | 94.93% | 4,450 |
| Parent overlap | 50 | 94.89% | 4,475 |
| Child cap | 128 | 93.82% | 3,860 |
| Child cap | 256 | 95.67% | 5,061 |
| Child overlap | 0 | 94.85% | 4,521 |
| Child overlap | 25 | 94.93% | 4,482 |
| Child overlap | 50 | 94.46% | 4,378 |

Reproduce with `uv run python -m eval.studies.chunk_grid`. The JSON parameter order is parent target, parent cap, parent overlap, child cap, child overlap.

### Reproduction

Run `uv run python -m eval.studies.tune_metadata`, `uv run python -m eval.studies.token_chunks`, `uv run python -m eval.studies.chunk_grid` and `uv run python -m eval.baseline` sequentially from the repository root. The last command recreates the comparison locally using in-memory Qdrant. See the [evaluation guide](../eval/RUNNING.md).

## 4. Final choice and comparison

The [runtime configuration](../pdf/retrieval_config.py) produces **294 children and 77 parents**. See the [index build instructions](../README.md#retrieval-configuration).

| Setting | Selected value | Evidence and trade-off |
|---|---|---|
| Parent packing | 256 target, 512 cap, 0 overlap | A soft target permits shorter sections. The 768 cap increased mean recall by 0.29 points over 512 at about 532 extra tokens. |
| Child splitting | 128 cap, 50 overlap | Selected jointly with parent settings for low returned text volume. The selected run peaked at 199 tokens including metadata and special tokens, below MPNet’s 384 limit. |
| Representation | Filename and H1–H3 headings, up to 240 characters | Matched document-generated labels at 94.5% parent recall on development at K=20, with higher first-match ranking and no generation step. The prefix limit was fixed. |
| Search | MPNet and Qdrant BM25 with reciprocal rank fusion | Hybrid delivered the strongest parent MRR in the mode comparison. Dense had slightly higher parent recall. |
| Candidate limit | 25, no cutoff | Chosen on the character-based metadata grid before changing chunk boundaries. K=20 remained competitive on validation. K and cutoff were held fixed in the joint token experiment. |
| Extra stages | No reranker or decomposition | Both rerankers lowered development parent MRR. Decomposition was tested only on the small pilot. |

### Same questions and scoring for all three runs

The control keeps character boundaries while applying the final metadata, K and cutoff settings. Comparing it with the final run isolates the boundary change. [Raw results by split and question type](baseline-comparison.json)

| Split | Run | Evidence recall | Complete | Hit rate | Mean parents | Mean tokens |
|---|---|---:|---:|---:|---:|---:|
| Dev | Baseline | 57.5% | 46/100 | 69% | 2.59 | 948 |
| Dev | Control | 96.5% | 93/100 | 100% | 12.16 | 4,597 |
| Dev | Final | 96.0% | 92/100 | 100% | 12.78 | 4,062 |
| Validation | Baseline | 67.0% | 27/50 | 80% | 2.66 | 1,066 |
| Validation | Control | 98.0% | 48/50 | 100% | 12.52 | 4,731 |
| Validation | Final | 98.0% | 48/50 | 100% | 12.56 | 4,014 |

| Validation question type | Baseline recall | Final recall | Final complete |
|---|---:|---:|---:|
| Comparison | 50.0% | 100.0% | 8/8 |
| Conversational | 60.0% | 100.0% | 5/5 |
| Factual | 66.7% | 100.0% | 15/15 |
| Indirect | 85.7% | 100.0% | 7/7 |
| Multi-part | 65.0% | 90.0% | 8/10 |
| Numerical | 80.0% | 100.0% | 5/5 |

**Overall change.** Validation evidence recall rose from **67% to 98%** and complete coverage rose from **27 to 48 of 50**. The larger retrieval budget increased mean candidate text from 1,066 to 4,014 tokens. These runs measure retrieval coverage. Answer quality, actual prompt cost and latency remain unmeasured.

**Effect of token chunking.** The character control already reached 98% validation recall. Switching boundaries preserved that result while reducing mean candidate text by **15.2%** and peak embedding length from 503 to 199 tokens, within MPNet’s 384-token limit. Development recall fell by 0.5 percentage points, with one fewer complete question. We chose token boundaries for shorter context and predictable embedding length.

### Held-out test results

We froze all settings before running the three configurations on [50 test questions](../eval/datasets/testset200.test.csv) with 67 reference passages. No exact question or original reference parent ID overlapped with development or validation. We used the same local Qdrant source-span evaluation as above. [Per-question scores and aggregates](test-comparison.json) are reproducible with `uv run python -m eval.baseline --test`.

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

**Final versus baseline.** Evidence recall improved by 31 percentage points. The final configuration covered all references for 18 more questions at about 4.3 times the candidate text volume. It found some evidence for every question. Only CSV records 13 (multi-part) and 39 (comparison) had partial coverage, each at 50% with the header counted as record 1.

**Final versus character control.** Token chunking reduced candidate text by 13.1% and recovered complete evidence for one additional comparison question (record 21). The coverage difference rests on a single question. These metrics assess candidate retrieval before selective parent fetching and answer generation.
