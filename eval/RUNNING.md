# Retrieval evaluation

Run from the repository root with the project environment. Bare CSV names resolve to local files first, then to `eval/datasets/`. Optional experiments live in `eval/studies/`. Run the offline suite with `uv run python -m unittest discover -s eval/tests`.

See the [consolidated results and raw reports](../experiments/README.md). Use a fresh output filename under `experiments/runs/` for new reports. The archived testset200.quality.json is also there.

Run `uv run python -m eval.studies.tune_metadata` for the development grid and validation controls, then `uv run python -m eval.studies.token_chunks` for the MPNet audit and parent-level comparisons. Run `uv run python -m eval.studies.chunk_grid` for the joint sweep. Run `uv run python -m eval.baseline` to compare the original baseline, character control and runtime token settings on development and validation using source spans. Use `uv run python -m eval.baseline --test` to reproduce the frozen test comparison in [test-comparison.json](../experiments/test-comparison.json). This scores the test split only and leaves the development and validation report intact. The tuning scripts write to `experiments/runs/`. Baseline and test comparisons stay in `experiments/`. The production splitter uses `pdf.chunks.chunk_documents(tokenizer=tokenizer)`. Historical CSV generation uses `pdf.legacy_chunks` to keep positional labels stable.

### Generate a split benchmark

```powershell
uv run python -m eval.gen --size 200 --output testset200.csv --weights 60 40 30 30 20 20
uv run python -m eval.retrieval testset200.dev.csv --mode hybrid --k 7 --output experiments/runs/dev-results.json
```

The local generator calls Ollama on localhost using qwen2.5:3b by default. Set --model to another installed model. The six weights represent factual, multi-part, cross-project comparison, indirect, numerical and conversational prompts. Labels describe the requested style and can overlap. The generator draws from all usable, uniquely mappable passages. It assigns parents to development, validation and test partitions before generation. The same projects can occur across partitions.

Use the .dev.csv file for tuning, .validation.csv for choosing a configuration, and .test.csv only for final testing. The combined CSV includes all three. The .quality.json file records quotas and rejection counts. Repeat an interrupted command with the same source files to resume from .eval-cache/generation. Progress is saved per attempt and --batch-size controls the progress reporting interval. Choose a fresh output name for a new run.

Custom prompts generate and review the samples locally before RAGAS Testset validation and ID mapping. Fuzzy matching checks the two original .ids.csv datasets and the current run. Automated review can miss unsupported claims. For the stock RAGAS generator with its own synthesizers and provider settings, use `uv run python -m eval.studies.native --size 50 --output native.csv`. Native generation does not create the custom splits.

### Compare contextual retrieval

```powershell
uv run python -m eval.studies.contextual --output experiments/runs/contextual.json
uv run python -m eval.studies.contextual --score-saved experiments/runs/contextual.json --output experiments/runs/contextual-ragas.json
```

The first command builds four isolated local Qdrant collections under .eval-cache/contextual/qdrant and writes a JSON report and SVG. It uses the same Markdown corpus, positional IDs, dense and BM25 encoders and hybrid retrieval across all variants. The baseline is rebuilt locally. Compare within this run because local fusion and tie ordering can differ from the production server.

| Variant | Searchable text |
| --- | --- |
| baseline | Original child |
| metadata | Source filename and available Markdown headings, then child |
| parent | Short child-specific label generated from its parent and nearby passages, then child |
| document | Short child-specific label generated with the full brochure, then child |

Use --variants baseline metadata for a quick run without generation. Defaults are K=7 and no cutoff. Use --threshold 0.3 for a separate cutoff experiment. Only original child text reaches the judge. Scores for parents measure ID coverage. This benchmark does not change production or score generated answers.

Context generation and judging use local Ollama with qwen2.5:3b by default. Choose another installed model via --model. Allow room for a 16384-token context. Labels, judgments and local indexes are cached on disk. Keep the Markdown and test files unchanged when using --score-saved, which replays the exact retrieved child IDs. Use --ragas on the first command to run both steps together. The same model can introduce correlated errors, so review improvements on a held-out set before deploying.

### Compare LLM query decomposition

```powershell
uv run python -m eval.retrieval --decompose --mode hybrid --k 7 --plot --output experiments/runs/decomposition.json
```

The planner uses Ollama at 127.0.0.1:11434 with qwen2.5:3b by default. Choose another installed local model with --planner. The planner receives each distinct question without answers or retrieved passages. The model decides whether to return an empty list or two to four standalone subquestions. Inspect subquestions in the decomposed details. Planner failures appear as errors and are excluded from means. Optional --ragas uses the separately configured judge.

The baseline and decomposed runs share original search results. For split questions, the evaluator interleaves the original ranking and each subquestion ranking, taking one result per list per round and skipping duplicate children. It keeps the same final K, with additional searches for each subquestion. Optional reranking follows fusion and scores against the original question. Defaults are hybrid, K=25 and no cutoff. This experiment leaves production unchanged.

### Compare cross-encoder rerankers

```powershell
uv run python -m eval.retrieval --mode hybrid --candidates 30 --reranker none minilm --k 7 --plot --output experiments/runs/reranking.json
```

Add bge after minilm to include BAAI/bge-reranker-base. MiniLM uses cross-encoder/ms-marco-MiniLM-L-6-v2. Weights download on first use and scoring runs locally. The built-in defaults with --reranker are hybrid, 30 candidates, no threshold and K=25. Each query shares its candidates across rerankers and K values within a mode and threshold. The none baseline takes the first K from this pool, which can differ from a direct K-result search. The model scores the query against each child passage before truncating to K. Parent metrics use the reordered child IDs and their parent metadata. Optional --ragas scores the final passages. Compare MRR for first-match ranking and recall for coverage. Production search is unchanged.

### Compare retrieval modes

```powershell
uv run python -m eval.retrieval --mode dense sparse hybrid --k 7 --plot --output experiments/runs/retrieval-modes.json
```

All modes reuse the existing hybrid collection. With --mode, K defaults to 25 and the score threshold defaults to None because the modes use different score scales. Runtime defaults live in pdf/retrieval_config.py. For a mode-specific sweep, use --mode hybrid --threshold 0.25 0.3. Multiple modes, K values and thresholds run every combination, with one SVG per K and threshold pair. Mode reports use keys such as k=7,mode=dense. The --tool option selects a custom search instead of the built-in modes.

### Compare thresholds and K

Compare thresholds at K=7 and generate SVG charts, or plot an existing multi-K report offline.

```powershell
uv run python -m eval.retrieval --k 7 --threshold 0 0.1 0.2 0.25 0.3 0.35 0.4 --plot --output experiments/runs/threshold-comparison.json
uv run python -m eval.plots experiments/runs/retrieval-comparison.json
```

With --threshold, K defaults to 25. Multiple K values run every combination and --plot writes one SVG per K. Threshold reports use keys like k=7,threshold=0.3. A custom tool must accept score_threshold for these runs. Without --threshold the default search has no cutoff. Returned precision counts distinct reference child IDs divided by actual chunks returned, excluding empty results and unresolved references. Unmatched IDs can still contain useful text. Use --ragas to assess semantic relevance. Graphs average eligible questions across files.

```powershell
uv run python -m eval.retrieval --k 1 3 5 7 10 15 20 --output experiments/runs/retrieval-comparison.json
uv run python -m eval.retrieval testset.ids.csv testset1.ids.csv --k 3
uv run python -m eval.retrieval testset.csv testset1.csv --k 5 --output experiments/runs/top5.json
uv run python -m eval.retrieval testset.ids.csv --tool tools.tools:search_child_chunks --ragas --output experiments/runs/judged.json
```

With no files specified, both testset.ids.csv and testset1.ids.csv are evaluated. Put explicit file names before --k. Each distinct positive K runs a fresh search per question. A single K (default 25) keeps datasets at the JSON root. Multiple K values group datasets under keys such as "1" and "3". The averages field counts returned chunks and distinct parents per successful search, including empty searches. The terminal displays a comparison with recall and hit rates as fractions.

The built-in CLI searches only the token index. Historical CSV references are remapped to unique containing passages within the same source. Check metric counts because split or ambiguous references can be excluded. Use eval.studies.chunk_grid to compare token boundaries by evidence spans. Searches never create a collection. The optional RAGAS judge uses structured output from the chat model selected in llm/config.py and can send questions, reference answers and retrieved text to that provider for every K. Run without --ragas first to shortlist values.

Pass a different tool with --tool module.path:function or call the async API directly.

```python
from eval.retrieval import evaluate
from pdf.chunking import search_by_mode as search_child_chunks

report = await evaluate(search_child_chunks, ["testset.ids.csv", "testset1.ids.csv"], k=3)
```

The retriever accepts query and limit as keywords. Return a ranked list of LangChain Documents from a synchronous or asynchronous function, LangChain tool, or content_and_artifact tool with the list in its artifact. Each document needs parent_id in metadata. Older records without child_id match by normalized text and parent ID. A null retrieved child ID means an old record could not be mapped to a gold passage.

## Reading retrieval-report.json

Each file has its own per-question scores, macro averages and sample counts. Precision divides distinct correct IDs by K even if fewer results pass the threshold. Recall divides distinct correct IDs by distinct reference IDs. Hit rate measures whether any matched. MRR uses the reciprocal rank of the first match, or zero. Parent scores use parent IDs at the same child ranks. They measure parent coverage before MongoDB fetches. This benchmark calls the search tool directly and does not run the agent.

Empty searches score zero. Failed calls are listed separately and excluded from averages. The CLI exits unsuccessfully on retrieval or judge errors or if a file yields no metrics. Unresolved reference IDs exclude that question at the affected level. Check sample counts before comparing runs. RAGAS context precision and recall use the reference answer and ranked text independently of IDs.

## Maintaining the references

```powershell
uv run python -m eval.references testset.csv testset1.csv
uv run python -m unittest discover -s eval/tests
```

The first command writes sibling .ids.csv files. Each reference context has one aligned child and parent ID. Matching ignores leading RAGAS hop tags and whitespace differences. Missing or ambiguous matches become JSON null. Raw CSVs require the original markdown_files directory. The enriched CSVs can run without it. IDs are positional within each source and valid for the same document and chunking version. Regenerate mappings and refresh the index together after changes. The offline integration test checks the two supplied CSVs against the original local Markdown corpus.

## Agent answer evaluation

Run from the repository root. The default generator uses Groq GPT-OSS and requires `GROQ_API_KEY`. Pass `--ollama` to use local Ollama with `LLM_MODEL_NAME` (default `qwen3.5:4b`). Scoring uses Gemini with `GEMINI_API_KEY` and `GEMINI_MODEL_NAME` for RAGAS answer correctness, answer relevancy, and faithfulness.

```powershell
uv run python -m eval.workflow --ollama --reviewed --full --stage generate --output experiments/runs/ollama-fixed
uv run python -m eval.workflow --ollama --reviewed --full --stage score --output experiments/runs/ollama-fixed
```

Use the same options to resume. Completed answers and scores are reused from each question's numbered JSON file. Choose a fresh `--output` after changing models, prompts, or the index. Use `--stage report` to regenerate `results.csv` and `summary.json` offline, or omit `--stage` to generate and score. `--concurrency` caps concurrent questions and `--limit` selects the first rows for a quick check. Missing scores are excluded from metric means.

`--gemini-rpm` paces new Gemini scoring calls across all metrics in one process and defaults to 10. Lower it if your quota is smaller or other jobs share the project. SDK retries and daily or token quotas still apply.

The default dataset is a fixed sample of 20 development questions. `--reviewed` selects the source-checked questions. With `--full`, it uses all 200 rows from [workflow200.v2.csv](datasets/workflow200.v2.csv). Use `--reviewed --split dev`, `validation`, or `test` to select one split from that file. Full and split runs share checkpoints under `workflow200-v2`. Split reports go in their own subdirectories. Runs without `--reviewed` use the original benchmark questions and references.
