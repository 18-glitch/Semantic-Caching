# Semantic caching and cost-aware routing for RAG

A question-answering system over 15 machine-learning papers, built to measure one thing honestly: how much a semantic cache and a cost-aware router can cut the cost and latency of a RAG chatbot, and what they cost in wrong answers.

## Headline result

Measured on a synthetic 400-query test stream: popular questions repeat, many queries are paraphrases, some are near-miss questions that look similar but need a different answer, and off-topic questions are 28% of the test questions (about 38% of the stream queries, because popular questions repeat). The baseline is the large model with 5 retrieved chunks and no cache.

| System | Cost per query | Mean latency | LLM calls | Accuracy proxy | Wrong answers served by the cache |
|---|---|---|---|---|---|
| Baseline (large model, top-5, no cache) | $0.000157 | 852 ms | 400 | 0.96 | 0 |
| Semantic cache only | $0.000038 (76% cheaper) | 243 ms (71% faster) | 93 | 0.96 | 2 |
| Router only (skip, small model, top-10) | $0.000079 (50% cheaper) | 644 ms (24% faster) | 247 | 0.94 | 0 |
| Cache plus router (final system) | $0.000024 (85% cheaper) | 229 ms (73% faster) | 74 | 0.94 | 2 |

The final system makes 81% fewer model calls, at a cost of about 2 points of accuracy (from the router's smaller model) and 2 wrong cached answers in 400 queries (0.5%). Read the limitations section before quoting these numbers: the stream is synthetic, the numbers are composed from separately measured components, and the accuracy figure is a proxy.

![Final system comparison](results/charts/final_system_comparison.png)

## How it works

1. **Ingest.** 15 arXiv PDFs, split into 3,268 chunks (500 characters, 50 overlap), embedded with all-MiniLM-L6-v2 and stored in ChromaDB with cosine distance. Chunk ids are content hashes, so re-ingesting is idempotent.
2. **Answer.** Retrieve the top chunks, then prompt the model to answer only from them and to say it could not find the answer otherwise.
3. **Two-tier cache.** First an exact match on the normalized query. Then embedding nearest neighbours (similarity at least 0.60, top 3), each checked by a cross-encoder (cross-encoder/quora-distilroberta-base). A hit is served only if the best score is at least 0.95.
4. **Invalidation.** Every cached answer stores the ids of the chunks it used. When a paper changes, only the answers that used its chunks are evicted. When a paper is added, answers built on weak retrieval are evicted too, since the new text might now answer them.
5. **Router.** If the best retrieved chunk is weakly similar to the query (below 0.46), skip the LLM and answer "could not find". Otherwise use the small model with 10 retrieved chunks.

Models: gpt-oss-120b (large) and gpt-oss-20b (small) through the Groq API, reasoning effort set to low, temperature 0. Costs use assumed list prices (large 0.15 and 0.60, small 0.075 and 0.30 USD per million input and output tokens); the free tier itself costs nothing.

## Findings

**1. A similarity threshold alone cannot separate paraphrases from near-misses.** A near-miss is the original question with one word changed, so it is more similar to the original (median cosine 0.93) than a real paraphrase is (0.86). At a threshold of 0.84 a bi-encoder matched 50% of paraphrases and 49% of near-misses.

**2. A cross-encoder verifier removes most of that problem.** On the tuning pairs it matched 21% of paraphrases and 2% of near-misses at 0.95 (precision 0.98). It is strict: heavily reworded and keyword-style paraphrases often score near zero, so recall is limited.

![Hit rate and false hits](results/charts/hit_rate_vs_false_hits.png)

| Threshold (test stream) | Hit rate | Wrong answers served | Cost saved |
|---|---|---|---|
| Exact match only | 0.70 | 0 | 69% |
| 0.50 | 0.82 | 25 | 81% (75% from correct hits) |
| 0.80 | 0.80 | 3 | 79% |
| 0.90 | 0.79 | 2 | 77% |
| **0.95 (chosen in advance on dev data)** | **0.77** | **2** | **76%** |
| 0.98 | 0.72 | 0 | 70% |

The best possible hit rate on this stream (a perfect cache with no wrong answers) is 0.87. The 2 wrong answers at 0.95 are the same near-miss query asked twice, with a verifier score of 0.954, just over the line. A lookup costs about 11 ms to embed plus 36 ms per cross-encoder candidate pair, against roughly 870 ms for a model answer.

**3. Chunk-level invalidation avoids stale answers at a fraction of the flush cost.** With 93 cached entries, changing one paper evicts 13% of them on average (range 4% to 33%) instead of 100%. For lora.pdf, replaying the stream without invalidation served 59 of 400 queries from answers built on the old paper; chunk-level invalidation served 0, and refilling cost 81% less than a full flush. Evicting answers with a best retrieval similarity below 0.50 after a document is added removed 13 of the 16 "could not find" answers in the cache (19 entries evicted in total).

**4. Retrieval depth mattered more than model size.** Moving from 5 to 10 retrieved chunks raised the small model's accuracy on hard questions from 0.55 to 0.71 and on easy questions from 0.91 to 0.97, and at 10 chunks the small model matched the large one at about half the cost.

**5. A skip rule on retrieval similarity removes the LLM call for off-topic queries at no accuracy cost.** The bar (0.46) is the midpoint of the gap on the tuning questions. On the test questions all 8 off-topic ones were skipped and none of the on-topic ones.

| Router policy (36 test questions) | Accuracy | Cost per query | Versus always-large top-5 |
|---|---|---|---|
| Always large, top-5 (baseline) | 0.88 | $0.000174 | n/a |
| Always large, top-10 | 0.89 | $0.000255 | 47% more expensive |
| Skip + large, top-5 | 0.88 | $0.000144 | 17% cheaper |
| Skip + small, top-5 | 0.86 | $0.000068 | 61% cheaper |
| **Skip + small, top-10 (final)** | **0.89** | **$0.000112** | **36% cheaper** |
| Oracle (best config per question, not achievable) | 0.96 | $0.000080 | 54% cheaper |

The skip + small policies form the cost-quality frontier. The final policy was picked after seeing all three tables (tuning, test, and combined), so treat it as chosen post hoc; it is the combination of two findings made on tuning data.

![Router policies](results/charts/cost_vs_accuracy.png)

**6. Negative results.** Escalating to the large model, or retrying with more chunks, when the small model refuses to answer did not help on the test questions (the small model never refused there). The oracle shows 7 points of headroom (0.96 against 0.89), but I found no signal to capture it, and with only a handful of questions where the models differ I did not try a learned selector.

## Evaluation design

- **Corpus:** 15 arXiv papers (Transformer, BERT, RoBERTa, BART, T5, GPT-3, scaling laws, InstructGPT, chain-of-thought, LoRA, RAG, DPR, Sentence-BERT, FrugalGPT, RouteLLM).
- **Question set:** 69 questions (33 easy single-fact, 21 hard multi-passage, 15 off-topic) in data/eval/eval_set_v2.jsonl. Drafts were generated by an LLM from the stored chunks, then reviewed with LLM assistance. [TODO: state how many reference answers you checked by hand against the PDFs.] The first batch of hard questions had a 21% review yield (14 of 68 kept), mostly because related passages from different papers rarely share a real question.
- **Judge:** gpt-oss-120b grades each answer against the reference (correct, partial, incorrect). It is the same model family as one of the systems under test, and it was inconsistent on at least one question.
- **Splits:** by question, never by variant. The cache threshold was chosen on a dev half and reported on a test half; the router has its own split (33 dev, 36 test).
- **Paraphrases and near-misses:** drafted by an LLM and checked by a second LLM call, then reviewed.The automatic check was good for paraphrases (2 of 231 failed review) and poor for near-misses (34 of 91 failed review, including 29 of the 66 generated ones: a different question is not necessarily one with a different answer), so near-misses were filtered by review.
- **Test stream:** 400 queries over the 29 cache-test questions with Zipf-skewed popularity: targeted 25% original wording, 10% changed case or punctuation, 50% paraphrases and 15% near-misses (realized: 94, 43, 217 and 46 queries). A cache hit that serves an answer stored under a different intent counts as a wrong answer (false hit).

## Limitations

- The question set is small (69 questions; 21 hard; the test split has 4 to 11 hard questions). One question moves a score by 3 to 5 points, so small differences are noise. There are no confidence intervals, and there is one stream and one random seed.
- The stream is synthetic. The near-miss share (targeted at 15%, realized at 11.5%: 46 of 400 queries) is a stress ratio, and the share of off-topic queries (28% of test questions, about 38% of stream queries) drives the router's savings; real traffic would differ.
- The final comparison is composed from separately measured pieces, not one live end-to-end run. It assumes a paraphrase costs about what its original question cost. The accuracy proxy is the graded verdict of each query's original question, and it excludes near-miss queries (they have no reference answer), so it does not show the 2 wrong cached answers.
- Costs use assumed list prices. Free-tier rate limits shaped run times; latency excludes rate-limit waits and the judge.
- Reference answers and labels were LLM-assisted. Errors are possible, and some failures (for example the "what does BERT stand for" question) are retrieval misses, not model errors.
- Retrieval is the main bottleneck: about half of the needed chunks for cross-paper questions never reach the model, even at 10 chunks. Hybrid search, a reranker, or diversity-aware retrieval are the obvious next steps.

## How to run

Requires Python 3.10 or newer and a Groq API key.

```
pip install -r requirements.txt
copy .env.example .env
```

Put your key in `.env`, then:

```
python scripts\download_pdfs.py
python -m src.ingest
```

Quick path, using the committed evaluation files in data\eval:

```
python run_eval.py --model large
python run_eval.py --model small
python run_eval.py --model small --top-k 10 --types easy,hard
python run_eval.py --model large --top-k 10 --types easy,hard
python run_stream_v2.py --model small
python run_semantic_v2.py --model small
python run_invalidation_v2.py --model small --source lora.pdf
python analyze_router_v2.py
python run_final_v2.py
python make_charts.py
```

Free-tier rate limits make each evaluation run take 10 to 15 minutes. Runs resume where they stopped; delete the matching file in results\ before re-running after changing the question set.

## Repository layout

| Path | Purpose |
|---|---|
| src\ | ingestion, retrieval, LLM calls, exact cache, semantic cache with invalidation, cached wrapper |
| data\eval\ | question sets, variants, dev pairs, splits, test streams |
| scripts\download_pdfs.py | downloads the 15 papers |
| run_eval.py, run_stream_v2.py, run_semantic_v2.py, run_invalidation_v2.py, analyze_router_v2.py, run_final_v2.py | experiments |
| generate_eval_set.py, generate_variants.py, generate_hard_questions.py, build_*.py | evaluation data generation |
| tune_threshold.py, tune_verifier.py | similarity analyses on the dev pairs |
| make_charts.py | the charts in results\charts |
| run_stream.py | the first test stream, plus helper functions that the other experiment scripts import (keep it in the root) |

Random seeds: question drafting 42, hard questions 21, test stream 11, router split 31.

## What I would do next

Each item is tied to something the evaluation showed.

1. **Fix retrieval before touching models.** About half of the chunks needed for cross-paper questions never reached the model, even at 10 chunks (the needed chunk was found 0.48 of the time on hard questions), and failures such as the BERT-acronym question and the optimizer-settings question were retrieval misses. Try hybrid search (keyword plus embeddings), a reranker, and splitting multi-part questions into separate retrievals.
2. **Diversity-aware retrieval.** For one question a single page filled three of the five slots and pushed out the second paper's chunk. Maximal marginal relevance, or a cap on chunks per page, is a small change worth testing.
3. **A larger, harder evaluation set, with uncertainty.** With 69 questions (21 hard), one question moves a score by 3 to 5 points. Add questions whose references are checked against the PDFs by hand, report bootstrap confidence intervals, and repeat runs across seeds.
4. **A second judge.** The judge shares a model family with one of the systems under test and was inconsistent on one question. Use a judge from a different family and measure its agreement with human grading on a sample.
5. **A learned router for model and retrieval depth.** The oracle reaches 0.96 against 0.89 for the best real policy, but only a handful of questions differ between configurations. With enough labeled questions, train a small classifier on cheap features (query length, retrieval scores and spread, number of named methods) and test it on a held-out split.
6. **Raise cache recall safely.** 44 of 349 repeated-intent queries still miss at the chosen threshold. Options: store a verified new wording as an alias entry, fine-tune the cross-encoder on in-domain paraphrase and near-miss pairs, or send only borderline verifier scores to a cheap LLM check.
7. **A live end-to-end run.** The final comparison is composed from separately measured components. Replay a query log through the whole system and compare.
8. **Operational concerns.** The cache is in memory and single-process. Add persistence, locking so two identical queries do not both call the model, per-user or per-tenant keys, time-based expiry for time-sensitive answers, and monitoring of the false-hit rate on sampled traffic.