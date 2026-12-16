# llm-judge-audit

**How many human labels before you can trust an LLM judge — and when does paying ~16× more for a stronger judge actually buy a statistically reliable gain?**

A pre-registered, clean-room statistical audit of LLM-as-a-Judge hallucination detection built with [`inspect-ai`](https://inspect.aisi.org.uk/) on `N = 450` strictly source-disjoint test cases from [`ParticleMedia/RAGTruth`](https://github.com/ParticleMedia/RAGTruth). Every statistical table and figure in this repository reproduces **100% offline in under 5 seconds with zero API keys** from frozen, text-free evaluation artifacts, and every number in this README is mechanically verified against [`artifacts/results.json`](artifacts/results.json) in CI.

---

## Key Empirical Findings (Pre-Registered on `N = 450` Source-Disjoint Cases)

1. **Evaluating a judge on `n = 30` human labels is mostly noise.** Under paired stratified subsampling without replacement across `RAGTruth` (`Data2txt`, `QA`, `Summary`), an `n = 30` anchor gives 95% intervals of width **0.52–0.60** in Cohen's κ and a **30–33% probability** of misestimating full-sample κ by ≥ 0.15. Meeting the pre-fixed criterion `P(|κ_n − κ_full| ≥ 0.15) ≤ 5%` requires **`n = 90` distinct labels** for Claude Haiku 4.5 (`3.05%` risk) and **`n = 150` distinct labels** for GLM-4.7-flash (`0.75%` risk).
2. **Paying 16.5× more did not clear the pre-registered overall accuracy bar (`prefer_cheap`).** Across all 450 source-disjoint test cases, `claude-haiku-4-5` (`81.8%` ITT accuracy, `$1.816` per 1k ITT-correct verdicts) beat `zai.glm-4.7-flash` (`80.2%`, `$0.110` per 1k) by **+1.56 pp** (Newcombe Method 10 95% CI `[-2.40, +5.52] pp`, exact two-sided McNemar `p = 0.5052`). Both LLM judges beat the zero-LLM per-task lexical baseline (`67.6%`, `$0.00`) by **+12.7 to +14.2 pp** (`p < 1e-5`), driven largely by structured JSON auditing (`Data2txt`, where lexical novelty collapses to `49.3%`).
3. **Similar accuracy hides a major operating-point split and format selection bias.** Claude Haiku 4.5 is a high-recall detector (**90.5%** hallucination recall, **76.6%** clean specificity, 3-class ITT κ = **0.636**), while GLM-4.7-flash is more conservative (**70.2%** recall, **86.2%** specificity, ITT κ = **0.572**). Haiku also produced `4/450` strict JSON `parse_error`s (all in `Data2txt`), creating a **+2.23 pp complete-case selection-bias gap** (`83.6%` complete-case vs `81.3%` ITT) if invalid responses were silently dropped.
4. **`temperature = 0.0` is not deterministic across hosted APIs.** Two distinct A/A passes (`eval_id` verified distinct) over the exact same 450 cases produced **12/450 (`2.67%`) prediction flips** on `zai.glm-4.7-flash` (95% Clopper-Pearson CI `[1.39%, 4.61%]`, test-retest κ = `0.941`, accuracy drift `+0.44 pp`, `p = 0.7744`) versus **0/450 (`0.00%`) flips** on `claude-haiku-4-5` (one-sided 95% upper bound `0.66%`).

![Subsampling interval and misestimation risk vs. human anchor size](artifacts/fig1_kappa_sample_size.png)

![Per-task ITT accuracy and quality-vs-cost frontier](artifacts/fig2_judge_comparison.png)

---

## Production Motivation vs. What Is Reproduced Here

This repository formalizes the statistical harness originally motivated by production LLM evaluation work at **Sol by RZK** (an agricultural AI assistant). To keep proprietary data and employer code completely isolated while making every methodological claim auditable, the table below separates what happened in production from what is publicly reproduced in this repo:

| Practice / Evidence | Production Context (Sol by RZK) — *Not reproducible here* | Public Open Reproduction (`llm-judge-audit`) — *Reproducible offline here* |
|---|---|---|
| **Dataset & independence** | 176-case paired production benchmark over private agricultural conversations (unpublished). | `N = 450` pinned `RAGTruth` test cases (`150 Data2txt / 150 QA / 150 Summary`), strictly **1 response per unique `source_id`** to eliminate document-level clustering. |
| **Paired McNemar gating** | Exact McNemar caught both a non-significant regression (`b=5, c=10, p=0.3018`) and a real prompt-routing gain (`b=31, c=12, p=0.0054`) on the 176-case suite. | Exact two-sided McNemar + Newcombe Method 10 paired score CI comparing two disjoint-lab Bedrock judges and a frozen zero-LLM baseline (overall & per task). |
| **Intention-to-Treat (ITT)** | Enforced zero hidden retries and counted schema/API failures as errors rather than dropping them. | `fail_on_error=False`, `score_on_error=True`, `max_retries=0`, `AWS_MAX_ATTEMPTS=1`, `cache_prompt=False`; strict JSON parser + 3-category ITT κ (`{clean, hallucinated, invalid}`). |
| **Power-first online sizing** | Power analysis showed production traffic could not detect a 5 pp shift in a useful window, preventing premature online A/B claims (`blocks_release = false`). | `power_first_report()` emits sample-size and duration tables across illustrative traffic tiers *before* arm metrics, failing gracefully on boundary rates. |

*Unit tests in [`tests/test_stats.py`](tests/test_stats.py) verify the exact McNemar arithmetic on the published `b=5, c=10` (`p=0.3018`) and `b=31, c=12` (`p=0.0054`) contingency counts without including any employer code or customer data.*

---

## Verified Benchmark Results (Auto-Synced from `artifacts/results.json`)

<!-- RESULTS:START -->
### Main Benchmark Results (`N = 450` source-disjoint RAGTruth test cases)

| System | Valid JSON | ITT Accuracy (95% Wilson CI) | Complete-Case Acc | 3-Class ITT κ | Complete-Case κ | Cost / 1k ITT-correct |
|---|---:|---:|---:|---:|---:|---:|
| Lexical baseline (zero-LLM) | 100.0% | 67.6% [63.1%, 71.7%] | 67.6% | 0.247 | 0.247 | $0.000 |
| `zai.glm-4.7-flash` (run 1) | 100.0% | 80.2% [76.3%, 83.6%] | 80.2% | 0.572 | 0.572 | $0.110 |
| `claude-haiku-4-5` (run 1) | 99.1% | 81.8% [78.0%, 85.1%] | 82.5% | 0.636 | 0.647 | $1.816 |

### Paired Comparisons (Exact Two-Sided McNemar & Newcombe Method 10 95% CI)

| Comparison (B vs A) | b (only B) | c (only A) | Δ ITT (pp) | Newcombe 95% CI (pp) | Exact p-value |
|---|---:|---:|---:|---:|---:|
| Haiku 4.5 vs. GLM-4.7-flash (overall) | 44 | 37 | +1.56 | [-2.40, +5.52] | 0.5052 |
| GLM-4.7-flash vs. Lexical (overall) | 96 | 39 | +12.67 | [+7.69, +17.57] | < 0.0001 |
| Haiku 4.5 vs. Lexical (overall) | 122 | 58 | +14.22 | [+8.48, +19.85] | < 0.0001 |
| Haiku 4.5 vs. GLM (Data2txt, n=150) | 26 | 15 | +7.33 | [-1.10, +15.69] | 0.1173 |
| GLM vs. Lexical (Data2txt, n=150) | 49 | 12 | +24.67 | [+14.91, +33.72] | < 0.0001 |
| Haiku 4.5 vs. Lexical (Data2txt, n=150) | 66 | 18 | +32.00 | [+20.71, +42.19] | < 0.0001 |
| Haiku 4.5 vs. GLM (QA, n=150) | 7 | 8 | -0.67 | [-6.08, +4.72] | 1.0000 |
| GLM vs. Lexical (QA, n=150) | 28 | 19 | +6.00 | [-3.05, +14.96] | 0.2430 |
| Haiku 4.5 vs. Lexical (QA, n=150) | 28 | 20 | +5.33 | [-3.82, +14.39] | 0.3123 |
| Haiku 4.5 vs. GLM (Summary, n=150) | 11 | 14 | -2.00 | [-8.80, +4.76] | 0.6900 |
| GLM vs. Lexical (Summary, n=150) | 19 | 8 | +7.33 | [+0.47, +14.28] | 0.0522 |
| Haiku 4.5 vs. Lexical (Summary, n=150) | 28 | 20 | +5.33 | [-3.75, +14.34] | 0.3123 |

- **Pre-registered promotion decision (`delta_strong_minus_cheap >= 0.03 AND p_value_exact < 0.05`):** **`prefer_cheap`** (unrounded Δ = `+1.56 pp`, exact `p = 0.505236`).
- **Cost ratio (Haiku 4.5 / GLM-4.7-flash per ITT-correct verdict):** **16.51×**.

### A/A Stochastic Diagnostics (`run1` vs. `run2` at `temperature = 0.0`)

- **GLM-4.7-flash:** flip rate **2.67%** (12/450, 95% Clopper-Pearson CI [1.39%, 4.61%], one-sided 95% upper bound 4.28%), test-retest ITT κ = **0.941**, accuracy drift **+0.44 pp** (exact drift p = 0.7744).
- **Haiku 4.5:** flip rate **0.00%** (0/450, 95% Clopper-Pearson CI [0.00%, 0.82%], one-sided 95% upper bound 0.66%), test-retest ITT κ = **1.000**, accuracy drift **+0.00 pp** (exact drift p = 1.0000).

### How Many Human Labels Before You Can Trust an LLM Judge? (Paired Stratified Subsampling Without Replacement)

| Distinct human labels `n` | GLM-4.7-flash 95% subsampling interval (width) | Haiku 4.5 95% subsampling interval (width) | P(\|κ_n − κ_full\| ≥ 0.15) GLM | P(\|κ_n − κ_full\| ≥ 0.15) Haiku |
|---:|---:|---:|---:|---:|
| 30 | [0.25, 0.86] (**0.60**) | [0.35, 0.87] (**0.52**) | 33.3% | 29.9% |
| 60 | [0.37, 0.77] (**0.40**) | [0.45, 0.80] (**0.35**) | 14.0% | 10.1% |
| 90 | [0.40, 0.73] (**0.33**) | [0.49, 0.77] (**0.28**) | 7.1% | 3.0% |
| 150 | [0.45, 0.68] (**0.23**) | [0.54, 0.74] (**0.20**) | 0.8% | 0.2% |
| 225 | [0.49, 0.65] (**0.16**) | [0.57, 0.71] (**0.14**) | 0.0% | 0.0% |
| 300 | [0.51, 0.63] (**0.11**) | [0.59, 0.68] (**0.10**) | 0.0% | 0.0% |

- **Pre-fixed anchor-size criterion (`P(|κ_n − κ_full| ≥ 0.15) ≤ 5%`):** GLM-4.7-flash reaches criterion at **`n = 150`**; Haiku 4.5 reaches criterion at **`n = 90`** (at `n = 450`, without-replacement error against `κ_full` is 0 by definition).
- **Superpopulation inference (`N = 450` stratified bootstrap 95% CI with replacement):** GLM-4.7-flash κ = **0.572** ([0.492, 0.651], width 0.160); Haiku 4.5 κ = **0.636** ([0.562, 0.703], width 0.141).

### Online Experiment Sizing (`power`-first report, `blocks_release = false`)

Detecting a **5 pp** shift from Haiku 4.5's baseline (81.8%) at α = 0.05 and 80% power requires **1,031 traces/arm** (**2,062 total**): 10 traces/day → **207 days**, 50 traces/day → **42 days**, 200 traces/day → **11 days**, 1000 traces/day → **3 days**.
<!-- RESULTS:END -->

---

## Methodological Design & Audit Trail

All modeling choices, exact power calculations, parser contracts, and promotion rules were pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md) and committed (`0f902b3`) **before** any evaluation was run on the frozen `test` split:

- **Zero document-level clustering:** Upstream `RAGTruth` contains 6 generator responses per `source_id`. Sampling strictly 1 response per unique `source_id` (balanced 75 per generator model across `gpt-4-0613`, `gpt-3.5-turbo-0613`, `mistral-7B-instruct`, `llama-2-{7b,13b,70b}-chat`) removes source-level clustering by construction.
- **Anti-self-judging guard:** Both candidate judges (`zai.glm-4.7-flash` and `us.anthropic.claude-haiku-4-5-20251001-v1:0`) belong to model families strictly disjoint from all 6 `RAGTruth` generator models, enforced mechanically against the effective runtime model before generation, during log extraction, and during reporting.
- **Manifest integrity end-to-end:** [`manifests/dataset_manifest.json`](manifests/dataset_manifest.json) pins upstream raw SHA-256 hashes, split SHA-256 hashes, exact case IDs, and a text-free `case_metadata_sha256` (covering `id`, `source_id`, `task_type`, `generator_model`, `gold`). Every load, extraction, and offline report verifies against the manifest — and rejects copied A/A runs sharing the same `eval_id`.
- **3-category ITT κ without label fabrication:** Rather than imputing `not gold` for invalid outputs (which fabricates judge marginals from ground truth and distorts chance agreement $p_e$), ITT κ operates on `{"clean", "hallucinated", "invalid"}` with zero human mass on `"invalid"`. Undefined $0/0$ replicates return `null` and are counted explicitly.
- **Exact binomial McNemar power enumeration:** At `N = 450`, exact two-sided binomial enumeration yields MDE = **5.25 pp** at $p_{\text{disc}} = 0.15$, **6.06 pp** at $p_{\text{disc}} = 0.20$, and **5.76 pp** at the observed $p_{\text{disc}} = 0.18$ (detecting 5.0 pp at $p_{\text{disc}} = 0.20$ with 80% exact power requires **$N = 658$**).
- **Zero raw text redistribution:** Raw `RAGTruth` texts (derived from CNN/DM, MS MARCO, and Yelp) are gitignored in `data/`. Committed files in `artifacts/runs/` contain only IDs, metadata, verdicts, statuses, token counts, and pinned Standard On-Demand USD costs.

---

## What This Does NOT Show (Explicit Limitations)

1. **Single-turn hallucination auditing only:** Does not evaluate multi-turn tool calling, trajectory planning, or retrieval ranking errors.
2. **Benchmark contamination is unobservable:** `RAGTruth` is a public benchmark; either candidate judge may have encountered its source corpora or benchmark records during training.
3. **Upstream human-label noise:** `RAGTruth` human annotations set the ceiling on observable judge accuracy and κ; disagreement with a human label does not always prove the judge is wrong.
4. **Precision vs. deployment bar:** The subsampling curve answers *how many labels stabilize $\hat{\kappa}_n$ within $\pm 0.15$*, not whether $\kappa \approx 0.57\text{–}0.64$ is accurate enough for a high-stakes production gate (which depends on domain false-positive vs. false-negative costs).
5. **Serving non-determinism vs. sampling variance:** `run1` vs. `run2` at `temperature = 0.0` isolates hosted-inference non-determinism rather than high-temperature stochasticity.
6. **Unequal `dev` adaptation:** The deterministic lexical baseline tunes 3 per-task thresholds on `dev` (`N = 90`), whereas both LLM judges use a single zero-shot prompt (`dev` was used only to verify `max_tokens = 512` yielded `0/90` truncations).

---

## Quickstart

### 1. Reproduce all statistics, figures, and README verification offline (<5 seconds, no API keys)

```bash
uv sync
make report
make verify
```

### 2. Re-fetch pinned `RAGTruth` splits and re-run live Bedrock evaluations

Requires AWS Bedrock access (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION=us-east-1`):

```bash
make data
uv run eval-audit baseline

AWS_MAX_ATTEMPTS=1 uv run inspect eval tasks/judge_audit.py \
  --model bedrock/zai.glm-4.7-flash \
  -T split=test --max-connections 10 --log-dir logs/test_cheap_run1

uv run eval-audit extract \
  --log logs/test_cheap_run1/<run>.eval \
  --out artifacts/runs/test_cheap_run1.jsonl \
  --split test
```

---

## Repository Layout

```text
llm-judge-audit/
├── PREREGISTRATION.md          # Pre-registered methodology committed before test runs
├── manifests/
│   └── dataset_manifest.json   # Pinned RAGTruth commit, raw/split SHA-256, case metadata hash
├── tasks/
│   └── judge_audit.py          # inspect-ai @task, strict JSON parser, runtime guards
├── src/eval_audit/
│   ├── data.py                 # Pinned RAGTruth downloader & manifest-verified loader
│   ├── baseline.py             # Frozen per-task zero-LLM lexical novelty baseline
│   ├── pricing.py              # Pinned AWS Bedrock pricing & anti-self-judging guard
│   ├── stats.py                # ITT 3-class κ, Newcombe CI, exact McNemar power, subsampling
│   ├── extract.py              # Validated text-free extractor from inspect-ai .eval logs
│   ├── report.py               # Offline results.json, matplotlib figures, README sync
│   └── cli.py                  # eval-audit CLI
├── artifacts/
│   ├── runs/                   # Sanitized text-free per-case JSONL runs (committed)
│   ├── results.json            # Full machine-readable audit output (committed)
│   ├── fig1_kappa_sample_size.png
│   └── fig2_judge_comparison.png
└── tests/
    └── test_stats.py           # Statistical, guard, manifest, and parser contract tests
```

## License & Attribution

Code and analysis in this repository are released under the [MIT License](LICENSE). Benchmark metadata references [`ParticleMedia/RAGTruth`](https://github.com/ParticleMedia/RAGTruth) (MIT License, commit `c103204b9ce28d6bbad859304bf30de72b8ed8fe`); raw third-party texts are fetched locally via `make data` and are not redistributed in git.
