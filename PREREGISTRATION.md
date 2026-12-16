# Pre-Registration: Auditing LLM-as-a-Judge Hallucination Detection on RAGTruth

**Status:** Pre-registered BEFORE any evaluation on the frozen `test` split.  
**Date:** 2026-12-16 (GMT-3)  
**Author:** Pedro Sanches Zambrano  
**Central question:** *How many human labels before you can trust an LLM judge — and when does paying ~14–18× more for a stronger judge actually buy a statistically reliable gain?*

---

## 1. Frozen Dataset & Independence Design

- **Upstream source:** `ParticleMedia/RAGTruth` pinned at commit `c103204b9ce28d6bbad859304bf30de72b8ed8fe` (MIT License; raw source texts are fetched by `make data` and never redistributed in git).
- **Verified raw SHA-256:**
  - `source_info.jsonl`: `0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b`
  - `response.jsonl`: `e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073`
- **Target definition:** Binary case-level hallucination (`len(labels) > 0`), filtered to `quality == "good"` per RAGTruth standard protocol.
- **Eliminating document-level clustering:** RAGTruth contains 6 model responses per `source_id`. Sampling multiple responses from the same `source_id` violates the independence assumption of exact McNemar and i.i.d. bootstrap intervals. We therefore sample **strictly 1 response per unique `source_id`**, balanced across all 6 generator models (`gpt-4-0613`, `gpt-3.5-turbo-0613`, `mistral-7B-instruct`, `llama-2-7b-chat`, `llama-2-13b-chat`, `llama-2-70b-chat`).
- **Frozen splits (seed `20261216`, verified zero `source_id` overlap):**
  - `dev` (`N = 90`, 30 `Data2txt` + 30 `QA` + 30 `Summary`, 15 per generator model, drawn strictly from upstream `train`, SHA-256 `4653a796aacebc2895b46cf208601d9f0a0c2ed11605b8966f59a849a40c2ba1`): used **only** for prompt smoke-testing and tuning lexical baseline thresholds.
  - `test` (`N = 450`, **all** 450 unique upstream `test` sources: 150 `Data2txt` + 150 `QA` + 150 `Summary`, 75 per generator model, base hallucination rate `37.33%`, SHA-256 `cb1c7c32357f6e1c51892eac42e9f93c40124e0a2132c775ba883c3778948704`): **locked and untouched** until this pre-registration is committed and reviewed.

---

## 2. Candidate Judges, Anti-Self-Judging & Runtime Protocol

Two recent cost-benefit models from disjoint labs on AWS Bedrock (`us-east-1`, Standard On-Demand pricing pinned as of 2026-12-16):

| Arm | Exact Model ID | Provider Family | Input / Output USD per 1M tokens |
|---|---|---|---|
| **Cheap judge** | `bedrock/zai.glm-4.7-flash` | Z.ai GLM | `$0.07` / `$0.40` |
| **Strong judge** | `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` | Anthropic Claude | `$1.00` / `$5.00` |
| **Lexical baseline** | `lexical-novelty-baseline` (zero-LLM) | Deterministic | `$0.00` / `$0.00` |

- **Anti-self-judging invariant:** Both candidate judge families (`zai-glm`, `anthropic-claude`) are strictly disjoint from all 6 RAGTruth generator models (`gpt-3.5`, `gpt-4`, `llama-2`, `mistral`), enforced mechanically by `assert_no_self_judging()`.
- **No hidden recovery:** Executed via `inspect-ai` (`tasks/judge_audit.py`) with `temperature = 0.0`, `max_tokens = 256`, `max_retries = 0`, and zero fallback routing. Any API failure, timeout, refusal, or non-conforming JSON schema counts as an **error under Intention-to-Treat (ITT)**.
- **Frozen prompt:** `JUDGE_SYSTEM_PROMPT` in `tasks/judge_audit.py` is frozen at commit time and will NOT be tuned after observing `test` results.
- **Runs to execute on `test` (`N = 450`):**
  1. `lexical_baseline` (per-task novelty thresholds frozen from `dev`: `Data2txt=0.61`, `QA=0.30`, `Summary=0.48` — avoiding pooled Simpson's paradox across task base rates).
  2. `cheap_run1` and `cheap_run2` (`bedrock/zai.glm-4.7-flash`, 2 independent A/A passes over the exact 450 cases).
  3. `strong_run1` and `strong_run2` (`bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0`, 2 independent A/A passes over the exact 450 cases).

---

## 3. Pre-Registered Power Analysis & Sample-Size Justification

- **Offline paired comparison (`N = 450` source-disjoint cases, two-sided exact McNemar, α = 0.05, power = 0.80):**
  - At discordant rate $p_{\text{disc}} = 0.15$ (consistent with 13.3% observed on the 15-case `dev` spike): minimum detectable difference (MDE) = **5.12 pp**.
  - At $p_{\text{disc}} = 0.20$: MDE = **5.89 pp** (detecting 5.0 pp at $p_{\text{disc}} = 0.20$ requires $N = 626$, exceeding RAGTruth's 450 unique test sources; we intentionally accept 5.9 pp MDE rather than introducing document-level clustering).
- **Online experiment sizing (`power`-first report):**
  - Detecting a 5 pp shift in an unpaired two-arm online test around 75–85% baseline accuracy requires ~1,000–1,200 traces per arm (~2,000–2,400 total). We emit this sizing table *before* any arm comparison with `blocks_release = false`.

---

## 4. Primary & Secondary Endpoints + Decision Rules

### Primary Endpoints
1. **Judge reliability vs. anchor size (`n = 30, 60, 100, 150, 300, 450`):** Stratified bootstrap 95% CI width of ITT Cohen's $\kappa$ and $P(|\hat{\kappa}_n - \kappa_{\text{full}}| \ge 0.15)$ for each judge.
2. **Paired judge comparison (`strong_run1` vs. `cheap_run1`):** Exact two-sided McNemar test on ITT binary correctness (`b`, `c`, `delta_pp`, 95% paired CI, exact $p$-value) alongside **cost per 1,000 ITT-correct verdicts**.

### Secondary Endpoints
3. **LLM judges vs. per-task lexical baseline:** Exact McNemar on ITT correctness (overall and stratified within `Data2txt`, `QA`, `Summary`, explicitly checking for pooled vs. within-task Simpson's paradox).
4. **A/A stochastic reliability (`run1` vs. `run2` per judge):** Prediction flip rate, test-retest $\kappa_{\text{AA}}$, exact drift $p$-value, and analytical 95% null bound on $|\Delta|$ derived from observed $p_{\text{disc}}$ under $\text{Binomial}(n_{\text{disc}}, 0.5)$.
5. **ITT vs. complete-case gap:** Reporting selection bias if invalid JSON/API failures were silently dropped.

### Pre-Registered Decision Rule (Judge Selection)
- **Promote Strong judge (Haiku 4.5)** only if it beats Cheap judge (GLM-4.7-flash) on ITT accuracy with exact McNemar $p < 0.05$ **and** $|\Delta| \ge 3.0\text{ pp}$ **and** $|\Delta|$ exceeds the analytical 95% A/A null bound of both judges; otherwise report the exact quality-vs-cost trade-off and **prefer the cheaper judge** (since Haiku 4.5 costs ~14–18× more per token).
- **Null / boring-result commitment:** All results will be published verbatim via `artifacts/results.json` regardless of whether Haiku wins, GLM wins, or the two tie.

---

## 5. Known Limitations Committed Upfront

- Single-turn hallucination auditing only (does not test multi-turn tool calling or agentic trajectory errors).
- `RAGTruth` test labels come from the dataset's human annotation protocol; any label noise in upstream RAGTruth caps observable judge accuracy and $\kappa$.
- `run1` vs. `run2` at `temperature = 0.0` measures backend/hardware non-determinism rather than high-temperature sampling variance.
- Bootstrap subsampling from $N = 450$ uses the full-sample $\kappa$ as the reference target for finite-sample uncertainty illustration.
