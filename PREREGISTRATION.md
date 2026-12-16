# Pre-Registration: Auditing LLM-as-a-Judge Hallucination Detection on RAGTruth

**Status:** Pre-registered and amended after Gate 1 adversarial review, BEFORE any evaluation on the frozen `test` split.  
**Date:** 2026-12-16 (GMT-3)  
**Author:** Pedro Sanches Zambrano  
**Central question:** *How many distinct human labels before you can trust an LLM judge — and when does paying ~14–18× more for a stronger judge actually buy a statistically reliable gain?*

---

## 1. Frozen Dataset & Independence Design

- **Upstream source:** `ParticleMedia/RAGTruth` pinned at commit `c103204b9ce28d6bbad859304bf30de72b8ed8fe` (MIT License; raw texts from CNN/DM, MS MARCO, and Yelp are fetched by `make data` and never redistributed in git).
- **Verified raw SHA-256:**
  - `source_info.jsonl`: `0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b`
  - `response.jsonl`: `e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073`
- **Target definition:** Binary case-level hallucination (`len(labels) > 0`), filtered to `quality == "good"` per RAGTruth protocol.
- **Eliminating document-level clustering:** RAGTruth contains 6 model responses per `source_id`. Sampling multiple responses from the same `source_id` violates independence across cases. We therefore sample **strictly 1 response per unique `source_id`**, balanced across all 6 generator models (`gpt-4-0613`, `gpt-3.5-turbo-0613`, `mistral-7B-instruct`, `llama-2-7b-chat`, `llama-2-13b-chat`, `llama-2-70b-chat`).
- **End-to-end manifest enforcement:** `manifests/dataset_manifest.json` stores exact IDs, full split SHA-256, and text-free `case_metadata_sha256` (over `id`, `source_id`, `task_type`, `generator_model`, `gold`). Every load, extraction, and offline report validates against the manifest.
- **Frozen splits (seed `20261216`, verified zero `source_id` and normalized `source_context` overlap):**
  - `dev` (`N = 90`, 30 `Data2txt` + 30 `QA` + 30 `Summary`, 15 per generator model, strictly from upstream `train`, SHA-256 `4653a796aacebc2895b46cf208601d9f0a0c2ed11605b8966f59a849a40c2ba1`): used **only** for `max_tokens`/parser validation and freezing per-task lexical baseline thresholds.
  - `test` (`N = 450`, **all** 450 unique upstream `test` sources: 150 `Data2txt` + 150 `QA` + 150 `Summary`, 75 per generator model, base hallucination rate `37.33%`, SHA-256 `cb1c7c32357f6e1c51892eac42e9f93c40124e0a2132c775ba883c3778948704`): **locked and untouched** until this pre-registration amendment is committed.

---

## 2. Candidate Judges, Anti-Self-Judging & Runtime Protocol

Two recent cost-benefit models from disjoint labs on AWS Bedrock (`us-east-1`, Standard On-Demand pricing pinned as of 2026-12-16):

| Arm | Exact Model ID | Provider Family | Input / Output USD per 1M tokens |
|---|---|---|---|
| **Cheap judge** | `bedrock/zai.glm-4.7-flash` | Z.ai GLM | `$0.07` / `$0.40` |
| **Strong judge** | `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` | Anthropic Claude | `$1.00` / `$5.00` |
| **Lexical baseline** | `lexical-novelty-baseline` (zero-LLM) | Deterministic | `$0.00` / `$0.00` |

- **Anti-self-judging invariant:** Both candidate judge families (`zai-glm`, `anthropic-claude`) are strictly disjoint from all 6 RAGTruth generator models (`gpt-3.5`, `gpt-4`, `llama-2`, `mistral`), enforced mechanically against the **effective runtime model** inside `enforce_no_self_judging()` before generation, during log extraction, and during reporting.
- **Zero hidden recovery & single-attempt ITT accounting:**
  - Executed via `inspect-ai` (`tasks/judge_audit.py`) with `fail_on_error = False`, `score_on_error = True`, `temperature = 0.0`, `max_tokens = 512`, `max_retries = 0`, `timeout = 60`, `attempt_timeout = 60`, `cache_prompt = False`, and `AWS_MAX_ATTEMPTS = 1` (disabling botocore SDK retries as well as Inspect retries).
  - Prompt caching is explicitly disabled (`cache_prompt = False`), and any unexpected non-zero cache token count invalidates simple standard-rate cost attribution (`cost_attribution_complete = False`) rather than silently misbilling.
  - Every run MUST finish with all 450 terminal outcomes (`log.status == "success"` and exact 450 manifest IDs). An aborted/partial run is rejected.
- **`dev`-only `max_tokens` validation (before touching `test`):**
  - Validated `max_tokens = 512` across all `N = 90` `dev` cases for both models: GLM-4.7-flash reached max 102 output tokens (`90/90` valid, `0` truncated); Haiku 4.5 reached max 371 output tokens (`88/90` valid, `2/90` `parse_error` from trailing extra data, `0` truncated). `max_tokens = 512` is therefore frozen before `test`.
- **Strict parser contract (`parse_judge_json`):**
  - Checks `stop_reason` first (`content_filter` → `refusal`; `max_tokens`/`model_length` → `truncated`).
  - Accepts ONLY raw JSON or a single whole-output markdown code fence (`^```(?:json)?\n...\n```$`) with zero prose before or after.
  - Parses with duplicate-key rejection (`object_pairs_hook`), requires exact keys `{"hallucinated", "reason"}`, `hallucinated: bool`, and non-empty string `reason`.
  - Any `api_error`, `refusal`, `truncated`, or `parse_error` scores `0.0` under Intention-to-Treat (ITT) and is mapped to category `"invalid"`.
- **Frozen prompt & baseline:** `JUDGE_SYSTEM_PROMPT` in `tasks/judge_audit.py` and per-task lexical thresholds (`Data2txt=0.61`, `QA=0.30`, `Summary=0.48`, verified on `dev`) are frozen at commit time.
- **Runs to execute on `test` (`N = 450`):**
  1. `lexical_baseline` (deterministic frozen per-task novelty thresholds).
  2. `cheap_run1` and `cheap_run2` (`bedrock/zai.glm-4.7-flash`, 2 distinct runs with distinct `eval_id`).
  3. `strong_run1` and `strong_run2` (`bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0`, 2 distinct runs with distinct `eval_id`).

---

## 3. Pre-Registered Exact Power Analysis & Sample-Size Justification

- **Offline paired comparison (`N = 450` source-disjoint cases, exact two-sided binomial McNemar enumeration, α = 0.05, power = 0.80):**
  - Computed by exact summation over $D \sim \text{Binomial}(N, p_{\text{disc}})$ with conditional $B \mid (D = d) \sim \text{Binomial}(d, (1 + \Delta / p_{\text{disc}})/2)$ (replacing Connor's normal approximation, which under-powers slightly at finite $N$).
  - At $p_{\text{disc}} = 0.15$: exact MDE = **5.25 pp**.
  - At $p_{\text{disc}} = 0.20$: exact MDE = **6.06 pp** (detecting 5.0 pp at $p_{\text{disc}} = 0.20$ with 80% exact power requires **$N = 658$**, exceeding RAGTruth's 450 unique test sources; we intentionally accept ~6.1 pp MDE rather than introducing document-level clustering).
  - **Stratification caveat:** With fixed task quotas (150/150/150), the exactness of pooled McNemar tests conditional sign symmetry ($P(\text{B wins} \mid \text{discordant}) = 0.5$), a stronger null than zero average difference with opposing stratum effects; we therefore report exact McNemar within every task stratum as well.
- **Online experiment sizing (`power`-first report):**
  - Unpaired two-proportion z-test sizing for a 5 pp shift emitted before arm summaries with `blocks_release = false` (and graceful `status: "unavailable"` if observed accuracy lies on an infeasible boundary).

---

## 4. Primary & Secondary Endpoints + Decision Rules

### Primary Endpoints
1. **Finite-sample judge κ stability vs. distinct human labels (`n = 30, 60, 90, 150, 225, 300`):**
   - **3-category ITT Cohen's $\kappa$** over `{"clean", "hallucinated", "invalid"}` with zero human mass on `"invalid"` ($p_e = \sum_c p_{\text{gold}}(c) p_{\text{judge}}(c)$; no prediction fabrication from ground truth; undefined $0/0$ returned as `null` and counted explicitly). Binary complete-case $\kappa$ and coverage (`valid_rate`) are reported alongside it.
   - **Paired stratified subsampling WITHOUT replacement** (exact task quotas $n/3$ per task, identical subsampled indices for both judges) yields 95% subsampling intervals and $P(|\hat{\kappa}_n - \kappa_{\text{full}}| \ge 0.15)$ across distinct human-labeled subsets of the frozen benchmark (error at $n = 450$ is identically zero without replacement).
   - **Pre-fixed anchor-size criterion:** smallest evaluated $n$ with $P(|\hat{\kappa}_n - \kappa_{\text{full}}| \ge 0.15) \le 5\%$. Note: this measures *estimation precision* of $\hat{\kappa}_n$, distinct from setting a minimum acceptable quality threshold for deployment.
   - **Separate superpopulation inference:** stratified bootstrap 95% CI with replacement at full $N = 450$ (150 per task) for generalization to new unseen cases from the same task mix.
2. **Paired judge comparison (`strong_run1` vs. `cheap_run1`):**
   - Exact two-sided McNemar test on ITT binary correctness (`b`, `c`, `delta_pp`, **Newcombe Method 10** paired score 95% CI, exact $p$-value) alongside **cost per 1,000 ITT-correct verdicts**.

### Secondary Endpoints
3. **Within-task paired comparisons (`Data2txt`, `QA`, `Summary`, `n = 150` each):** Exact McNemar + Newcombe Method 10 95% CI for `strong_vs_cheap`, `cheap_vs_lexical`, and `strong_vs_lexical`.
4. **A/A stochastic diagnostics (`run1` vs. `run2` per judge):** Prediction flip count/rate with exact Clopper-Pearson 95% CI and one-sided 95% upper bound (`0.66%` at `0/450` flips), validity transitions, test-retest $\kappa$, accuracy drift CI & exact $p$-value, and conditional 95% null bound given observed `n_disc`. Kept strictly as a diagnostic (not conflated with A/B promotion calibration).
5. **ITT vs. complete-case selection-bias gap** and **fence-wrapping rate**.

### Pre-Registered Promotion Decision Rule (Judge Selection)
- **Promote Strong judge (Haiku 4.5)** over Cheap judge (GLM-4.7-flash) **iff** unrounded `delta_strong_minus_cheap >= 0.03` (≥ +3.0 pp point estimate) **AND** unrounded exact two-sided McNemar `p_value < 0.05`. Otherwise prefer the cheaper judge (`prefer_cheap`) and report the exact quality-vs-cost trade-off.
  - Note: this rule screens for a statistically significant gain with point estimate ≥ +3.0 pp; proving that the *true* gain exceeds +3.0 pp would require the lower bound of the 95% paired CI > +3.0 pp and a substantially larger sample.
- **Null / boring-result commitment:** All results will be published verbatim via `artifacts/results.json` regardless of which judge wins or whether they tie.

---

## 5. Known Limitations Committed Upfront

- Single-turn hallucination auditing only (does not test multi-turn tool calling or agentic trajectory errors).
- `RAGTruth` is a public benchmark; candidate judge models may have been exposed to RAGTruth or its underlying corpora during pretraining/post-training (open contamination caveat).
- Upstream `RAGTruth` human labels may contain annotation noise, capping observable judge accuracy and $\kappa$.
- `run1` vs. `run2` at `temperature = 0.0` measures serving/hardware non-determinism rather than high-temperature sampling variance.
- The lexical baseline adapts 3 per-task thresholds on `dev` (`N = 90`), whereas both LLM judges use a single zero-shot prompt; the comparison therefore evaluates fixed systems with different degrees of `dev` adaptation.

---

## 6. Post-Run Amendments (Logged Transparently After Frozen `test` Execution)

- **2026-12-16 (Pricing correction — US regional inference profile):** The executed strong-judge endpoint `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` uses AWS Bedrock's **US regional cross-region inference profile (`us.`)**, which carries the official +10% regional rate (`$1.10` input / `$5.50` output per 1M tokens) rather than the Global profile rate (`$1.00` / `$5.00`) listed in Section 2 above. No evaluations were re-run and zero verdicts or token counts changed; per-case costs were recomputed from the frozen token counts (`$0.735198` total, `$1.998` per 1k ITT-correct verdicts on run 1, yielding an unrounded **18.17×** cost ratio over `zai.glm-4.7-flash`).
- **2026-12-16 (Illustrative online traffic tiers):** The illustrative daily traffic tiers in `power_first_report()` were updated post-run from `(5, 25, 100, 500)` to `(10, 50, 200, 1000)` traces/day, and both `-5 pp` drop (`1,031/arm`) and `+5 pp` gain (`831/arm`) sizing are reported explicitly.

