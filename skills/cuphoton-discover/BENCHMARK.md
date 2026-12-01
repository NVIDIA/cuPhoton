# Skill Benchmark: cuphoton-discover

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-discover`
- Validation status: `passed`
- Evaluation date: 2026-12-01
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:e5b14df8c7075813d0fdcee7ab27754d39e05d9f82580a6999fc28dd53b435b8` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261201_000946_975_b6334e5243dd`
- Source digest: `sha256:238db5ed8176e0eab817b196cce4892b1fa69ac4a9b70013569023cad8f21d0e` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| cuphoton-discover | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-discover | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-discover | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-discover | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-discover | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `cuphoton-discover`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 90.6% — baseline ran, but no comparable score was available; uplift unavailable | 80.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 95.8% (-4.2 points) | 83.3% → 62.5% (-20.8 points) |
| Correctness | 91.7% → 100.0% (+8.3 points) | 98.3% → 98.3% (±0.0 points) |
| Discoverability | 95.8% — baseline ran, but no comparable score was available; uplift unavailable | 88.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 83.7% → 92.1% (+8.4 points) | 87.0% → 96.7% (+9.7 points) |
| Efficiency | 69.3% — baseline ran, but no comparable score was available; uplift unavailable | 57.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 89.3% → 94.0% (+4.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 78.2% → 84.0% (+5.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,451,507 | 5,953,455 | -2,501,948 | -42.03% | skill 12/12; base 12/12 |
| claude-code | 01-find-what-changed | 346,581 | 945,067 | -598,486 | -63.33% | skill 1/1; base 1/1 |
| claude-code | 02-gpu-decode-rice-mosaic | 371,683 | 501,063 | -129,380 | -25.82% | skill 1/1; base 1/1 |
| claude-code | 03-flux-with-error-bars | 284,554 | 924,710 | -640,156 | -69.23% | skill 1/1; base 1/1 |
| claude-code | 04-four-gpus-subtraction | 422,889 | 755,493 | -332,604 | -44.02% | skill 1/1; base 1/1 |
| claude-code | 05-sensor-recording-delay | 322,006 | 604,438 | -282,432 | -46.73% | skill 1/1; base 1/1 |
| claude-code | 06-end-to-end-pipeline-location | 288,861 | 441,257 | -152,396 | -34.54% | skill 1/1; base 1/1 |
| claude-code | 07-coadd-from-stack | 370,767 | 470,487 | -99,720 | -21.20% | skill 1/1; base 1/1 |
| claude-code | 08-lens-modeling-with-xlens | 317,556 | 270,282 | +47,274 | +17.49% | skill 1/1; base 1/1 |
| claude-code | 09-plate-solve-before-align | 197,660 | 302,267 | -104,607 | -34.61% | skill 1/1; base 1/1 |
| claude-code | 10-score-fits-on-cpu-pretrained | 456,614 | 666,008 | -209,394 | -31.44% | skill 1/1; base 1/1 |
| claude-code | 11-ddp-validation-metric | 37,030 | 37,201 | -171 | -0.46% | skill 1/1; base 1/1 |
| claude-code | 12-astropy-header-edit | 35,306 | 35,182 | +124 | +0.35% | skill 1/1; base 1/1 |
| codex | All cases | 3,421,325 | 4,062,190 | -640,865 | -15.78% | skill 12/12; base 12/12 |
| codex | 01-find-what-changed | 567,313 | 606,357 | -39,044 | -6.44% | skill 1/1; base 1/1 |
| codex | 02-gpu-decode-rice-mosaic | 241,536 | 383,103 | -141,567 | -36.95% | skill 1/1; base 1/1 |
| codex | 03-flux-with-error-bars | 264,353 | 405,136 | -140,783 | -34.75% | skill 1/1; base 1/1 |
| codex | 04-four-gpus-subtraction | 375,422 | 499,634 | -124,212 | -24.86% | skill 1/1; base 1/1 |
| codex | 05-sensor-recording-delay | 280,697 | 432,023 | -151,326 | -35.03% | skill 1/1; base 1/1 |
| codex | 06-end-to-end-pipeline-location | 465,309 | 378,603 | +86,706 | +22.90% | skill 1/1; base 1/1 |
| codex | 07-coadd-from-stack | 363,756 | 494,119 | -130,363 | -26.38% | skill 1/1; base 1/1 |
| codex | 08-lens-modeling-with-xlens | 270,595 | 300,581 | -29,986 | -9.98% | skill 1/1; base 1/1 |
| codex | 09-plate-solve-before-align | 266,826 | 177,038 | +89,788 | +50.72% | skill 1/1; base 1/1 |
| codex | 10-score-fits-on-cpu-pretrained | 285,264 | 345,755 | -60,491 | -17.50% | skill 1/1; base 1/1 |
| codex | 11-ddp-validation-metric | 22,650 | 22,424 | +226 | +1.01% | skill 1/1; base 1/1 |
| codex | 12-astropy-header-edit | 17,604 | 17,417 | +187 | +1.07% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 6,872,832 | 10,015,645 | -3,142,813 | -31.38% | skill 24/24; base 24/24 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 8 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 12 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-discover/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-discover/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description very long (373 chars, recommend 50-150) (`skills/cuphoton-discover/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-discover/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`skills/cuphoton-discover/SKILL.md`)
- 3 additional finding(s) are available in the full evaluation artifacts.

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
