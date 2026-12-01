# Skill Benchmark: cuphoton-run-transient-chain

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-run-transient-chain`
- Validation status: `passed`
- Evaluation date: 2026-12-01
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:7e2321d30b4f6fb97f5ec14181f28bf90a22c5e80d439a0f045b0513df7c0b16` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261201_205259_263_976515a2e3f9`
- Source digest: `sha256:d9fe812c9b15584d3de426bcbba290dfa803ae24d633148b1d589f65b60d3a45` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| cuphoton-run-transient-chain | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-run-transient-chain | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-run-transient-chain | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-run-transient-chain | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-run-transient-chain | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `cuphoton-run-transient-chain`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 87.7% — baseline ran, but no comparable score was available; uplift unavailable | 82.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 95.8% → 83.3% (-12.5 points) | 70.8% → 70.8% (±0.0 points) |
| Correctness | 85.0% → 98.3% (+13.3 points) | 98.3% → 100.0% (+1.7 points) |
| Discoverability | 89.0% — baseline ran, but no comparable score was available; uplift unavailable | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 79.2% → 87.7% (+8.5 points) | 86.7% → 94.2% (+7.5 points) |
| Efficiency | 80.0% — baseline ran, but no comparable score was available; uplift unavailable | 65.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 84.1% → 89.9% (+5.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 79.3% → 82.0% (+2.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 4,787,672 | 11,041,891 | -6,254,219 | -56.64% | skill 12/12; base 12/12 |
| claude-code | 01-describe-mef-target | 473,711 | 1,079,213 | -605,502 | -56.11% | skill 1/1; base 1/1 |
| claude-code | 02-which-fluxes-to-quote | 272,257 | 853,262 | -581,005 | -68.09% | skill 1/1; base 1/1 |
| claude-code | 03-mask-bits-policy | 310,055 | 570,171 | -260,116 | -45.62% | skill 1/1; base 1/1 |
| claude-code | 04-second-detector-in-mosaic | 375,305 | 737,479 | -362,174 | -49.11% | skill 1/1; base 1/1 |
| claude-code | 05-reference-already-on-target-grid | 713,541 | 1,588,188 | -874,647 | -55.07% | skill 1/1; base 1/1 |
| claude-code | 06-preflight-selections-and-command | 557,683 | 817,192 | -259,509 | -31.76% | skill 1/1; base 1/1 |
| claude-code | 07-config-for-small-cutouts | 839,571 | 1,434,007 | -594,436 | -41.45% | skill 1/1; base 1/1 |
| claude-code | 08-launch-on-multi-gpu-node | 122,282 | 145,636 | -23,354 | -16.04% | skill 1/1; base 1/1 |
| claude-code | 09-which-reference-keeps-error-bars | 446,008 | 2,937,760 | -2,491,752 | -84.82% | skill 1/1; base 1/1 |
| claude-code | 10-read-catalog-and-summary | 180,876 | 307,883 | -127,007 | -41.25% | skill 1/1; base 1/1 |
| claude-code | 11-cutout-statistics-only | 277,575 | 349,435 | -71,860 | -20.56% | skill 1/1; base 1/1 |
| claude-code | 12-wcs-scale-for-other-pipeline | 218,808 | 221,665 | -2,857 | -1.29% | skill 1/1; base 1/1 |
| codex | All cases | 7,027,231 | 8,753,190 | -1,725,959 | -19.72% | skill 12/12; base 12/12 |
| codex | 01-describe-mef-target | 679,333 | 885,497 | -206,164 | -23.28% | skill 1/1; base 1/1 |
| codex | 02-which-fluxes-to-quote | 110,843 | 112,954 | -2,111 | -1.87% | skill 1/1; base 1/1 |
| codex | 03-mask-bits-policy | 616,498 | 611,551 | +4,947 | +0.81% | skill 1/1; base 1/1 |
| codex | 04-second-detector-in-mosaic | 645,193 | 745,884 | -100,691 | -13.50% | skill 1/1; base 1/1 |
| codex | 05-reference-already-on-target-grid | 1,143,668 | 1,067,484 | +76,184 | +7.14% | skill 1/1; base 1/1 |
| codex | 06-preflight-selections-and-command | 644,627 | 629,181 | +15,446 | +2.45% | skill 1/1; base 1/1 |
| codex | 07-config-for-small-cutouts | 986,457 | 1,015,491 | -29,034 | -2.86% | skill 1/1; base 1/1 |
| codex | 08-launch-on-multi-gpu-node | 71,011 | 75,232 | -4,221 | -5.61% | skill 1/1; base 1/1 |
| codex | 09-which-reference-keeps-error-bars | 1,734,433 | 3,174,301 | -1,439,868 | -45.36% | skill 1/1; base 1/1 |
| codex | 10-read-catalog-and-summary | 113,241 | 123,931 | -10,690 | -8.63% | skill 1/1; base 1/1 |
| codex | 11-cutout-statistics-only | 178,867 | 210,102 | -31,235 | -14.87% | skill 1/1; base 1/1 |
| codex | 12-wcs-scale-for-other-pipeline | 103,060 | 101,582 | +1,478 | +1.45% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 11,814,903 | 19,795,081 | -7,980,178 | -40.31% | skill 24/24; base 24/24 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 7 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 12 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-run-transient-chain/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-run-transient-chain/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description very long (399 chars, recommend 50-150) (`skills/cuphoton-run-transient-chain/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-run-transient-chain/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`skills/cuphoton-run-transient-chain/SKILL.md`)
- 2 additional finding(s) are available in the full evaluation artifacts.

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
