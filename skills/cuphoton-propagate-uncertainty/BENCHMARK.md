# Skill Benchmark: cuphoton-propagate-uncertainty

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-propagate-uncertainty`
- Validation status: `passed`
- Evaluation date: 2026-12-01
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:36c779682007b6fb7b73ecc5fc9cc9cbb55783b8268bdd25193b336e147444e4` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261201_205307_251_c8078346a8d6`
- Source digest: `sha256:6d61b7e3bb63cd83daa93e05a0402623e41e547e5b6ddfee4ac3d81afbddb93d` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| cuphoton-propagate-uncertainty | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-propagate-uncertainty | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-propagate-uncertainty | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-propagate-uncertainty | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-propagate-uncertainty | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `cuphoton-propagate-uncertainty`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 94.3% — baseline ran, but no comparable score was available; uplift unavailable | 82.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 79.2% → 70.8% (-8.4 points) |
| Correctness | 91.7% → 98.3% (+6.6 points) | 91.7% → 98.3% (+6.6 points) |
| Discoverability | 96.5% — baseline ran, but no comparable score was available; uplift unavailable | 89.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 84.0% → 92.9% (+8.9 points) | 75.2% → 91.3% (+16.1 points) |
| Efficiency | 83.6% — baseline ran, but no comparable score was available; uplift unavailable | 61.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 87.5% → 92.7% (+5.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 79.1% → 80.2% (+1.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,151,936 | 6,080,262 | -2,928,326 | -48.16% | skill 12/12; base 12/12 |
| claude-code | 01-weight-map-flux-error | 301,251 | 497,542 | -196,291 | -39.45% | skill 1/1; base 1/1 |
| claude-code | 02-closed-form-shifted-reference | 455,065 | 1,038,911 | -583,846 | -56.20% | skill 1/1; base 1/1 |
| claude-code | 03-measured-factor-resampled-image | 348,683 | 444,011 | -95,328 | -21.47% | skill 1/1; base 1/1 |
| claude-code | 04-rotated-grid-undefined-factor | 353,668 | 1,095,053 | -741,385 | -67.70% | skill 1/1; base 1/1 |
| claude-code | 05-dipole-without-variance-plane | 399,030 | 618,071 | -219,041 | -35.44% | skill 1/1; base 1/1 |
| claude-code | 06-factor-for-weighted-forced-flux | 346,025 | 478,278 | -132,253 | -27.65% | skill 1/1; base 1/1 |
| claude-code | 07-factor-below-one | 300,764 | 667,565 | -366,801 | -54.95% | skill 1/1; base 1/1 |
| claude-code | 08-budget-excluded-correlation | 126,569 | 386,900 | -260,331 | -67.29% | skill 1/1; base 1/1 |
| claude-code | 09-budget-invalid-row-and-sky-term | 177,718 | 267,133 | -89,415 | -33.47% | skill 1/1; base 1/1 |
| claude-code | 10-disabled-budget | 125,764 | 370,355 | -244,591 | -66.04% | skill 1/1; base 1/1 |
| claude-code | 11-bootstrap-median-interval | 106,949 | 106,594 | +355 | +0.33% | skill 1/1; base 1/1 |
| claude-code | 12-ensemble-surrogate-spread | 110,450 | 109,849 | +601 | +0.55% | skill 1/1; base 1/1 |
| codex | All cases | 4,553,301 | 5,480,641 | -927,340 | -16.92% | skill 12/12; base 12/12 |
| codex | 01-weight-map-flux-error | 477,920 | 281,565 | +196,355 | +69.74% | skill 1/1; base 1/1 |
| codex | 02-closed-form-shifted-reference | 704,292 | 939,076 | -234,784 | -25.00% | skill 1/1; base 1/1 |
| codex | 03-measured-factor-resampled-image | 557,411 | 587,530 | -30,119 | -5.13% | skill 1/1; base 1/1 |
| codex | 04-rotated-grid-undefined-factor | 626,562 | 896,509 | -269,947 | -30.11% | skill 1/1; base 1/1 |
| codex | 05-dipole-without-variance-plane | 565,566 | 382,886 | +182,680 | +47.71% | skill 1/1; base 1/1 |
| codex | 06-factor-for-weighted-forced-flux | 367,830 | 535,442 | -167,612 | -31.30% | skill 1/1; base 1/1 |
| codex | 07-factor-below-one | 433,559 | 524,727 | -91,168 | -17.37% | skill 1/1; base 1/1 |
| codex | 08-budget-excluded-correlation | 190,841 | 442,746 | -251,905 | -56.90% | skill 1/1; base 1/1 |
| codex | 09-budget-invalid-row-and-sky-term | 181,651 | 268,101 | -86,450 | -32.25% | skill 1/1; base 1/1 |
| codex | 10-disabled-budget | 287,972 | 508,599 | -220,627 | -43.38% | skill 1/1; base 1/1 |
| codex | 11-bootstrap-median-interval | 55,717 | 55,594 | +123 | +0.22% | skill 1/1; base 1/1 |
| codex | 12-ensemble-surrogate-spread | 103,980 | 57,866 | +46,114 | +79.69% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 7,705,237 | 11,560,903 | -3,855,666 | -33.35% | skill 24/24; base 24/24 |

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

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description very long (390 chars, recommend 50-150) (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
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
