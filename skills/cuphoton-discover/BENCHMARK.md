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
- Dataset digest: `sha256:362367d40d84b1491956ebed99d7a11ba2b6dc22e7676152a458ff5e6b6bae63` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261201_222012_263_17b0bdf31128`
- Source digest: `sha256:ad061c6a8965ba956b6828820b739496aea39bb818708f3075cad9f090210a6e` (skill-evaluator-source-tree/2)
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
| Overall | 92.8% — baseline ran, but no comparable score was available; uplift unavailable | 81.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 79.2% → 62.5% (-16.7 points) |
| Correctness | 90.0% → 100.0% (+10.0 points) | 98.3% → 100.0% (+1.7 points) |
| Discoverability | 96.0% — baseline ran, but no comparable score was available; uplift unavailable | 86.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 75.8% → 91.7% (+15.9 points) | 91.7% → 94.2% (+2.5 points) |
| Efficiency | 76.3% — baseline ran, but no comparable score was available; uplift unavailable | 61.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 89.9% → 91.8% (+1.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 77.8% → 82.0% (+4.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 4,174,990 | 5,241,322 | -1,066,332 | -20.34% | skill 12/12; base 12/12 |
| claude-code | 01-find-what-changed | 543,748 | 533,635 | +10,113 | +1.90% | skill 1/1; base 1/1 |
| claude-code | 02-gpu-decode-rice-mosaic | 383,760 | 423,337 | -39,577 | -9.35% | skill 1/1; base 1/1 |
| claude-code | 03-flux-with-error-bars | 340,270 | 426,219 | -85,949 | -20.17% | skill 1/1; base 1/1 |
| claude-code | 04-four-gpus-subtraction | 591,588 | 555,804 | +35,784 | +6.44% | skill 1/1; base 1/1 |
| claude-code | 05-sensor-recording-delay | 295,730 | 700,959 | -405,229 | -57.81% | skill 1/1; base 1/1 |
| claude-code | 06-end-to-end-pipeline-location | 405,373 | 666,633 | -261,260 | -39.19% | skill 1/1; base 1/1 |
| claude-code | 07-coadd-from-stack | 360,569 | 519,486 | -158,917 | -30.59% | skill 1/1; base 1/1 |
| claude-code | 08-affine-transform-no-wcs | 452,260 | 541,958 | -89,698 | -16.55% | skill 1/1; base 1/1 |
| claude-code | 09-plate-solve-before-align | 290,135 | 308,353 | -18,218 | -5.91% | skill 1/1; base 1/1 |
| claude-code | 10-score-fits-on-cpu-pretrained | 439,112 | 492,741 | -53,629 | -10.88% | skill 1/1; base 1/1 |
| claude-code | 11-ddp-validation-metric | 37,106 | 36,942 | +164 | +0.44% | skill 1/1; base 1/1 |
| claude-code | 12-astropy-header-edit | 35,339 | 35,255 | +84 | +0.24% | skill 1/1; base 1/1 |
| codex | All cases | 4,412,261 | 4,024,334 | +387,927 | +9.64% | skill 12/12; base 12/12 |
| codex | 01-find-what-changed | 459,290 | 498,649 | -39,359 | -7.89% | skill 1/1; base 1/1 |
| codex | 02-gpu-decode-rice-mosaic | 419,501 | 503,197 | -83,696 | -16.63% | skill 1/1; base 1/1 |
| codex | 03-flux-with-error-bars | 257,249 | 288,513 | -31,264 | -10.84% | skill 1/1; base 1/1 |
| codex | 04-four-gpus-subtraction | 745,788 | 366,784 | +379,004 | +103.33% | skill 1/1; base 1/1 |
| codex | 05-sensor-recording-delay | 348,142 | 378,543 | -30,401 | -8.03% | skill 1/1; base 1/1 |
| codex | 06-end-to-end-pipeline-location | 654,195 | 443,611 | +210,584 | +47.47% | skill 1/1; base 1/1 |
| codex | 07-coadd-from-stack | 413,005 | 463,538 | -50,533 | -10.90% | skill 1/1; base 1/1 |
| codex | 08-affine-transform-no-wcs | 396,514 | 402,522 | -6,008 | -1.49% | skill 1/1; base 1/1 |
| codex | 09-plate-solve-before-align | 325,151 | 294,723 | +30,428 | +10.32% | skill 1/1; base 1/1 |
| codex | 10-score-fits-on-cpu-pretrained | 348,903 | 344,044 | +4,859 | +1.41% | skill 1/1; base 1/1 |
| codex | 11-ddp-validation-metric | 26,877 | 22,734 | +4,143 | +18.22% | skill 1/1; base 1/1 |
| codex | 12-astropy-header-edit | 17,646 | 17,476 | +170 | +0.97% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 8,587,251 | 9,265,656 | -678,405 | -7.32% | skill 24/24; base 24/24 |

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
- **LOW** QUALITY/quality_discoverability: Description very long (389 chars, recommend 50-150) (`skills/cuphoton-discover/SKILL.md`)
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
