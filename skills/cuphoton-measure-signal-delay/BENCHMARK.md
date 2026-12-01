# Skill Benchmark: cuphoton-measure-signal-delay

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-measure-signal-delay`
- Validation status: `passed`
- Evaluation date: 2026-12-01
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:5df7921aec4c3d6ebdef3acbce1ff10115af25f2525cf9dd33a057e68e43acc6` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261201_024205_263_c5541ec3d499`
- Source digest: `sha256:a53b04a9b301b1cd4d50111c422f9b7ac3751dd149d4e3c5bd21aad88ce8f9d0` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| cuphoton-measure-signal-delay | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-measure-signal-delay | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-measure-signal-delay | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-measure-signal-delay | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-measure-signal-delay | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `cuphoton-measure-signal-delay`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 93.4% — baseline ran, but no comparable score was available; uplift unavailable | 85.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 83.3% → 87.5% (+4.2 points) |
| Correctness | 95.0% → 98.3% (+3.3 points) | 85.0% → 100.0% (+15.0 points) |
| Discoverability | 99.5% — baseline ran, but no comparable score was available; uplift unavailable | 89.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 86.7% → 95.8% (+9.1 points) | 68.8% → 91.7% (+22.9 points) |
| Efficiency | 73.4% — baseline ran, but no comparable score was available; uplift unavailable | 58.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 90.6% → 95.8% (+5.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 82.2% → 86.0% (+3.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,312,696 | 4,633,116 | -2,320,420 | -50.08% | skill 12/12; base 12/12 |
| claude-code | 01-cable-delay-and-meaning | 231,772 | 414,936 | -183,164 | -44.14% | skill 1/1; base 1/1 |
| claude-code | 02-which-sensor-later-with-partial-block | 191,665 | 463,722 | -272,057 | -58.67% | skill 1/1; base 1/1 |
| claude-code | 03-reversed-pair-slow-loggers | 192,407 | 326,202 | -133,795 | -41.02% | skill 1/1; base 1/1 |
| claude-code | 04-flagged-calibration-pulses | 192,391 | 367,903 | -175,512 | -47.71% | skill 1/1; base 1/1 |
| claude-code | 05-dropout-coverage-rule | 191,950 | 410,273 | -218,323 | -53.21% | skill 1/1; base 1/1 |
| claude-code | 06-periodic-vibration | 239,115 | 835,708 | -596,593 | -71.39% | skill 1/1; base 1/1 |
| claude-code | 07-peak-at-search-limit | 271,013 | 482,668 | -211,655 | -43.85% | skill 1/1; base 1/1 |
| claude-code | 08-unrelated-recordings | 231,070 | 345,768 | -114,698 | -33.17% | skill 1/1; base 1/1 |
| claude-code | 09-delay-drifts-between-halves | 232,570 | 463,226 | -230,656 | -49.79% | skill 1/1; base 1/1 |
| claude-code | 10-integer-lag-for-delay-line | 231,543 | 415,034 | -183,491 | -44.21% | skill 1/1; base 1/1 |
| claude-code | 11-resample-to-common-rate | 35,679 | 35,631 | +48 | +0.13% | skill 1/1; base 1/1 |
| claude-code | 12-butterworth-lowpass-design | 71,521 | 72,045 | -524 | -0.73% | skill 1/1; base 1/1 |
| codex | All cases | 2,960,945 | 3,647,081 | -686,136 | -18.81% | skill 12/12; base 12/12 |
| codex | 01-cable-delay-and-meaning | 247,119 | 430,120 | -183,001 | -42.55% | skill 1/1; base 1/1 |
| codex | 02-which-sensor-later-with-partial-block | 278,523 | 369,987 | -91,464 | -24.72% | skill 1/1; base 1/1 |
| codex | 03-reversed-pair-slow-loggers | 222,461 | 341,466 | -119,005 | -34.85% | skill 1/1; base 1/1 |
| codex | 04-flagged-calibration-pulses | 288,702 | 440,015 | -151,313 | -34.39% | skill 1/1; base 1/1 |
| codex | 05-dropout-coverage-rule | 295,931 | 340,793 | -44,862 | -13.16% | skill 1/1; base 1/1 |
| codex | 06-periodic-vibration | 463,457 | 326,924 | +136,533 | +41.76% | skill 1/1; base 1/1 |
| codex | 07-peak-at-search-limit | 272,367 | 306,081 | -33,714 | -11.01% | skill 1/1; base 1/1 |
| codex | 08-unrelated-recordings | 197,438 | 235,274 | -37,836 | -16.08% | skill 1/1; base 1/1 |
| codex | 09-delay-drifts-between-halves | 274,019 | 288,564 | -14,545 | -5.04% | skill 1/1; base 1/1 |
| codex | 10-integer-lag-for-delay-line | 354,495 | 498,004 | -143,509 | -28.82% | skill 1/1; base 1/1 |
| codex | 11-resample-to-common-rate | 17,490 | 17,267 | +223 | +1.29% | skill 1/1; base 1/1 |
| codex | 12-butterworth-lowpass-design | 48,943 | 52,586 | -3,643 | -6.93% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,273,641 | 8,280,197 | -3,006,556 | -36.31% | skill 24/24; base 24/24 |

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

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-measure-signal-delay/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-measure-signal-delay/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description very long (234 chars, recommend 50-150) (`skills/cuphoton-measure-signal-delay/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-measure-signal-delay/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`skills/cuphoton-measure-signal-delay/SKILL.md`)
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
