# Skill Benchmark: cuphoton-measure-signal-delay

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-measure-signal-delay`
- Validation status: `passed`
- Evaluation date: 2026-11-30
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:f9ce2af8eaeda50d6e07fcb810227159e0575bdc0e49d86fc9dd4179a185fbfc` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261130_234203_251_9d34f490900b`
- Source digest: `sha256:c25c78013060c4d412567b4fc5e7284fcb0eef9213de19a94fc17b80ab3af3ac` (skill-evaluator-source-tree/2)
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
| Overall | 91.9% — baseline ran, but no comparable score was available; uplift unavailable | 86.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 91.7% (-8.3 points) | 91.7% → 91.7% (±0.0 points) |
| Correctness | 93.3% → 98.3% (+5.0 points) | 91.7% → 95.0% (+3.3 points) |
| Discoverability | 96.5% — baseline ran, but no comparable score was available; uplift unavailable | 90.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 80.2% → 99.0% (+18.8 points) | 76.0% → 92.1% (+16.1 points) |
| Efficiency | 73.9% — baseline ran, but no comparable score was available; uplift unavailable | 60.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 90.7% → 95.6% (+4.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 83.5% → 87.2% (+3.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,758,054 | 4,623,580 | -1,865,526 | -40.35% | skill 12/12; base 12/12 |
| claude-code | 01-cable-delay-and-meaning | 514,470 | 463,841 | +50,629 | +10.92% | skill 1/1; base 1/1 |
| claude-code | 02-which-sensor-later-with-partial-block | 191,451 | 366,819 | -175,368 | -47.81% | skill 1/1; base 1/1 |
| claude-code | 03-reversed-pair-slow-loggers | 231,420 | 311,983 | -80,563 | -25.82% | skill 1/1; base 1/1 |
| claude-code | 04-flagged-calibration-pulses | 312,789 | 377,367 | -64,578 | -17.11% | skill 1/1; base 1/1 |
| claude-code | 05-dropout-coverage-rule | 191,323 | 524,261 | -332,938 | -63.51% | skill 1/1; base 1/1 |
| claude-code | 06-periodic-vibration | 237,556 | 921,875 | -684,319 | -74.23% | skill 1/1; base 1/1 |
| claude-code | 07-peak-at-search-limit | 274,200 | 433,937 | -159,737 | -36.81% | skill 1/1; base 1/1 |
| claude-code | 08-unrelated-recordings | 231,674 | 429,052 | -197,378 | -46.00% | skill 1/1; base 1/1 |
| claude-code | 09-delay-drifts-between-halves | 272,924 | 285,267 | -12,343 | -4.33% | skill 1/1; base 1/1 |
| claude-code | 10-integer-lag-for-delay-line | 192,896 | 402,344 | -209,448 | -52.06% | skill 1/1; base 1/1 |
| claude-code | 11-resample-to-common-rate | 35,742 | 35,571 | +171 | +0.48% | skill 1/1; base 1/1 |
| claude-code | 12-butterworth-lowpass-design | 71,609 | 71,263 | +346 | +0.49% | skill 1/1; base 1/1 |
| codex | All cases | 2,667,310 | 3,637,415 | -970,105 | -26.67% | skill 12/12; base 12/12 |
| codex | 01-cable-delay-and-meaning | 314,614 | 396,902 | -82,288 | -20.73% | skill 1/1; base 1/1 |
| codex | 02-which-sensor-later-with-partial-block | 280,313 | 302,349 | -22,036 | -7.29% | skill 1/1; base 1/1 |
| codex | 03-reversed-pair-slow-loggers | 211,537 | 325,833 | -114,296 | -35.08% | skill 1/1; base 1/1 |
| codex | 04-flagged-calibration-pulses | 265,487 | 412,172 | -146,685 | -35.59% | skill 1/1; base 1/1 |
| codex | 05-dropout-coverage-rule | 292,149 | 314,629 | -22,480 | -7.14% | skill 1/1; base 1/1 |
| codex | 06-periodic-vibration | 219,094 | 448,526 | -229,432 | -51.15% | skill 1/1; base 1/1 |
| codex | 07-peak-at-search-limit | 222,997 | 315,459 | -92,462 | -29.31% | skill 1/1; base 1/1 |
| codex | 08-unrelated-recordings | 155,853 | 181,268 | -25,415 | -14.02% | skill 1/1; base 1/1 |
| codex | 09-delay-drifts-between-halves | 281,573 | 378,983 | -97,410 | -25.70% | skill 1/1; base 1/1 |
| codex | 10-integer-lag-for-delay-line | 356,306 | 491,129 | -134,823 | -27.45% | skill 1/1; base 1/1 |
| codex | 11-resample-to-common-rate | 17,477 | 17,392 | +85 | +0.49% | skill 1/1; base 1/1 |
| codex | 12-butterworth-lowpass-design | 49,910 | 52,773 | -2,863 | -5.43% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,425,364 | 8,260,995 | -2,835,631 | -34.33% | skill 24/24; base 24/24 |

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
