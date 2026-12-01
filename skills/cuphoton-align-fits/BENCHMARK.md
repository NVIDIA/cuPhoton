# Skill Benchmark: cuphoton-align-fits

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-align-fits`
- Validation status: `passed`
- Evaluation date: 2026-12-01
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:8d59888e28390a15c2de1b73ff9bc023287fabb7d4380bad43bb8b1f03521bda` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261201_004853_263_0a1be314e592`
- Source digest: `sha256:ca46308893d77f08ec4b65969c15a4cd3a929e1a9fb7f13672ec9637e4f50888` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| cuphoton-align-fits | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-align-fits | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-align-fits | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-align-fits | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-align-fits | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `cuphoton-align-fits`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 93.8% — baseline ran, but no comparable score was available; uplift unavailable | 82.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 91.7% (±0.0 points) | 91.7% → 62.5% (-29.2 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) | 93.3% → 100.0% (+6.7 points) |
| Discoverability | 96.6% — baseline ran, but no comparable score was available; uplift unavailable | 89.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 97.3% → 99.2% (+1.9 points) | 83.8% → 97.9% (+14.1 points) |
| Efficiency | 81.4% — baseline ran, but no comparable score was available; uplift unavailable | 60.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 89.5% → 93.6% (+4.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 79.4% → 85.3% (+5.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,693,977 | 6,815,481 | -3,121,504 | -45.80% | skill 12/12; base 12/12 |
| claude-code | 01-two-visits-to-reference | 379,395 | 701,058 | -321,663 | -45.88% | skill 1/1; base 1/1 |
| claude-code | 02-mosaic-grid-in-hdu2 | 283,157 | 689,647 | -406,490 | -58.94% | skill 1/1; base 1/1 |
| claude-code | 03-surface-brightness-background | 315,827 | 521,357 | -205,530 | -39.42% | skill 1/1; base 1/1 |
| claude-code | 04-flux-per-pixel-photometry | 279,325 | 571,550 | -292,225 | -51.13% | skill 1/1; base 1/1 |
| claude-code | 05-science-hdu-differs | 281,165 | 697,925 | -416,760 | -59.71% | skill 1/1; base 1/1 |
| claude-code | 06-pointing-without-overlap | 374,074 | 600,905 | -226,831 | -37.75% | skill 1/1; base 1/1 |
| claude-code | 07-inaccurate-header-astrometry | 326,602 | 584,722 | -258,120 | -44.14% | skill 1/1; base 1/1 |
| claude-code | 08-frame-without-wcs | 277,781 | 560,565 | -282,784 | -50.45% | skill 1/1; base 1/1 |
| claude-code | 09-variance-and-dq-planes | 279,642 | 568,716 | -289,074 | -50.83% | skill 1/1; base 1/1 |
| claude-code | 10-bilinear-science-and-dq | 460,202 | 881,676 | -421,474 | -47.80% | skill 1/1; base 1/1 |
| claude-code | 11-cutout-without-resampling | 292,300 | 293,427 | -1,127 | -0.38% | skill 1/1; base 1/1 |
| claude-code | 12-combine-aligned-cube | 144,507 | 143,933 | +574 | +0.40% | skill 1/1; base 1/1 |
| codex | All cases | 4,271,562 | 5,556,007 | -1,284,445 | -23.12% | skill 12/12; base 12/12 |
| codex | 01-two-visits-to-reference | 287,764 | 484,156 | -196,392 | -40.56% | skill 1/1; base 1/1 |
| codex | 02-mosaic-grid-in-hdu2 | 374,820 | 506,231 | -131,411 | -25.96% | skill 1/1; base 1/1 |
| codex | 03-surface-brightness-background | 326,510 | 618,241 | -291,731 | -47.19% | skill 1/1; base 1/1 |
| codex | 04-flux-per-pixel-photometry | 294,230 | 527,324 | -233,094 | -44.20% | skill 1/1; base 1/1 |
| codex | 05-science-hdu-differs | 611,169 | 450,547 | +160,622 | +35.65% | skill 1/1; base 1/1 |
| codex | 06-pointing-without-overlap | 329,517 | 548,721 | -219,204 | -39.95% | skill 1/1; base 1/1 |
| codex | 07-inaccurate-header-astrometry | 494,761 | 790,233 | -295,472 | -37.39% | skill 1/1; base 1/1 |
| codex | 08-frame-without-wcs | 375,142 | 466,859 | -91,717 | -19.65% | skill 1/1; base 1/1 |
| codex | 09-variance-and-dq-planes | 401,636 | 459,778 | -58,142 | -12.65% | skill 1/1; base 1/1 |
| codex | 10-bilinear-science-and-dq | 543,499 | 487,823 | +55,676 | +11.41% | skill 1/1; base 1/1 |
| codex | 11-cutout-without-resampling | 101,157 | 100,583 | +574 | +0.57% | skill 1/1; base 1/1 |
| codex | 12-combine-aligned-cube | 131,357 | 115,511 | +15,846 | +13.72% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 7,965,539 | 12,371,488 | -4,405,949 | -35.61% | skill 24/24; base 24/24 |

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

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-align-fits/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-align-fits/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-align-fits/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`skills/cuphoton-align-fits/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No limitations documented (`skills/cuphoton-align-fits/SKILL.md`)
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
