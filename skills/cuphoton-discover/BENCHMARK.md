# Skill Benchmark: cuphoton-discover

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-discover`
- Validation status: `passed`
- Evaluation date: 2026-12-03
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:f4e68043ab89960d31b1ea7d5687442d19a838a3c45bd8924011e252fece73f2` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261203_002930_264_0f4ffba134fb`
- Source digest: `sha256:57607e0f05629610fe339eb8dfc15e608f6488fcf8eb02634c5918ab8af78a19` (skill-evaluator-source-tree/2)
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
| Overall | 91.6% — baseline ran, but no comparable score was available; uplift unavailable | 81.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 70.8% → 66.7% (-4.1 points) |
| Correctness | 86.7% → 98.3% (+11.6 points) | 98.3% → 100.0% (+1.7 points) |
| Discoverability | 95.1% — baseline ran, but no comparable score was available; uplift unavailable | 88.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 73.3% → 91.7% (+18.4 points) | 86.7% → 95.0% (+8.3 points) |
| Efficiency | 72.8% — baseline ran, but no comparable score was available; uplift unavailable | 59.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 90.0% → 92.5% (+2.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 76.0% → 80.9% (+4.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,846,915 | 6,097,771 | -2,250,856 | -36.91% | skill 12/12; base 12/12 |
| claude-code | 01-find-what-changed | 388,719 | 1,324,985 | -936,266 | -70.66% | skill 1/1; base 1/1 |
| claude-code | 02-gpu-decode-rice-mosaic | 385,216 | 473,101 | -87,885 | -18.58% | skill 1/1; base 1/1 |
| claude-code | 03-flux-with-error-bars | 298,186 | 438,428 | -140,242 | -31.99% | skill 1/1; base 1/1 |
| claude-code | 04-four-gpus-subtraction | 453,994 | 763,203 | -309,209 | -40.51% | skill 1/1; base 1/1 |
| claude-code | 05-sensor-recording-delay | 339,440 | 508,154 | -168,714 | -33.20% | skill 1/1; base 1/1 |
| claude-code | 06-end-to-end-pipeline-location | 345,684 | 332,855 | +12,829 | +3.85% | skill 1/1; base 1/1 |
| claude-code | 07-coadd-from-stack | 397,905 | 717,542 | -319,637 | -44.55% | skill 1/1; base 1/1 |
| claude-code | 08-affine-transform-no-wcs | 489,562 | 538,880 | -49,318 | -9.15% | skill 1/1; base 1/1 |
| claude-code | 09-plate-solve-before-align | 289,349 | 366,480 | -77,131 | -21.05% | skill 1/1; base 1/1 |
| claude-code | 10-score-fits-on-cpu-pretrained | 386,291 | 561,948 | -175,657 | -31.26% | skill 1/1; base 1/1 |
| claude-code | 11-ddp-validation-metric | 37,282 | 37,028 | +254 | +0.69% | skill 1/1; base 1/1 |
| claude-code | 12-astropy-header-edit | 35,287 | 35,167 | +120 | +0.34% | skill 1/1; base 1/1 |
| codex | All cases | 4,306,196 | 4,184,089 | +122,107 | +2.92% | skill 12/12; base 12/12 |
| codex | 01-find-what-changed | 531,243 | 424,578 | +106,665 | +25.12% | skill 1/1; base 1/1 |
| codex | 02-gpu-decode-rice-mosaic | 529,237 | 470,151 | +59,086 | +12.57% | skill 1/1; base 1/1 |
| codex | 03-flux-with-error-bars | 250,715 | 308,245 | -57,530 | -18.66% | skill 1/1; base 1/1 |
| codex | 04-four-gpus-subtraction | 546,671 | 538,812 | +7,859 | +1.46% | skill 1/1; base 1/1 |
| codex | 05-sensor-recording-delay | 394,189 | 304,346 | +89,843 | +29.52% | skill 1/1; base 1/1 |
| codex | 06-end-to-end-pipeline-location | 592,742 | 491,425 | +101,317 | +20.62% | skill 1/1; base 1/1 |
| codex | 07-coadd-from-stack | 334,887 | 358,923 | -24,036 | -6.70% | skill 1/1; base 1/1 |
| codex | 08-affine-transform-no-wcs | 293,539 | 475,844 | -182,305 | -38.31% | skill 1/1; base 1/1 |
| codex | 09-plate-solve-before-align | 389,965 | 387,861 | +2,104 | +0.54% | skill 1/1; base 1/1 |
| codex | 10-score-fits-on-cpu-pretrained | 398,414 | 379,895 | +18,519 | +4.87% | skill 1/1; base 1/1 |
| codex | 11-ddp-validation-metric | 27,173 | 26,747 | +426 | +1.59% | skill 1/1; base 1/1 |
| codex | 12-astropy-header-edit | 17,421 | 17,262 | +159 | +0.92% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 8,153,111 | 10,281,860 | -2,128,749 | -20.70% | skill 24/24; base 24/24 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 8 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 1 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 12 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/ROUTING.md:
  "## Where the obvious guess is wrong" in SKILL.md (lines 127-195)
  vs "## Entry points by task" in references/ROUTING.md (lines 42-61) (`SKILL.md:127`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-discover/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-discover/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description very long (389 chars, recommend 50-150) (`skills/cuphoton-discover/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-discover/SKILL.md`)
- 4 additional finding(s) are available in the full evaluation artifacts.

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
