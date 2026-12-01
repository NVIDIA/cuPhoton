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
- Dataset digest: `sha256:ab0823338bc2661fc0afe613e52ad556b09c1b2f28aace28df09538c96ad9e1b` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261201_000934_956_4c5ba2644d03`
- Source digest: `sha256:4176263117eade8d9da1a365ffc51eaf451caf573b441ca254cdd715508fda68` (skill-evaluator-source-tree/2)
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
| Overall | 95.4% — baseline ran, but no comparable score was available; uplift unavailable | 86.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 100.0% (+8.3 points) | 79.2% → 91.7% (+12.5 points) |
| Correctness | 91.7% → 98.3% (+6.6 points) | 93.3% → 100.0% (+6.7 points) |
| Discoverability | 97.3% — baseline ran, but no comparable score was available; uplift unavailable | 87.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 79.9% → 96.9% (+17.0 points) | 72.4% → 92.6% (+20.2 points) |
| Efficiency | 84.6% — baseline ran, but no comparable score was available; uplift unavailable | 62.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 87.6% → 93.7% (+6.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 78.1% → 82.8% (+4.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,934,151 | 6,387,414 | -3,453,263 | -54.06% | skill 12/12; base 12/12 |
| claude-code | 01-weight-map-flux-error | 333,841 | 406,674 | -72,833 | -17.91% | skill 1/1; base 1/1 |
| claude-code | 02-closed-form-shifted-reference | 343,770 | 1,115,936 | -772,166 | -69.19% | skill 1/1; base 1/1 |
| claude-code | 03-measured-factor-resampled-image | 425,798 | 495,240 | -69,442 | -14.02% | skill 1/1; base 1/1 |
| claude-code | 04-rotated-grid-undefined-factor | 296,141 | 1,029,619 | -733,478 | -71.24% | skill 1/1; base 1/1 |
| claude-code | 05-dipole-without-variance-plane | 338,472 | 562,880 | -224,408 | -39.87% | skill 1/1; base 1/1 |
| claude-code | 06-pull-test-injected-sources | 328,550 | 362,160 | -33,610 | -9.28% | skill 1/1; base 1/1 |
| claude-code | 07-factor-below-one | 285,117 | 437,625 | -152,508 | -34.85% | skill 1/1; base 1/1 |
| claude-code | 08-budget-excluded-correlation | 122,392 | 406,165 | -283,773 | -69.87% | skill 1/1; base 1/1 |
| claude-code | 09-budget-invalid-row-and-sky-term | 122,257 | 231,844 | -109,587 | -47.27% | skill 1/1; base 1/1 |
| claude-code | 10-disabled-budget-and-config | 121,788 | 1,124,390 | -1,002,602 | -89.17% | skill 1/1; base 1/1 |
| claude-code | 11-bootstrap-median-interval | 106,895 | 106,566 | +329 | +0.31% | skill 1/1; base 1/1 |
| claude-code | 12-ensemble-surrogate-spread | 109,130 | 108,315 | +815 | +0.75% | skill 1/1; base 1/1 |
| codex | All cases | 4,209,610 | 6,187,621 | -1,978,011 | -31.97% | skill 12/12; base 12/12 |
| codex | 01-weight-map-flux-error | 402,444 | 368,494 | +33,950 | +9.21% | skill 1/1; base 1/1 |
| codex | 02-closed-form-shifted-reference | 487,486 | 1,150,238 | -662,752 | -57.62% | skill 1/1; base 1/1 |
| codex | 03-measured-factor-resampled-image | 482,645 | 670,484 | -187,839 | -28.02% | skill 1/1; base 1/1 |
| codex | 04-rotated-grid-undefined-factor | 474,777 | 1,041,838 | -567,061 | -54.43% | skill 1/1; base 1/1 |
| codex | 05-dipole-without-variance-plane | 535,919 | 520,998 | +14,921 | +2.86% | skill 1/1; base 1/1 |
| codex | 06-pull-test-injected-sources | 710,547 | 667,252 | +43,295 | +6.49% | skill 1/1; base 1/1 |
| codex | 07-factor-below-one | 364,891 | 580,910 | -216,019 | -37.19% | skill 1/1; base 1/1 |
| codex | 08-budget-excluded-correlation | 388,503 | 386,362 | +2,141 | +0.55% | skill 1/1; base 1/1 |
| codex | 09-budget-invalid-row-and-sky-term | 153,992 | 319,260 | -165,268 | -51.77% | skill 1/1; base 1/1 |
| codex | 10-disabled-budget-and-config | 80,333 | 370,068 | -289,735 | -78.29% | skill 1/1; base 1/1 |
| codex | 11-bootstrap-median-interval | 55,426 | 55,253 | +173 | +0.31% | skill 1/1; base 1/1 |
| codex | 12-ensemble-surrogate-spread | 72,647 | 56,464 | +16,183 | +28.66% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 7,143,761 | 12,575,035 | -5,431,274 | -43.19% | skill 24/24; base 24/24 |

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
- **LOW** QUALITY/quality_discoverability: Description very long (393 chars, recommend 50-150) (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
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
