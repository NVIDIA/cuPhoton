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
- Tier 3 run ID: `20261201_030350_263_9effbd37cb7c`
- Source digest: `sha256:63edc389e277cca02e3fe3a9fa06beb7e6811244e7812a58758da401f0223eb5` (skill-evaluator-source-tree/2)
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
| Overall | 93.6% — baseline ran, but no comparable score was available; uplift unavailable | 81.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 87.5% → 75.0% (-12.5 points) |
| Correctness | 90.0% → 98.3% (+8.3 points) | 93.3% → 98.3% (+5.0 points) |
| Discoverability | 95.5% — baseline ran, but no comparable score was available; uplift unavailable | 83.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 81.0% → 90.6% (+9.6 points) | 76.9% → 87.9% (+11.0 points) |
| Efficiency | 83.4% — baseline ran, but no comparable score was available; uplift unavailable | 64.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 87.3% → 92.5% (+5.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 78.3% → 82.0% (+3.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,190,685 | 6,536,358 | -3,345,673 | -51.19% | skill 12/12; base 12/12 |
| claude-code | 01-weight-map-flux-error | 341,139 | 477,028 | -135,889 | -28.49% | skill 1/1; base 1/1 |
| claude-code | 02-closed-form-shifted-reference | 409,910 | 896,580 | -486,670 | -54.28% | skill 1/1; base 1/1 |
| claude-code | 03-measured-factor-resampled-image | 487,325 | 491,526 | -4,201 | -0.85% | skill 1/1; base 1/1 |
| claude-code | 04-rotated-grid-undefined-factor | 348,988 | 1,380,264 | -1,031,276 | -74.72% | skill 1/1; base 1/1 |
| claude-code | 05-dipole-without-variance-plane | 349,499 | 738,511 | -389,012 | -52.68% | skill 1/1; base 1/1 |
| claude-code | 06-factor-for-weighted-forced-flux | 346,218 | 506,442 | -160,224 | -31.64% | skill 1/1; base 1/1 |
| claude-code | 07-factor-below-one | 252,420 | 632,275 | -379,855 | -60.08% | skill 1/1; base 1/1 |
| claude-code | 08-budget-excluded-correlation | 180,679 | 488,104 | -307,425 | -62.98% | skill 1/1; base 1/1 |
| claude-code | 09-budget-invalid-row-and-sky-term | 129,207 | 522,919 | -393,712 | -75.29% | skill 1/1; base 1/1 |
| claude-code | 10-disabled-budget | 127,955 | 186,810 | -58,855 | -31.51% | skill 1/1; base 1/1 |
| claude-code | 11-bootstrap-median-interval | 106,846 | 106,480 | +366 | +0.34% | skill 1/1; base 1/1 |
| claude-code | 12-ensemble-surrogate-spread | 110,499 | 109,419 | +1,080 | +0.99% | skill 1/1; base 1/1 |
| codex | All cases | 4,544,626 | 6,100,927 | -1,556,301 | -25.51% | skill 12/12; base 12/12 |
| codex | 01-weight-map-flux-error | 287,977 | 276,827 | +11,150 | +4.03% | skill 1/1; base 1/1 |
| codex | 02-closed-form-shifted-reference | 577,316 | 1,156,262 | -578,946 | -50.07% | skill 1/1; base 1/1 |
| codex | 03-measured-factor-resampled-image | 483,055 | 627,124 | -144,069 | -22.97% | skill 1/1; base 1/1 |
| codex | 04-rotated-grid-undefined-factor | 788,493 | 920,001 | -131,508 | -14.29% | skill 1/1; base 1/1 |
| codex | 05-dipole-without-variance-plane | 538,626 | 464,313 | +74,313 | +16.00% | skill 1/1; base 1/1 |
| codex | 06-factor-for-weighted-forced-flux | 418,292 | 564,257 | -145,965 | -25.87% | skill 1/1; base 1/1 |
| codex | 07-factor-below-one | 382,897 | 599,472 | -216,575 | -36.13% | skill 1/1; base 1/1 |
| codex | 08-budget-excluded-correlation | 330,219 | 585,497 | -255,278 | -43.60% | skill 1/1; base 1/1 |
| codex | 09-budget-invalid-row-and-sky-term | 188,061 | 310,045 | -121,984 | -39.34% | skill 1/1; base 1/1 |
| codex | 10-disabled-budget | 410,360 | 473,773 | -63,413 | -13.38% | skill 1/1; base 1/1 |
| codex | 11-bootstrap-median-interval | 56,553 | 55,662 | +891 | +1.60% | skill 1/1; base 1/1 |
| codex | 12-ensemble-surrogate-spread | 82,777 | 67,694 | +15,083 | +22.28% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 7,735,311 | 12,637,285 | -4,901,974 | -38.79% | skill 24/24; base 24/24 |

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
