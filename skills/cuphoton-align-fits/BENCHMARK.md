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
- Dataset digest: `sha256:f8be64853018b77cf8a945ea9bd537c8877e0e1940d565e3960b31c236c15dee` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261201_203656_263_05a736d2a35d`
- Source digest: `sha256:f37b1a7a5a73e45d9a554c43f89f438ef1d5f96418380c8e6765188dacd0b20b` (skill-evaluator-source-tree/2)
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
| Overall | 95.2% — baseline ran, but no comparable score was available; uplift unavailable | 80.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 87.5% → 62.5% (-25.0 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) | 95.0% → 98.3% (+3.3 points) |
| Discoverability | 95.3% — baseline ran, but no comparable score was available; uplift unavailable | 87.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 100.0% → 100.0% (±0.0 points) | 84.8% → 97.9% (+13.1 points) |
| Efficiency | 80.6% — baseline ran, but no comparable score was available; uplift unavailable | 57.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 90.5% → 93.1% (+2.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 80.1% → 85.4% (+5.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,813,454 | 6,396,156 | -2,582,702 | -40.38% | skill 12/12; base 12/12 |
| claude-code | 01-two-visits-to-reference | 284,401 | 556,342 | -271,941 | -48.88% | skill 1/1; base 1/1 |
| claude-code | 02-mosaic-grid-in-hdu2 | 285,319 | 528,881 | -243,562 | -46.05% | skill 1/1; base 1/1 |
| claude-code | 03-surface-brightness-background | 410,038 | 514,500 | -104,462 | -20.30% | skill 1/1; base 1/1 |
| claude-code | 04-map-without-pixel-unit | 321,265 | 660,463 | -339,198 | -51.36% | skill 1/1; base 1/1 |
| claude-code | 05-science-hdu-differs | 327,290 | 565,731 | -238,441 | -42.15% | skill 1/1; base 1/1 |
| claude-code | 06-pointing-without-overlap | 285,798 | 487,598 | -201,800 | -41.39% | skill 1/1; base 1/1 |
| claude-code | 07-inaccurate-header-astrometry | 378,715 | 504,710 | -125,995 | -24.96% | skill 1/1; base 1/1 |
| claude-code | 08-frame-without-wcs | 280,333 | 540,571 | -260,238 | -48.14% | skill 1/1; base 1/1 |
| claude-code | 09-variance-and-dq-planes | 591,946 | 877,370 | -285,424 | -32.53% | skill 1/1; base 1/1 |
| claude-code | 10-distorted-wide-field-frame | 323,248 | 759,800 | -436,552 | -57.46% | skill 1/1; base 1/1 |
| claude-code | 11-cutout-without-resampling | 144,232 | 255,968 | -111,736 | -43.65% | skill 1/1; base 1/1 |
| claude-code | 12-combine-aligned-cube | 180,869 | 144,222 | +36,647 | +25.41% | skill 1/1; base 1/1 |
| codex | All cases | 3,896,822 | 5,293,999 | -1,397,177 | -26.39% | skill 12/12; base 12/12 |
| codex | 01-two-visits-to-reference | 379,123 | 392,945 | -13,822 | -3.52% | skill 1/1; base 1/1 |
| codex | 02-mosaic-grid-in-hdu2 | 360,580 | 532,841 | -172,261 | -32.33% | skill 1/1; base 1/1 |
| codex | 03-surface-brightness-background | 313,611 | 379,072 | -65,461 | -17.27% | skill 1/1; base 1/1 |
| codex | 04-map-without-pixel-unit | 172,959 | 578,831 | -405,872 | -70.12% | skill 1/1; base 1/1 |
| codex | 05-science-hdu-differs | 353,747 | 542,978 | -189,231 | -34.85% | skill 1/1; base 1/1 |
| codex | 06-pointing-without-overlap | 277,367 | 412,981 | -135,614 | -32.84% | skill 1/1; base 1/1 |
| codex | 07-inaccurate-header-astrometry | 491,370 | 591,655 | -100,285 | -16.95% | skill 1/1; base 1/1 |
| codex | 08-frame-without-wcs | 362,239 | 580,518 | -218,279 | -37.60% | skill 1/1; base 1/1 |
| codex | 09-variance-and-dq-planes | 551,530 | 599,102 | -47,572 | -7.94% | skill 1/1; base 1/1 |
| codex | 10-distorted-wide-field-frame | 416,621 | 435,289 | -18,668 | -4.29% | skill 1/1; base 1/1 |
| codex | 11-cutout-without-resampling | 101,114 | 100,577 | +537 | +0.53% | skill 1/1; base 1/1 |
| codex | 12-combine-aligned-cube | 116,561 | 147,210 | -30,649 | -20.82% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 7,710,276 | 11,690,155 | -3,979,879 | -34.04% | skill 24/24; base 24/24 |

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
