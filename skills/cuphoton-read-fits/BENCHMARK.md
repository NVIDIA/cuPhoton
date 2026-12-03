# Skill Benchmark: cuphoton-read-fits

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-read-fits`
- Validation status: `passed`
- Evaluation date: 2026-12-03
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:d7a04cddc021634d9a49b7360cebd0021300c6fbdbe76a8a1862bf5f5b3e3f5c` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261203_002823_288_70ced85057f5`
- Source digest: `sha256:165781a5e4f21c639d7fbbe9f97981486804e91c401ba4d2287c1acb898699b5` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| cuphoton-read-fits | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-read-fits | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-read-fits | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-read-fits | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-read-fits | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `cuphoton-read-fits`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 91.6% — baseline ran, but no comparable score was available; uplift unavailable | 89.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 83.3% (-16.7 points) | 70.8% → 95.8% (+25.0 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Discoverability | 97.4% — baseline ran, but no comparable score was available; uplift unavailable | 90.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 95.8% → 99.2% (+3.4 points) | 100.0% → 100.0% (±0.0 points) |
| Efficiency | 77.8% — baseline ran, but no comparable score was available; uplift unavailable | 60.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 92.6% → 95.9% (+3.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 86.3% → 88.9% (+2.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,030,457 | 5,148,474 | -2,118,017 | -41.14% | skill 12/12; base 12/12 |
| claude-code | 01-inventory-image-hdus | 229,734 | 444,966 | -215,232 | -48.37% | skill 1/1; base 1/1 |
| claude-code | 02-science-cutout-iraf-section | 308,265 | 438,126 | -129,861 | -29.64% | skill 1/1; base 1/1 |
| claude-code | 03-uint32-quality-high-bit | 311,650 | 397,349 | -85,699 | -21.57% | skill 1/1; base 1/1 |
| claude-code | 04-blank-quality-plane-float | 227,639 | 314,841 | -87,202 | -27.70% | skill 1/1; base 1/1 |
| claude-code | 05-cutout-wcs-origin-shift | 307,304 | 580,908 | -273,604 | -47.10% | skill 1/1; base 1/1 |
| claude-code | 06-two-science-candidates | 227,625 | 301,935 | -74,310 | -24.61% | skill 1/1; base 1/1 |
| claude-code | 07-default-reader-on-gpu-node | 190,455 | 380,877 | -190,422 | -50.00% | skill 1/1; base 1/1 |
| claude-code | 08-compressed-eligibility-and-joint-request | 268,043 | 1,127,052 | -859,009 | -76.22% | skill 1/1; base 1/1 |
| claude-code | 09-explicit-xdr-and-device-without-cuda | 227,945 | 429,980 | -202,035 | -46.99% | skill 1/1; base 1/1 |
| claude-code | 10-stamp-sky-position-lookup-table | 232,029 | 479,048 | -247,019 | -51.56% | skill 1/1; base 1/1 |
| claude-code | 11-binary-table-column-mean | 464,311 | 218,164 | +246,147 | +112.83% | skill 1/1; base 1/1 |
| claude-code | 12-edit-header-keyword | 35,457 | 35,228 | +229 | +0.65% | skill 1/1; base 1/1 |
| codex | All cases | 2,072,252 | 2,785,282 | -713,030 | -25.60% | skill 12/12; base 12/12 |
| codex | 01-inventory-image-hdus | 221,982 | 212,257 | +9,725 | +4.58% | skill 1/1; base 1/1 |
| codex | 02-science-cutout-iraf-section | 132,353 | 189,053 | -56,700 | -29.99% | skill 1/1; base 1/1 |
| codex | 03-uint32-quality-high-bit | 164,956 | 177,802 | -12,846 | -7.22% | skill 1/1; base 1/1 |
| codex | 04-blank-quality-plane-float | 142,926 | 222,991 | -80,065 | -35.91% | skill 1/1; base 1/1 |
| codex | 05-cutout-wcs-origin-shift | 253,316 | 320,069 | -66,753 | -20.86% | skill 1/1; base 1/1 |
| codex | 06-two-science-candidates | 107,396 | 183,647 | -76,251 | -41.52% | skill 1/1; base 1/1 |
| codex | 07-default-reader-on-gpu-node | 249,240 | 249,545 | -305 | -0.12% | skill 1/1; base 1/1 |
| codex | 08-compressed-eligibility-and-joint-request | 216,574 | 358,663 | -142,089 | -39.62% | skill 1/1; base 1/1 |
| codex | 09-explicit-xdr-and-device-without-cuda | 232,363 | 352,109 | -119,746 | -34.01% | skill 1/1; base 1/1 |
| codex | 10-stamp-sky-position-lookup-table | 210,396 | 401,783 | -191,387 | -47.63% | skill 1/1; base 1/1 |
| codex | 11-binary-table-column-mean | 123,155 | 100,048 | +23,107 | +23.10% | skill 1/1; base 1/1 |
| codex | 12-edit-header-keyword | 17,595 | 17,315 | +280 | +1.62% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,102,709 | 7,933,756 | -2,831,047 | -35.68% | skill 24/24; base 24/24 |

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

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-read-fits/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-read-fits/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description doesn't mention WHEN to use this skill (`skills/cuphoton-read-fits/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-read-fits/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`skills/cuphoton-read-fits/SKILL.md`)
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
