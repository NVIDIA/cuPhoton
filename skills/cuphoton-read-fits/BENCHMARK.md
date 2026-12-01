# Skill Benchmark: cuphoton-read-fits

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-read-fits`
- Validation status: `passed`
- Evaluation date: 2026-12-01
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:8c89f151fb7d9b6a99dec53adefc37ee5d38cf4961ff379d2fcbbed3a7012621` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261201_004853_263_87f70a4c9fbf`
- Source digest: `sha256:e3646291348b192d326a8befd65bc8a5e06b0683eb094a16bc68e01ace0ec829` (skill-evaluator-source-tree/2)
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
| Overall | 92.6% — baseline ran, but no comparable score was available; uplift unavailable | 86.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 91.7% (-8.3 points) | 75.0% → 83.3% (+8.3 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Discoverability | 97.0% — baseline ran, but no comparable score was available; uplift unavailable | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 100.0% → 99.3% (-0.7 points) | 98.3% → 99.2% (+0.9 points) |
| Efficiency | 75.0% — baseline ran, but no comparable score was available; uplift unavailable | 59.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 93.6% → 96.3% (+2.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.2% → 89.3% (+2.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,960,016 | 4,124,775 | -1,164,759 | -28.24% | skill 12/12; base 12/12 |
| claude-code | 01-inventory-image-hdus | 188,642 | 317,570 | -128,928 | -40.60% | skill 1/1; base 1/1 |
| claude-code | 02-science-cutout-by-extver | 263,841 | 411,169 | -147,328 | -35.83% | skill 1/1; base 1/1 |
| claude-code | 03-uint32-quality-high-bit | 264,449 | 394,532 | -130,083 | -32.97% | skill 1/1; base 1/1 |
| claude-code | 04-blank-quality-plane-float | 225,597 | 401,388 | -175,791 | -43.80% | skill 1/1; base 1/1 |
| claude-code | 05-cutout-wcs-origin-shift | 305,517 | 539,593 | -234,076 | -43.38% | skill 1/1; base 1/1 |
| claude-code | 06-two-science-candidates | 225,487 | 425,883 | -200,396 | -47.05% | skill 1/1; base 1/1 |
| claude-code | 07-auto-reader-reason-cpu | 264,620 | 298,815 | -34,195 | -11.44% | skill 1/1; base 1/1 |
| claude-code | 08-compressed-eligibility-and-joint-request | 264,387 | 315,281 | -50,894 | -16.14% | skill 1/1; base 1/1 |
| claude-code | 09-explicit-xdr-and-device-without-cuda | 187,390 | 269,696 | -82,306 | -30.52% | skill 1/1; base 1/1 |
| claude-code | 10-section-outside-image | 225,612 | 491,678 | -266,066 | -54.11% | skill 1/1; base 1/1 |
| claude-code | 11-binary-table-column-mean | 509,141 | 223,958 | +285,183 | +127.34% | skill 1/1; base 1/1 |
| claude-code | 12-edit-header-keyword | 35,333 | 35,212 | +121 | +0.34% | skill 1/1; base 1/1 |
| codex | All cases | 2,041,206 | 2,348,165 | -306,959 | -13.07% | skill 12/12; base 12/12 |
| codex | 01-inventory-image-hdus | 258,029 | 251,277 | +6,752 | +2.69% | skill 1/1; base 1/1 |
| codex | 02-science-cutout-by-extver | 168,484 | 191,307 | -22,823 | -11.93% | skill 1/1; base 1/1 |
| codex | 03-uint32-quality-high-bit | 144,866 | 223,471 | -78,605 | -35.17% | skill 1/1; base 1/1 |
| codex | 04-blank-quality-plane-float | 132,414 | 170,102 | -37,688 | -22.16% | skill 1/1; base 1/1 |
| codex | 05-cutout-wcs-origin-shift | 223,887 | 366,945 | -143,058 | -38.99% | skill 1/1; base 1/1 |
| codex | 06-two-science-candidates | 126,670 | 235,787 | -109,117 | -46.28% | skill 1/1; base 1/1 |
| codex | 07-auto-reader-reason-cpu | 126,757 | 158,622 | -31,865 | -20.09% | skill 1/1; base 1/1 |
| codex | 08-compressed-eligibility-and-joint-request | 260,853 | 279,995 | -19,142 | -6.84% | skill 1/1; base 1/1 |
| codex | 09-explicit-xdr-and-device-without-cuda | 281,093 | 205,433 | +75,660 | +36.83% | skill 1/1; base 1/1 |
| codex | 10-section-outside-image | 147,302 | 150,258 | -2,956 | -1.97% | skill 1/1; base 1/1 |
| codex | 11-binary-table-column-mean | 153,293 | 97,498 | +55,795 | +57.23% | skill 1/1; base 1/1 |
| codex | 12-edit-header-keyword | 17,558 | 17,470 | +88 | +0.50% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,001,222 | 6,472,940 | -1,471,718 | -22.74% | skill 24/24; base 24/24 |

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
