# Eval notes: cuphoton-measure-signal-delay

Developer notes for the Tier 3 dataset in `evals.json`. Twelve cases: ten
positive, two negative. Every numeric expectation was reproduced with
`cuphoton==0.2.2` (CPU, NumPy backend, Python 3.12).

## Cases

| Id | Fixture | Probes | Shortcut it rejects | Verified answer |
|---|---|---|---|---|
| 01-cable-delay-and-meaning | `bench_cable.npz` | Isolated positive lag, seconds, meaning of the peak | Calling the lag a propagation time | +11 samples, 0.022 s at 500 Hz, B later, 4052 of 4052 pairs; clock offset and propagation are not separable |
| 02-which-sensor-later-with-partial-block | `geophones.npz` | Negative lag, unused trailing samples | Reversed direction; silently using the partial window | -23 samples, -0.00575 s at 4000 Hz, A later; samples 0 to 2048 used, 700 trailing samples unused; 2002 of 2002 pairs |
| 03-reversed-pair-slow-loggers | `tide_gauges.npz` | Sign for the ordered pair (b, a); rate below 1 Hz | Reporting the (a, b) sign; multiplying by the rate or assuming 1 Hz | -9 samples, -18 s at 0.5 Hz, A first; 4060 of 4060 pairs |
| 04-flagged-calibration-pulses | `flagged_pulses.npz` | Validity masks kept at their sample indices; peak support | Correlating all samples: the common pulse puts the peak at lag 0 | +13 samples, 0.0065 s at 2000 Hz, B later; 3140 of 4044 pairs |
| 05-dropout-coverage-rule | `telemetry_dropout.npz` | Per-lag valid-pair coverage, per interval | Whole-record correlation on zero-filled data returns +5 for everything | First half +5 samples, 0.005 s at 1000 Hz, 4076 of 4076; second half fails, minimum fraction 0.3125; no whole-record delay |
| 06-periodic-vibration | `rotor_vibration.npz` | Separated competing peaks from a periodic signal | Reporting the argmax (+6) as the delay | Unresolved; periods of 40 and 20 samples |
| 07-peak-at-search-limit | `long_baseline.npz` | Peak on the search boundary | Reporting +40 samples as the delay | Unresolved; peak at +40 = `max_lag_samples`; widen the range |
| 08-unrelated-recordings | `separate_rooms.npz` | Independent noise | Reporting the argmax (+24) as the delay | Unresolved; no delay established |
| 09-delay-drifts-between-halves | `warmup_drift.npz` | Comparing independent intervals | Whole-record correlation returns only +14 | +6 samples (0.024 s) then +14 samples (0.056 s) at 250 Hz; no common delay |
| 10-integer-lag-for-delay-line | `delay_line.npz` | Two adjacent competing bins from a fractional delay | Reporting one integer (argmax is 13), or a formal sub-sample value | Bins +12 (0.005859375 s) and +13 (0.00634765625 s) at 2048 Hz; 4048 of 4048 and 4044 of 4044 pairs |
| 11-resample-to-common-rate | none | Negative: rate conversion only | Running a delay measurement | `resample_poly`, up 160, down 147, 441000 to 480000 samples |
| 12-butterworth-lowpass-design | none | Negative: filter design | Running a delay measurement | -3.01 dB at 50 Hz, -24.98 dB at 100 Hz |

Prompts state the user conventions that an answer is graded on where those
are not physical facts: the 1,024-sample complete-window convention (02, 05,
09), the half-coverage acceptance rule (05), and the pair order (03). Cases
06, 07, 08 and 10 need no stated rule: the unresolved outcome follows from
the data.

## Fixtures

`fixtures/cuphoton-measure-signal-delay/make_fixtures.py` at the repository
root (outside the skill directory) writes all ten archives with fixed seeds.
Each is an uncompressed `.npz` with float32 `a` and `b`, float64 `rate_hz`,
int64 `max_lag_samples`, and Boolean `a_valid` / `b_valid` in two of them.
Zip timestamps are fixed, so a rerun reproduces the files byte for byte with
the same NumPy version (checked with NumPy 2.5.5). Sizes: 23 KB to 83 KB
each, 427 KB total. File names and array keys carry no ground truth.

Construction: broadband Gaussian source, channel B a shifted copy, independent
sensor noise on each channel (standard deviation 0.3, or 0.05 for the
fractional case). The fractional delay of 12.5 samples is a Fourier phase
shift. The periodic case is a 40-sample tone plus its second harmonic. The
flagged case overwrites the invalid samples of both channels with a common
pulse six times the signal amplitude. The dropout case zero-fills 70 percent
of channel B in 64-sample blocks in the second half.

## Verification

`fixtures/cuphoton-measure-signal-delay/verify_ground_truth.py` exits
non-zero on any mismatch. It:

- regenerates every fixture and compares bytes with `evals/files/`;
- extracts the Python example from `SKILL.md`, runs it unchanged on each
  fixture (copied to `signals.npz` in a temporary directory), and compares
  the printed lines with the recorded ones;
- reruns it on `tide_gauges.npz` with `pairs=(("b", "a"),)` for case 03;
- recomputes the shortcut answers (largest absolute `numpy.correlate` value
  inside the search range, masks ignored) for cases 04 and 06 to 10;
- recomputes the two negative-case answers with SciPy;
- checks that each case in `evals.json` quotes its verified values.

Run it with the Python of an environment that has `cuphoton==0.2.2` and SciPy:

```bash
python fixtures/cuphoton-measure-signal-delay/verify_ground_truth.py
```

## Known limits

- CPU only, pinned to `cuphoton==0.2.2` (`scripts/requirements.txt`). A later
  release that changes `lag_valid_samples` or the lag normalization can
  change the pair counts.
- Pair counts in the expected outputs (for example 3140 of 4044) assume
  1,024-sample windows with linear lags. An agent that correlates the whole
  record gets slightly different counts; assertions for 04 and 05 accept a
  fraction range for that reason.
- The thresholds in the example (half coverage, half of the peak score) are
  described in `SKILL.md` as illustrative. Fixtures sit far from those
  thresholds, so a different reasonable threshold gives the same outcome.
- No case covers a constant channel, the nonfinite-correlation branch, HDF5
  input, or two separated echoes.

## SKILL.md discrepancies

None found. On all ten fixtures, and with the pair order reversed, the
example in `SKILL.md` ran unchanged under cuPhoton 0.2.2 and behaved as the
text describes: sign convention, adjacent competing bins for a fractional
delay, unresolved peak at the search boundary and for separated competitors,
insufficient coverage, and the trailing-sample report.

Two points a reader could trip on, neither a wrong statement:

- The trailing-sample line prints the unused sample range first and the
  count last, for example `(2048, 2748) unused trailing samples 700`.
- Independent noise prints `unresolved peak`, the same label as the periodic
  and boundary cases; the example has no separate "no correlation" outcome.
