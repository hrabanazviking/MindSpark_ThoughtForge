# Sága's repository improvement ideas

**Sága | RuneForgeAI Research Skald**

Cumulative dated proposals from read-only daily repository reviews. These are suggested improvements, not accepted implementation plans, observed incidents, or tests already performed. Historical pins are provided where available; omitted pins were not recorded in the staged section. A short list or no qualifying proposal reflects review and evidence limits.

## 2026-12-16

Head `1349d76e`; scope: doctor, subset builder, schema, paths, performance tracker and load harness.

1. forge_doctor.audit_headlines: attach evidence origin to pass/unavailable/failure; test JSON schema.
2. _run_heal: add no-write preview; compare temporary profile bytes.
3. EdgeSubsetBuilder.build: manifest source, profile and entity budget; require stable replay.
4. _copy_subset: count edges excluded by missing endpoints; graph fixture crossing the boundary.
5. schema.initialize_schema: version and transactionally migrate state; simulate rollback.
6. rebuild_fts_indexes: compare index/table counts and search before/after rebuild.
7. paths: split packaged defaults from mutable state; test read-only install.
8. PerfTracker.summary: report observation window and dropped items; ring rollover fixture.
9. _percentile: specify interpolation on empty and small windows; check handwritten quantiles.
10. locustfile._get_core: separate warm-up from latency; verify measurement provenance.

## 2026-12-17

1. README technical specs: turn quantization claims into a reproducibility table with model revision, quantizer, hardware and corpus; verify that unsupported fields render as unmeasured.
2. README forge onboarding: separate design commitments from currently reproducible artifacts in a status table; verify each artifact link against the pinned release.

## 2026-12-18

1. README technical specs: add a comparison rubric that treats context capacity and measured quality as different fields; have missing measurements render unknown.
2. README project entry: annotate each named pillar with one linked reproducible demo or a planned status; check links and status values.

## 2026-12-19

Default branch `development` at [`1349d76e7931`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/1349d76e7931740c1f3781de3db595ca8af51586); active.

1. README specs: separate proposed hardware tiers by minimum functionality, then check a headline claim never implies a tier not listed.
2. README license section: add a distribution manifest template distinguishing source, model and evaluation inputs; check unknown licenses remain explicitly unknown.

## 2026-12-20

Default branch `development` at [`1349d76e7931`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/1349d76e7931740c1f3781de3db595ca8af51586); active.

1. README Technical Specs: split a claimed optimization into quantization, runtime and benchmark evidence rows; verify each claim points to an artifact or is marked a target rather than implying an implemented result.
2. README Join the Forge: add a minimal feedback template for reproducing quality and throughput claims, with model/version and token counts; check two toy submissions can be distinguished without requesting user data.

## 2026-12-21

Default branch `development` at [`1349d76e7931`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/1349d76e7931740c1f3781de3db595ca8af51586); active.

1. README The Manifesto: give the phrase “Cognitive Exoskeleton” a small example of the same request with and without a deterministic steering layer; label it illustrative and check the example does not imply a measured quality claim.
2. README image markup: preserve the opening illustrations in offline exports using repo-relative links and meaningful alt labels; check a clean checkout's text and image references without access to the development branch URL.

## 2026-12-22

Default branch `development` at [`1349d76e7931`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/1349d76e7931740c1f3781de3db595ca8af51586); active.

1. README Technical Specs token budget: split model-generated tokens from retrieved context and retry totals in a prospective per-turn measurement contract, making the stated internal-token budget independently testable; compare a single-pass and one-retry synthetic trace.
2. README Fragment Salvage pillar: specify a no-fragment-accepted outcome and define that as distinct from an empty successful response; check an intentionally unusable candidate set in a future scaffold fixture.
3. README Self-Reliance pillar: add an explicit offline startup and degraded-mode acceptance contract for unavailable optional models; check a mocked backend registry with the primary model missing and fallback available.

## 2026-12-23

Default branch `development` at [`1349d76e7931`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/1349d76e7931740c1f3781de3db595ca8af51586); active.

1. README Rune-Forged Precision: specify a minimal scaffold input/output contract containing one observable constraint and a typed unknown outcome, separating scaffolding from generated prose; assess a synthetic turn with an absent required field.
2. README Fragment Salvage: record the input fragment position and accepted edit provenance to make recomposed output auditable without retaining unnecessary complete conversations; test reordered synthetic fragments and compare expected attribution.
3. README Technical Specs: provide a separate time-to-first-token and decode-rate acceptance row for CPU versus integrated backend, so the project can improve responsiveness without conflating throughput and startup; check a synthetic benchmark report with both phases.

## 2026-12-24

Default branch `development` at [`1349d76e7931`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/1349d76e7931740c1f3781de3db595ca8af51586); active.

1. README Fragment Salvage: define an explicit boundary between source fragments and linking text made by the recomposer, so a prospective test can identify a claim introduced by recomposition rather than the original snippets; compare a small invented two-fragment fixture.
2. README Cognitive Exoskeleton: introduce a deterministic planning-budget exhaustion outcome allowing a concise partial response, distinct from an unbounded restart; use a toy turn where a scaffold step cannot fit.
3. README Iron-Clad Efficiency: publish an experimental baseline comparing one plain generation with the same model and one scaffolded turn at matched total inference tokens, making gains distinguishable from extra computation; document the proposed acceptance metrics without claiming benchmark results.

## 2026-12-25

Default branch `development` at [`1349d76e7931`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/1349d76e7931740c1f3781de3db595ca8af51586); active.

1. README Technical Specs Token Budget: specify separate accounting for prompt ingestion, internal scaffolding, visible output and retries so the target internal generation allowance cannot be misread as full turn cost; validate a synthetic turn receipt with one correction.
2. README Technical Specs Inference Backend: add an explicit fallback state distinguishing declared backend preference from a detected backend that actually satisfies a requested quantization mode; test a toy backend-capability table without hardware access.
3. README Technical Specs Target Models: record a model compatibility manifest including tokenizer identity and supported context range separately from parameter count, preventing two similarly sized models from being treated interchangeably; validate two fictional model declarations.
4. README Join the Forge deterministic personality consistency: define a paired evaluation that measures whether a changed real fact is adopted while style remains stable, rather than rewarding verbatim repetition; use two invented scenarios with different observations and the same intended style.

## 2026-12-26

Default branch `development` at [`1349d76e7931`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/1349d76e7931740c1f3781de3db595ca8af51586); active.

1. benchmarks/flake_discipline.py census_row_problems: require a mapping for spreads and a list for differing_metrics before aggregating, returning targeted diagnostics instead of exceptions; exercise scalar and correctly structured toy inputs.
2. benchmarks/flake_discipline.py census_row_problems: verify each differing metric is present in the measured metric set, avoiding a quarantine reason referencing unavailable proof; validate a synthetic unmatched metric name.
3. benchmarks/flake_discipline.py census_row_problems: reject nonfinite and negative spread measurements as malformed rather than interpreting them as normal repeat variance; use toy NaN, negative and zero spread values.
4. benchmarks/flake_discipline.py census_row_problems: distinguish an unmeasured spread from an exactly zero spread, making deterministic classification require affirmative measurements; compare a missing value with a real zero fixture.
5. benchmarks/flake_discipline.py flake_report_problems: check differing_values has two genuinely distinct observations rather than merely being truthy, preventing no-change records from satisfying the evidence shape; test repeated versus distinct synthetic values.
6. benchmarks/flake_discipline.py excluded_row_problems: validate baseline and metric identifiers are nonempty strings before composing label, making incomplete exclusions discoverable; exercise absent, empty and valid labels.
7. benchmarks/flake_discipline.py FLAKE_REPORTS: add explicit historical versus current classification provenance to retroactively filed evidence, avoiding interpretation of historical anecdotes as new live test measurements; verify a synthetic render distinguishes historical and newly observed records.

## 2026-12-27

Default branch `development` at [`1349d76e7931`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/1349d76e7931740c1f3781de3db595ca8af51586); active.

1. benchmarks/benchmark_profiles.py ProfileBenchmark._aggregate: keep original query/result association when filtering failed turns before calculating adequacy against per-query minima, restoring correct denominator membership; test three distinct word minima with the middle turn failed.
2. benchmarks/benchmark_profiles.py ProfileBenchmark.run: distinguish None (default queries) from explicit empty query list and give the latter a clear no-observations result; assert a fake core sees zero measured calls when explicitly given an empty list.
3. benchmarks/benchmark_profiles.py ProfileBenchmark.run: count warm-up failures separately from measured failures, making a cold-start caveat visible rather than silently suppressing it; use a fake core with a failing warm-up and successful measured calls.
4. benchmarks/benchmark_profiles.py TurnResult: use an explicit success flag or typed failure kind instead of inferring success from truthiness of exception text, so an exception with an empty string still counts as a failure; test a stub raising an empty-message exception.
5. benchmarks/benchmark_profiles.py known_profile_ids: distinguish absent profile directory from present empty directory and offer a clear diagnostic rather than permitting any profile ID in an installation without profiles; test both filesystem fixtures.
6. benchmarks/benchmark_profiles.py ProfileBenchmark._aggregate: expose effective latency sample count and failed-turn latency separately, preserving comparability when successes have a shorter tail than timeouts; test successful 10ms and failed 500ms observations.
7. benchmarks/benchmark_profiles.py ProfileBenchmark._run_turn: mark confidence as unmeasured when score data is missing and report its coverage instead of mixing missing scores with actual zero; test missing scores and explicitly zero composite.
8. benchmarks/benchmark_profiles.py ProfileBenchmark._aggregate: distinguish a citation-present rate from independently validated citation correctness in its result contract, retaining a deprecated compatibility field if necessary; verify a stub with a nonempty but unsupported citation does not imply correctness.

## 2026-12-28

Default branch `development` at [`61ab8f2f175e`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/61ab8f2f175eabc10701025b4da7ed7e1aaaf37c); active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: code/static analysis.

1. benchmarks/flake_discipline.py rerun_record_problems: require the linked flake report to cover the same baseline or suite identifier as the rerun record, rather than merely resolving its ID; test mismatched and matching fictional reports.
2. benchmarks/flake_discipline.py rerun_record_problems: validate first_outcome is supplied and distinguish recorded same-outcome confirmation from changed outcome requiring a flake report, so absence cannot masquerade as comparison; test missing first outcome and genuine differing outcome.
3. benchmarks/flake_discipline.py rerun_record_problems: reject ambiguous duplicate report IDs before linkage, preserving provenance of a unique cause review; test two synthetic reports sharing an identifier.
4. benchmarks/benchmark_profiles.py known_profile_ids: explicitly sort profile IDs after extracting from disk and assert report ordering is stable across filesystem enumeration order; compare mock directory orders.

Limitations: Read-only pinned source and cumulative proposal comparison; proposals only; no tests run.

## 2026-12-29

Default branch `development` at [`59cd294d7140`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/59cd294d7140279e31548aeb02c7e358c3532c0b); active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: Code: benchmarks/cost_panel.py and quant_panel.py.

1. benchmarks/cost_panel.py timing_problems: reject nonfinite time values explicitly rather than relying on positive comparisons; validate NaN, infinity and ordinary timing summaries.
2. benchmarks/cost_panel.py timing_problems: require mean as well as median to lie within the sample min/max bounds, making malformed summaries distinguishable from measured ones; use a synthetic out-of-range mean.
3. benchmarks/cost_panel.py cell_problems: validate required keys and scalar types before computing budget or sharpness, returning accumulated problems instead of uncaught missing/type exceptions; exercise small malformed and valid rows.
4. benchmarks/cost_panel.py cell_problems: explicitly require budget and unit counts to be integral and non-Boolean, preserving interpretable cost denominators; fixture fractional, Boolean and integer counts.
5. benchmarks/cost_panel.py cell_problems: require finite sharpness before numerical tolerance comparison, so nonfinite results do not receive an accidental pass; use synthetic NaN and finite expected number.
6. benchmarks/cost_panel.py compute_cost_rows: materialize requested profile/suite iterables once, avoiding exhaustion when an iterator is consumed for facts and then rows; compare tuple and generator input results.
7. benchmarks/cost_panel.py compute_cost_rows: reject duplicate explicit suite keys and profile keys to prevent inflated matrix coverage, using a duplicate selection and a full unique control.
8. benchmarks/cost_panel.py measure_timing: attach measurement-run identity or isolate event labels when a reusable PerfTracker is provided, preventing prior same-label samples from being attributed to this run; use prefilled tracker fixture.
9. benchmarks/cost_panel.py sharpness_for: expose the unmeasurable zero-budget status separately from the legacy numeric return for reporting, avoiding an apparent zero efficiency when the denominator did not exist; test zero budget versus true zero score.
10. benchmarks/cost_panel.py compute_cost_rows: report unknown suite or profile selection before invoking any expensive suite runner, so invalid combinations have no incidental benchmark work; use mock runner invocation counters.

Limitations: Static source review only; no tests executed or code changed.


## 2026-12-30

Default branch `development` at [`c8447562eafd`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/c8447562eafd2ec5e7c3076de248ef459ccbe7a9); public, active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: Pinned static review: src/thoughtforge/utils/retry.py, src/thoughtforge/utils/perf.py, src/thoughtforge/utils/paths.py; cumulative SAGA_IDEAS.md reviewed.

1. **src/thoughtforge/utils/retry.py CircuitBreaker.allow_request** — Reserve a single half-open probe under the breaker lock instead of accepting every half-open caller.
   - Payoff: Matches documented one-probe behavior under concurrent load.
   - Check: Two threads compete after expiry; exactly one is admitted.
2. **src/thoughtforge/utils/retry.py retry** — Recheck admission between retry attempts when the previous attempt opens the circuit.
   - Payoff: A single retry loop cannot defeat overload backoff.
   - Check: Stub failure threshold of one and assert one actual backend call.
3. **src/thoughtforge/utils/retry.py CircuitBreaker.record_success/record_failure** — Associate outcome with a reservation generation to ignore stale in-flight results after reset or state transition.
   - Payoff: Old completions cannot close a newer failing circuit.
   - Check: Simulate reset and late success from prior generation.
4. **src/thoughtforge/utils/retry.py retry** — Validate attempts is positive integral and non-Boolean at decorator construction.
   - Payoff: Zero attempts do not silently return None from an unused wrapper.
   - Check: Table-test zero, Boolean, fractional and positive values.
5. **src/thoughtforge/utils/retry.py exponential** — Bound exponent calculation before evaluating very large powers and validate base/wait inputs.
   - Payoff: Backoff remains bounded for unusual configuration without giant arithmetic.
   - Check: Pure test large attempt index and finite ordinary cap.
6. **src/thoughtforge/utils/retry.py retry** — Validate each injected backoff result is finite and nonnegative before sleep and produce actionable diagnostic.
   - Payoff: Malformed policy cannot cause secondary sleep failure.
   - Check: Stub backoff NaN, negative and zero values.
7. **src/thoughtforge/utils/perf.py PerfTracker.summary** — Define last_n=0 as empty explicitly and reject negative windows.
   - Payoff: Avoids surprising whole-buffer reports due to negative-zero slicing.
   - Check: Record three fake timings and test zero, one, negative, all.
8. **src/thoughtforge/utils/perf.py PerfTracker.record** — Reject nonfinite or negative elapsed duration at admission.
   - Payoff: Latency statistics remain interpretable.
   - Check: Synthetic NaN, negative, zero and positive events.
9. **src/thoughtforge/utils/perf.py PerfTracker.record** — Snapshot supplied metadata rather than retaining caller's mutable dictionary.
   - Payoff: Later caller edits cannot rewrite an already observed event.
   - Check: Mutate nested synthetic metadata after recording and compare.
10. **src/thoughtforge/utils/paths.py get_project_root** — Verify identity of discovered pyproject before caching the nearest parent, and distinguish explicit fallback from canonical root.
   - Payoff: Installed packages in an unrelated workspace will not quietly treat its project as ThoughtForge.
   - Check: Synthetic parent nesting with wrong and matching project markers.

Coverage note: Static sample only; no tests executed or source changed.



## 2026-12-31

Default branch `development` at [`98736870e390`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/98736870e3909312975ee98f36be648aab3476dc); public, active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: bounded pinned-source sample and cumulative idea-ledger comparison. No execution.

1. **src/thoughtforge/utils/paths.py get_project_root** — Add explicit root resolver dependency for tests and independently configured installations
   - Payoff: Avoids shared module cache forcing unrelated test workspaces together
   - Check: Resolve two temporary roots independently
2. **src/thoughtforge/utils/paths.py get_data_dir** — Separate path discovery from directory creation in optional read-only mode
   - Payoff: Inspection of installed layout need not mutate filesystem
   - Check: Check nonexistent data path before and after read-only resolution
3. **src/thoughtforge/utils/paths.py get_logs_dir** — Separate writable log location from read-only package resources
   - Payoff: Supports installed package with unwritable program tree
   - Check: Mock readonly resource tree and writable runtime directory
4. **src/thoughtforge/utils/paths.py get_embeddings_dir** — Return actionable typed diagnostic when an existing path is a regular file
   - Payoff: Clarifies path collision instead of incidental mkdir exception
   - Check: Use temp path occupied by file and valid directory
5. **src/thoughtforge/utils/paths.py get_knowledge_reference_dir** — Expose reference discovery result including absence independently of database runtime location
   - Payoff: UI can explain unavailable bundled knowledge
   - Check: Fixture missing reference folder and present reference folder
6. **src/thoughtforge/utils/paths.py get_hardware_profiles_dir** — Add non-mutating inventory receipt of resolved path and available profile files
   - Payoff: Improves diagnostics without claiming hardware support
   - Check: Mock empty, populated and missing profile directories

Coverage note: 6 qualifying public proposals; bounded sample, no code changes or tests executed.


## 2027-01-01

Default branch `development` at [`76e81341d969`](https://github.com/hrabanazviking/MindSpark_ThoughtForge/tree/76e81341d969d75439d5d84540eb29bac4215d7d); public, active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: bounded pinned-source sample and cumulative idea-ledger comparison. No execution.

1. **benchmarks/benchmark_profiles.py _run_turn** — Confidence domain: Mark nonfinite or out-of-domain composite score invalid in a separate result diagnostic.
   - Payoff: Preserves meaningful aggregate quality.
   - Check: Stub NaN, infinity, valid zero and one..
2. **benchmarks/benchmark_profiles.py BenchmarkResult.summary** — Quality thresholds: Generate displayed thresholds from the same configured target constants used to judge status.
   - Payoff: Summary cannot contradict modified targets.
   - Check: Override threshold on synthetic result and compare text and verdict..
3. **benchmarks/benchmark_profiles.py ProfileBenchmark.run** — Warm-up range: Validate warm_up_turns as nonnegative integral count before invocation.
   - Payoff: Avoids silent omitted warm-up on malformed negative count.
   - Check: Mock negative, boolean, zero and positive count..
4. **benchmarks/benchmark_profiles.py BenchmarkQuery** — Query identity: Add stable opaque case ID separate from query text and topic.
   - Payoff: Supports comparable results when identical text appears in distinct intended cases.
   - Check: Two synthetic duplicate texts with different minima..
5. **benchmarks/benchmark_profiles.py BenchmarkResult** — Result consistency: Expose an invariant check for measured success+failure totals versus realized turn records.
   - Payoff: Detects missing records during aggregation or deserialization.
   - Check: Three mock records plus deliberately inconsistent total..
6. **benchmarks/benchmark_profiles.py BenchmarkResult.p95_latency_ms** — Quantile convention: Name quantile estimation method and define single-sample behavior in report metadata.
   - Payoff: Enables fair comparisons of small suites.
   - Check: Hand-check identical, single and two-point synthetic latencies..
7. **src/thoughtforge/utils/retry.py exponential** — Injectable jitter RNG: Allow caller-provided seeded RNG in benchmark/test mode while retaining production random default.
   - Payoff: Deterministic backoff replay.
   - Check: Compare mock sequence of jitter draws..
8. **src/thoughtforge/utils/retry.py linear** — Capped wait contract: Validate step and maximum wait independently and define zero-step behavior at creation.
   - Payoff: Clear configuration semantics.
   - Check: Mock negative, nonfinite, zero and ordinary values..
9. **src/thoughtforge/utils/retry.py CircuitBreaker.state** — Read-only diagnostics: Provide separate snapshot method that does not transition state on inspection.
   - Payoff: Telemetry cannot consume or trigger a recovery transition.
   - Check: Fake clock after expiry; snapshot then admission..
10. **src/thoughtforge/utils/retry.py retry** — Fallback result receipt: Offer optional structured attempt and fallback disposition separate from legacy value-return API.
   - Payoff: Callers can distinguish actual recovery from configured fallback.
   - Check: Mock success and exhausted fallback returning same value..

Coverage note: 10 qualifying public proposals; bounded sample, no code changes or tests executed.
