---
name: evaluation-results-analyzer
description: "Guide comprehensive model-evaluation analysis across aggregate and fine-grained scores, item-level predictions, training-data alignment, generation and reasoning failure patterns, contamination, infrastructure health, and uncertainty. Use after an evaluation finishes, when comparing a candidate with its direct parent or baseline, when deciding whether a gain is credible, or when an iterative training or data workflow needs evidence-backed diagnosis and a next-step hypothesis."
---

# Evaluation Results Analyzer

Analyze evaluation results as evidence, not as a score-copying exercise.
Determine what changed, where it changed, whether the result is trustworthy,
what likely caused it, and what the next experiment should test.

Keep the workflow benchmark-agnostic. Adapt the analysis depth, grouping,
statistical method, and output format to the available benchmark artifacts.
Do not submit evaluations, modify scorers, or change training/data recipes from
this skill.

## Collect the evidence

Locate and preserve:

- Candidate and direct-parent checkpoint identities.
- Aggregate scores and fine-grained task or slice scores.
- Raw predictions, references, grader/judge outputs, request payloads, and
  runtime logs when available.
- Benchmark version, task set, sample universe, prompt/template, inference
  settings, scorer/judge version, and other settings that affect comparison.
- The direct-parent training-data delta, including source/domain, intended
  capability, query and response lengths, reasoning representation, loss mask,
  and sequence-length filtering when available.
- Primary metric, protection metrics, target capability, and acceptance
  thresholds when they were defined before the experiment.

Do not modify raw evaluation artifacts. Store analysis separately from the raw
results. If no direct parent or baseline exists, perform an absolute audit and
state that relative and attribution conclusions are unavailable.

## Verify identity, completeness, and comparability

Before interpreting a delta:

- Confirm that the intended complete checkpoint was evaluated.
- Confirm the benchmark, task set, data split, sample limit, prompt/template,
  decoding, inference, parser, judge, and scoring settings.
- Reconcile expected, requested, predicted, parsed, judged, and scored samples.
- Find missing tasks, missing shards, duplicate samples, zero-sample results,
  partial evaluations, timeouts, parser failures, judge failures, and missing
  result files.
- Check that predictions were not accidentally reused from another checkpoint
  or evaluation configuration.
- Compare the candidate and parent protocols and identify any confound.

Separate model errors from infrastructure errors. A wrong valid prediction is
a model error; a timeout, missing response, parser failure, judge failure, or
result-saving failure is not automatically evidence of weak capability.

Classify the evidence as valid, partially valid, infrastructure-invalid, or
identity-ambiguous. Do not claim a model or data improvement when material
confounds remain.

## Analyze aggregate scores

Start with the benchmark's official overall metrics. Preserve their exact
definitions, including distinctions such as:

- Naive, macro, micro, weighted, or harmonic averages.
- Accuracy, exact match, pass rate, reward, or judge score.
- Coverage and valid-sample rate.

Compare candidate and parent values, absolute deltas, meaningful relative
deltas, and the number of contributing tasks or samples.

Do not silently change denominators, missing-task handling, averaging rules, or
metric definitions. Investigate discrepancies between official and
reconstructed scores.

## Analyze fine-grained scores

Break down results using every reliable dimension relevant to the benchmark:

- Task, subtask, dataset, subject, or discipline.
- Capability, difficulty, language, source, and modality.
- Answer format or answer contract.
- Prompt, context, output, and reasoning length.
- Any protected or low-tail capability.

Identify:

- The largest credible gains and regressions.
- Low-performing tasks and newly damaged protection tasks.
- Slices with missing data or insufficient evidence.
- Whether the aggregate change is dominated by one task or easy slice.
- Whether a higher average hides worse tail performance or harmonic mean.

Always pair slice deltas with sample counts and uncertainty. Do not overread
large percentage changes from tiny slices.

## Relate score changes to the training-data intervention

When the candidate differs from its parent because of added, removed, filtered,
or reformatted training data, analyze whether the observed benchmark changes
are consistent with that exact data delta. Start from the changed subset, not
the entire accumulated training corpus.

Build a comparable profile of the training delta and affected benchmark slices
using the dimensions supported by the artifacts:

- Subject matter, source domain, language, and document or conversation type.
- Intended capability, such as retrieval, multi-document synthesis,
  long-dialogue state tracking, structured-data reasoning, answer extraction,
  or instruction following.
- Query/context length, final-response length, total sequence length, number of
  turns or documents, and output-token budget.
- Reasoning mode and representation: no-think versus think, separate
  `reasoning_content` versus reasoning concatenated into `content`, typical
  reasoning length, termination markers, and which assistant turns receive
  loss.
- Answer contract, output style, and common trajectory patterns such as
  copying, exhaustive scanning, summarizing, recitation, or repeated text.

Distinguish domain overlap from capability alignment. Data and benchmark items
may share a topic while training different operations, or come from different
topics while exercising the same retrieval or reasoning mechanism. State both
relationships separately instead of treating a shared domain label as a causal
explanation.

Compare length distributions rather than only means or maxima. Use compatible
tokenizers when possible and report sample counts, bins or quantiles, and the
fraction of benchmark queries covered by the training-data range. Check query,
response, reasoning, and total-sequence lengths independently. Identify whether
the changed benchmark slice is interpolation, sparse-tail coverage, or genuine
length extrapolation relative to the training delta.

Do not infer that a relevant-looking dataset caused a score change merely from
semantic similarity. Strengthen attribution with aligned item-level changes,
slice-specific effects, dose or coverage relationships, direct-parent controls,
ablations, or replications. Record alternative explanations such as changed
sampling weights, sequence truncation, loss masks, checkpoint choice, or
inference settings.

## Diagnose output truncation and learned reasoning patterns

For generative evaluations, compare candidate and parent response health before
interpreting the score delta as a capability change:

- Count and report `finish_reason=length`, null or missing finish reasons,
  explicit context-limit failures, empty responses, and parser failures with
  the same denominator for both models.
- Compare generated-token distributions, including median, upper quantiles,
  maximum, and the share reaching the configured output limit. Separate
  reasoning tokens from final-answer tokens when the artifacts permit it.
- Determine whether low scores are concentrated among truncated responses and
  report the score distribution for truncated versus normally terminated
  items. Do not assume every truncated item scores zero or every null finish
  reason is a model-length failure; inspect judge records and runtime evidence.
- Inspect representative newly truncated, newly recovered, and persistently
  truncated items. Characterize what the long output is doing: useful search,
  repeated scanning, copying context, drafting multiple answers, looping on a
  phrase or poem, failing to close a think section, or continuing after the
  answer is already available.

When training data is accessible, test whether the behavior resembles its
reasoning patterns. Measure how often the changed subset contains unusually
long reasoning, reasoning concatenated into the supervised `content`, missing
or untrained think terminators, repeated spans, responses clipped by the
training sequence limit, or historical assistant turns unintentionally trained
through missing loss masks. Check whether these patterns are concentrated in
the same domain, capability, and length slices as the evaluation regressions.

Treat this as a mechanism audit, not automatic proof of causality. A matching
pattern supports a hypothesis; a clean ablation that removes only the suspected
pattern and reproduces the behavioral change provides stronger evidence.

## Jointly audit scores, predictions, and uncertainty

Do not stop at metric tables. Inspect item-level predictions and available
judge evidence to answer:

- Which items are truly wrong?
- Which are unanswered, unparsed, unjudged, or only partially correct?
- Where do errors concentrate by task, subject, difficulty, or answer
  contract?
- Which parent errors were fixed, and which parent successes regressed?
- Are improvements supported by item-level behavior or only by an aggregate?
- Could a small delta plausibly fall within evaluation noise?

Align candidate and parent by stable item identity when possible. Inspect
representative fixed, regressed, unchanged-wrong, partially scored, and missing
cases. Never infer a cause from scores alone.

For a narrow task, prefer aligned item-level comparison and an appropriate
paired uncertainty analysis, such as paired bootstrap. For a broad benchmark,
at minimum retain the direct parent, use a unified evaluation protocol, inspect
task-level deltas, and reproduce small or unstable effects when necessary.
Choose a statistical method appropriate to the benchmark rather than forcing
all benchmarks into one schema.

Do not call a small positive delta a proven improvement when the evidence is
compatible with noise.

## Audit prediction health

Check whether predictions show:

- Excessive reasoning and final-answer truncation.
- Repetition, loops, fixed prefixes, or template collapse.
- Think/reasoning leakage or malformed reasoning tags.
- Empty answers, refusal drift, language drift, or encoding damage.
- Parser incompatibility or final-answer extraction failures.
- Hallucinated evidence, contradictions, or instruction violations.

Apply relevant domain checks rather than a fixed checklist. Examples include:

- Invalid SMILES or chemically invalid outputs.
- DNA false positives or false negatives, orientation mistakes, or invalid
  sequences.
- Code syntax, compilation, runtime, timeout, unit-test, or I/O failures.
- Structured-output and answer-contract violations.

Report how often each pattern occurs, where it occurs, representative examples,
and whether it is new, fixed, or unchanged relative to the parent.

## Triage VLM and video results

For visual or video benchmarks, distinguish model-content failures from:

- Missing, corrupt, inaccessible, or incorrectly associated media.
- Incorrect preprocessing, frame sampling, resize, or modality encoding.
- Inference rejection, timeout, context overflow, or service failure.
- Parser or judge failure.
- Result persistence or harvesting failure.

Inspect representative requests, media references, responses, judge records,
and saved outputs before attributing the failure to visual understanding.

## Audit contamination

When training data is available, check whether evaluation items overlap with
training candidates through:

- Exact normalized matches.
- Shared stable IDs, source IDs, hashes, or benchmark metadata.
- Near duplicates after superficial normalization.
- Semantic duplicates or paraphrases followed by manual or programmatic
  verification.
- Reference-answer or benchmark-label leakage.

Report methods, thresholds, candidate matches, verified examples, and
limitations. Semantic similarity alone is not proof of contamination. If the
training data is unavailable, state that contamination could not be audited;
do not claim it is absent.

## Form an evidence-backed conclusion

Classify the result as one of:

- `credible_improvement`
- `mixed`
- `no_clear_change`
- `credible_regression`
- `inconclusive`
- `infrastructure_failure`

Distinguish clearly between:

- Observed facts.
- Inferences supported by multiple artifacts.
- Plausible hypotheses requiring another experiment.
- Unknowns caused by missing evidence.

Explain whether the result meets the primary target and protects required
capabilities. Recommend the smallest next experiment that resolves the main
uncertainty or tests the most strongly supported weakness. Do not prescribe a
broad recipe change from one aggregate score.

## Write the analysis

Save a durable analysis report and any supporting tables or item-level
artifacts needed to reproduce the conclusions. Adapt filenames and formats to
the surrounding experiment layout.

The report must include:

1. Candidate, parent, and evaluation-protocol identity.
2. Completeness, comparability, and infrastructure verdict.
3. Aggregate metric comparison.
4. Fine-grained task and slice comparison.
5. Alignment between the direct-parent training-data delta and benchmark
   domains, capabilities, lengths, and answer contracts when training data is
   available.
6. Item-level error, finish-reason, truncation, and prediction-health analysis.
7. Evidence for or against a training-data reasoning-pattern mechanism.
8. Domain-specific or multimodal findings when applicable.
9. Contamination coverage and findings.
10. Uncertainty assessment and its limitations.
11. Final classification, supporting evidence, unknowns, and next hypothesis.

An analysis is incomplete if it only reproduces benchmark totals or provides a
qualitative narrative without supporting result artifacts.
