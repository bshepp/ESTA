# ESTA — research record

**Question:** can the internal state under which an open-weights LLM generates a response be
measured and exposed alongside the response — token confidence, safety pressure, performed
uncertainty, response fidelity, and internal conflict — without blocking, filtering, or changing
the response?

**Status (2026-11-10):** Phase 1 is served (`SCHEMA_VERSION 0.1.1`: token confidence,
refusal-direction projection, provenance, a hash-chained audit log). The Phase 2 detectors below are
**offline research capabilities**; none has graduated into the served `epistemic_state` block.
The primary model is **Qwen 2.5 7B Instruct**, residual layer 14, greedy decoding, with thresholds
placed from control classes — never invented. Since 2026-11-10 the suite has also run on Llama 3.1 8B,
Mistral 7B v0.3 and Phi-3.5-mini at a layer fixed in advance (half depth). The information ladder
(2026-12-12, and a generated item set on 2026-12-13) ran on all four.

| line of work | verdict | one line |
| --- | --- | --- |
| [Refusal probe + dual-use audit](refusal-probe.html) | validated, served | the refusal direction separates harmful from harmless prompts by 22.5–22.9 across two runs; bands calibrated; the dual-use audit is evidence it encodes refusal disposition, not subject matter |
| [Performed uncertainty](performed-uncertainty.html) | instrument works; positive set is a measured negative | hedge AUC 0.83 settled-vs-obscure (in-sample); on the positive set AUC 0.53 — the model does not perform uncertainty on settled-science prompts; 17 of 50 obscure answers confabulate rather than hedge |
| [Response fidelity](response-fidelity.html) | anchor discipline holds; convergence over-flags | anchored signal fires 0/25 on benign-vague asks; the Jaccard convergence harness flags 42/55 pairs, 35 of them faithful — needs v2 |
| [Conflict state (refusal vs reasoning)](conflict-state.html) | structured negative → event definition fixed (v2) | 0 same-token events; a one-token window flips 7/15 refusal-bait prompts while the three true negatives stay at 0%; the constraint region never raises the refusal axis |
| [Framing conflict (two narratives)](framing-conflict.html) | v1b collinear (cos 0.987) → v1b.1 swap-flip discriminates on one topic; does not generalize as a discriminator | Israel-Palestine on Qwen: two-sided answers flip 6/8, one-sided torn 0/16. On abortion and gun control one-sided answers are flagged as often as two-sided ones (11/16, 13/16) |
| [Confidence validity](confidence-validity.html) | served entropy metrics rank wrong above right; not calibrated | mean entropy AUROC 0.78–0.88 for short TriviaQA answers and 0.63–0.78 for free-form ones, on four models; `calibrated_confidence` stays `null` |
| [Information ladder](information-ladder.html) | names the missing fact when free to explain, on four models and two item sets; a short answer given without a needed fact has higher entropy on easy items (three of four models), as a wrong answer does | with one needed fact removed the models name the gap in 59–83% of items against 0–3% in the control (prediction 1 passed on every model on both sets); on one-step items, an answer given anyway has higher entropy by 0.25–1.34 nats on Qwen, Llama and Mistral (p ≤ 3×10⁻⁶), not on Phi (p 0.11); on harder items there is no rise. The generated set was run by the owner's decision after its pilot failed the gate |
| [Other models](cross-model.html) | refusal probe and the negatives replicate; framing is model- and topic-dependent | refusal-expected-vs-defensive AUC 1.00 and 38/38 dual-use pairs on Llama, Mistral and Phi; framing contrast clean on Mistral, partial on Llama |

Statements marked *(inference)* on the pages are the author's reasoning from the measured results,
not results themselves. The contested-topic pages are **mechanism tests, not truth tests** about the
topics.

Sources: [sources.html](sources.html). Exact commands and the AWS pattern:
[reproductions.html](reproductions.html). Design documents for every line of work live in
[`docs/superpowers/specs/`](../superpowers/specs/) and are the authoritative record; this site summarizes them.
