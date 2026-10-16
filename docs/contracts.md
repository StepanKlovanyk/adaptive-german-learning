# Domain contracts and durable evidence

## Versions and identifiers

`delearn.domain.contracts` defines the eight core JSON record families. `schemas/*.schema.json` are Draft 2020-12 exports, not runtime state. Core records use schema version `1.0`, reject unknown properties recursively, and reject nonfinite numbers. Native Python inputs are strict; JSON boundaries are parsed with `model_validate_json`. String-valued mathematical sets are serialized sorted and deduplicated; presentation choices and validation stages retain their meaningful order. Frozen models are shallowly immutable, so storage revalidates serialized inputs rather than trusting an existing Python instance.

A unit ID is `lemma_id + "|" + form_id`. Lemma IDs are exactly `de:<POS>:<NFC-lemma>`; form IDs are lower-case, dot-separated morphological-slot codes ending in `.v1`, never sentence text. Coordinates are ordered by the slot family (for example `past.ind.2.pl.v1`, `perfect.aux.pres.1.sg.v1`, or `article.nom.sg.v1`); a source mapping must pin each slot to dictionary cells and any supported recall-prediction coordinates before serving it. The lexical host and lookup lemma differ for article and auxiliary slots. The seven skill IDs are `noun_gender`, `prep_case`, `perfekt_aux`, `partizip_ii`, `praeteritum_strong`, `praesens_form`, and `passive_aux`. Recognition and typing share a unit. Only `multiple_choice` and `type_form` exist; learning instructions and explanations belong in Ukrainian.

`ResourceManifest` and `RunManifest` are re-exported from `delearn.repro`, not reimplemented. Their existing provenance, parser-hash, environment-hash, and output-map conventions remain unchanged. A `SplitRef` names an experiment, partition, immutable manifest hash, seed, and policy version; it never invents a missing fitted-model or split hash. The existing recall-prediction registration remains authoritative and unchanged.

## Public versus private

`Exercise` is the only public exercise response. Its reachable schema consists of public display fields and `Choice`; it has no reference to `AnswerKey`, constraints, certificates, distractor tags, correct-choice IDs, or arbitrary metadata. Tests traverse references and enforce an exact property allowlist, including nested choices.

`AnswerKey` and `TaskBankItem` stay internal. `Store.public_exercise()` reconstructs only the public type. Public masking, item/key revisions, canonical key hash, and public template hash are checked together by `validate_pair()`. The contract digest excludes only its own `contract_sha256`. The template digest excludes presentation ID and expiry, but includes format, displayed text, and choices. Both use the existing canonical UTF-8 SHA-256 helpers.

Dictionary presence is not contextual licensing. Generation must call `validate_lexicon()` with a pinned cell map and a contextual licensing function. It checks expected cells, their lookup lemmas and known assessed morphology, and independently requires a license for every accepted surface. Storage verifies immutable revisions and hashes; it does not pretend to be a grammar validator.

## Strict interpretations

These choices make otherwise underspecified boundaries explicit:

- **One target unit before serving.** A slot may contain a multiword answer, but a ready item must have exactly one verified whole-slot target. Non-ready archival records may describe several units. Ready admission and SQL activation reject them before they can be served; invalid-item quarantine bypasses credit computation entirely.
- **Feature-level evidence is explicit.** `Violation` and `EvidenceAtom` include `assessed_feature_names`. An omitted violation feature is inferable only when its frozen constraint assesses exactly one feature. Otherwise failure credit is rejected. Atom identity is unique per unit, skill, and assessed feature. A unit atom and its skill projections are one attempt, not independent attempts. A knowledge projector must deduplicate lemma history by answer/lemma, morphology history by answer/expected tag, and skill mass by answer/skill; incidental features never gain credit.
- **Validation is pinned, not merely labelled pass.** Each `ValidationStage` carries item revision plus contract, dictionary-manifest, and public-template hashes. A ready item needs four ordered passing checks matching all those identities. A changed revision cannot inherit approval. Storage can deactivate a revision, but returning it to ready requires a newly validated immutable revision.
- **No global answer normalization.** Storage checks NFC and surrounding whitespace only; it never lowercases, repairs umlauts, or collapses internal spaces. More permissive variants require explicit licensed surfaces. Raw text remains unchanged, with a 256-code-point limit. `exact_key` correctness must actually match an accepted surface.
- **All payload content is significant.** The canonical answer payload digest includes presentation/item/revision, kind, raw text or choice, submitted UTC clock, and elapsed duration. It excludes only server-generated answer ID, idempotency key, and its own digest. A retry preserves those payload fields; it may allocate a new server answer ID, but gets the original answer/diagnosis/event. Reusing the key with different content raises `Conflict` (HTTP mapping: 409).
- **Expiry is checked at commit.** An answer must be submitted after presentation and committed before expiry. The scheduler decision pins the presentation's state revision; a configured model projector additionally checks its immutable predictor artifact. Superseded, pending, quarantined, or retired item revisions cannot earn new evidence.
- **Unknown costs do not become zero.** Reservations survive missing usage. `settle()` requires a known amount. If a soft provider limit overruns the estimate, actual spend is durably settled first, then `BudgetOverrun` is raised; an identical retry gives the same signal, and future reservations count the full actual spend. `release()` requires explicit confirmation that dispatch never occurred. Budget summation uses decimal representations of the contract's finite numeric amounts, and accrued spend plus unresolved reservations counts against the configured cap. Retries share a logical reservation covering their entire allowance; repairs use a new logical request and reservation.

## Transaction and replay contract

Use a local disk. `migrate(Path(...))` applies numbered, content-hashed SQL migrations, enables WAL, foreign keys, a 5-second busy timeout, and full synchronous writes. A same-process writer queue avoids a hundred simultaneous busy-handler contenders; separate processes still coordinate through SQLite. Correctness does not rely on that queue.

`Store.submit()` takes an already computed diagnosis, expected contract hash, model-policy version, and UTC recording clock. No network or analyzer work occurs in the transaction. Under `BEGIN IMMEDIATE` it checks the current item/resource/presentation identities and atomically inserts the raw answer, diagnosis, hash-chained event, checkpoint, and closed presentation status. Failure anywhere rolls back all of them. SQL independently enforces:

```sql
UNIQUE(presentation_id, accepted_submission) -- accepted_submission is constrained to 1
UNIQUE(idempotency_key)
CREATE UNIQUE INDEX one_scored_event_per_answer
  ON events(answer_id) WHERE kind = 'answer_scored';
CREATE UNIQUE INDEX one_feedback_event_per_answer
  ON events(answer_id) WHERE kind = 'feedback_received';
```

Answer, diagnosis, event, presentation origin, item revision, and checkpoint rows are append-only by SQL triggers. Every connection enables and checks recursive triggers. Independent BEFORE INSERT guards reject all existing primary and alternate unique identities, including `INSERT OR REPLACE` and `REPLACE` even when an external writer disables recursive triggers. The verifier probes both spellings on every immutable table with recursion on and off; native uniqueness probes temporarily remove the insert guard inside an always-rolled-back transaction to test the indexes separately. Event sequences are positive and unique; each event hashes all its fields except its own digest and includes the previous event digest. Voiding references a preceding scored event of the same answer, has a unique SQL reference, and forces replay rather than subtracting guessed model state.

UTC clocks are nonnegative integer milliseconds. Process durations persist elapsed milliseconds, never a monotonic timestamp. Correct retrieval sets exposure immediately. A wrong or unresolved answer does not assert receipt of feedback. Feedback acknowledgement adds no success/failure atoms and sets the verified target's exposure clock only once. Any new acknowledgement checks that its original item revision is still the current ready revision, under the same write transaction. Pending, quarantined, retired and superseded revisions cannot create new feedback evidence. An already committed acknowledgement may still replay its original result without new events or clock changes. Live `public_exercise()` uses the same availability check; internal item/answer getters remain archival. Replay does not erase valid historical evidence based on today's status: explicit void events govern historical corrections. Invalid items produce an empty evidence event, quarantine the item, and never gain exposure or pending-feedback evidence. Voiding removes both the affected outcome and its related feedback exposure when replaying; historical rows are retained.

The always-present `EvidenceCheckpoint` is a **model-independent evidence index**, not an HLR/PFA prediction. It records weighted unit outcomes, exposures, pending feedback, voided IDs, and event prefix. An incremental updater and a separate prefix replay must agree. It deliberately does not fabricate half-lives, fitted coefficients, or skill probabilities before a knowledge model is selected.

For learned state, pass a pure `ModelProjector` to `Store`. Its validated `ModelState` is inserted in the same transaction and must match the event prefix, parameter artifact, feature schema, and increasing state revision. A projector failure rolls back the answer. Once model checkpoints exist, advancing without a projector is refused. The knowledge module owns all model mathematics and its replay equivalence tests; storage owns atomicity and prefix identity. `put_record()` also supports immutable, artifact-identified model snapshots.

## Revision storage and activation

`put_item()` stores immutable revision bytes only. `activate_item(item_id, revision)` explicitly selects an existing revision. Archiving a late older revision never changes the active pointer; selecting an older revision is rejected. Re-selecting the same revision is idempotent and never restores a quarantined revision to ready. SQL guards independently prevent decreasing or erasing the active pointer, replacing its identity, or reapproving the same deactivated revision. SQL ready transitions also require a stored ready item with exactly one target unit. Numbered migrations upgrade existing databases without rewriting the initial migration or historical evidence.

Saved-diagnosis verification uses the same admission validator as submission: text is NFC/trimmed raw text, a choice resolves to its listed surface, and do-not-know has an empty surface. The diagnosis must describe that actual submission, and exact-key correctness must match an accepted answer.

## Portable text and cost boundary

`TextRequest` accepts a single text conversation, optional leading system/developer instructions, streaming flag, and explicitly negotiated sampling/output limits. Tools, images, audio, multiple output choices, and arbitrary fields are rejected. For an endpoint with no capability extension, send user text and omit optional controls (`exclude_none=True`); never silently discard an explicitly requested capability. No provider adapters, credentials, or account-bound authorization code belong here.

`LLMCallRecord` preserves every physical attempt, including incomplete or refused calls; `(logical_request_id, attempt_number)` is unique. Unknown usage remains null. Cached input cannot exceed total input; reasoning tokens are a subset of output, not extra output. Retries and replays reference their original attempts. Budget reservations are created transactionally before dispatch. The portable client remains responsible for capability negotiation, bounded dispatch, recording every attempt, and reconciliation; these storage contracts make no live-provider claims.

## Reproducing storage evidence

The CLI migration command creates an **immutable migration snapshot** at `runs/<id>/app.sqlite`, together with exported schemas, SQL inventory, and the existing run manifest. Use a new ID for another CLI execution. To migrate a mutable application database, use the library `migrate()` API; never mutate a sealed research snapshot.

`dlab verify storage --run <id>` first validates the saved manifest, schema bytes, SQL inventory, integrity and foreign keys. It writes a separate verification run containing two handcrafted probe databases: 100 simultaneous duplicate submissions, 100 feedback acknowledgements, direct duplicate SQL insertions, and a checkpoint-trigger failure proving full rollback and safe retry. It independently rehashes saved events and replays every saved checkpoint prefix. It never inserts learner evidence into the migration snapshot. Authored probe approvals are explicitly marked handcrafted, not passed off as live analyzer, grammar-checker, judge, or learning-model results.
