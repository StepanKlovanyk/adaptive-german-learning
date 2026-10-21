# Dictionary-bound answer diagnosis

The authoritative checker performs no analyzer, LLM, or network call. It handles a
known slot, not unrestricted German writing. Imported dictionary observations are
**partial**, not evidence that an unlisted string is impossible. Handcrafted
regression fixtures are not an independent accuracy benchmark or a precision
certification for deployment.

## Answer acceptance and feature diagnosis

The application keeps answer acceptance separate from `diagnose_text`. The
diagnosis algorithm, coverage requirements and evaluation outputs are unchanged.
An exact or positively licensed correct diagnosis is accepted. Otherwise a
nonempty answer that matches no licensed spelling is **not accepted**, even if
feature diagnosis abstains. This records one lexical failure. A skill failure
still requires a certified violated skill; unknown features stay unknown.

Two spelling exceptions count as correct, with “Правильне написання: …”:
transliterating a licensed spelling with `ä→ae`, `ö→oe`, `ü→ue`, `Ä→Ae`, `Ö→Oe`,
`Ü→Ue`, `ß→ss`; or changing only letter case on a non-noun without a conflicting
case-sensitive reading in the resource. Comparison is from the licensed spelling
to the input only: `dass` does not license `daß`. Case comparison uses `lower`,
never `casefold`. The exceptions are checked separately, without combining them
or correcting typos.
For `mann` instead of `Mann`, acceptance fails with “Іменники пишуться з великої
літери”; only the lexical channel fails. The target is the form in the gap, so
`DIE` for an article `die` remains a harmless case change even when its lexical
host is a noun. Empty, invalid and explicit don't-know answers keep their existing
handling. Certified incorrect diagnoses keep their existing feature credit.

`accept_answer` returns a separate `AnswerAcceptance`, saved on `LearnerAnswer`.
It does not rewrite the `Diagnosis`. Accepted spelling exceptions give the
knowledge model correct-answer credit while the feature display retains the
original diagnosis. Old answers without acceptance metadata retain their
original credit on replay; no migration rewrites their outcomes.

Observed zero false-incorrect results concern **feature diagnosis** on the
evaluated panels. They do not certify answer acceptance: a valid form missing
from the key's positively licensed variants can be marked not accepted. A
partial dictionary cannot eliminate that answer-level risk.

## Interfaces

```python
from delearn.diagnosis import (
    FrozenLexicon, SlotLicense, EnumerationCertificate, build_key,
    diagnose, diagnose_text, validate_key, approved_rules,
)
from delearn.diagnosis.distractors import build_choices, attach_choices
from delearn.diagnosis.sqlite_lexicon import load_lexicon
```

- `FrozenLexicon(cells, manifest_sha256, licenses=(), enumeration=())` takes pinned
  domain `FormCell` records. It copies nested inputs and returns copies. The caller
  must authenticate the resource manifest before constructing this boundary.
- `load_lexicon(database, lemma_ids, manifest_sha256, licenses=..., enumeration=...)`
  reads the raw local SQLite paradigm store **read-only**. Authenticate that store
  against its resource-build record before loading it. Source line/form IDs,
  attribution, release and artifact hashes survive conversion. Multi-valued raw
  morphology stays unknown instead of producing a Cartesian product. Auxiliary
  identity comes from its lookup lemma, not from the lexical host verb.
- `lexicon.lookup(surface, lemma_ids, construction)` returns `SurfaceLookup(cells,
  enumeration_status, coverage_certificate_sha256, resource_manifest_sha256)`.
  An `EnumerationCertificate` must cover the entire exact competitor scope and
  hash its full cell inventory. Filling in a cell's features never establishes
  enumeration completeness. An unreviewed Kaikki import cannot certify negative
  dictionary conclusions or multiple-choice distractors.
- `SlotLicense` records one jointly sourced expected construction tuple, lexical
  host, lookup competitors, SHA-256 of the exact masked context, and optional
  grammatical alternative cell IDs. A license cannot silently move to a sentence
  with different arguments or semantics. Grammatical alternatives must preserve
  fixed, unassessed context features; a sourced compatible reading suffices even
  when its surface also has other syncretic readings. Its ID
  is the constraint's auxiliary/government license, or otherwise its constraint
  ID. All known tuple fields bind every accepted variant. Auxiliary alternatives
  differing on the assessed auxiliary must be excluded, not combined fieldwise.
- `build_key(...)` takes a public sentence with one `{gap}`, approved constraints,
  a host `UnitRef`, accepted cell IDs, canonical cell ID and pinned lexicon. It
  builds surfaces from cells, hashes the key, and validates **every** accepted
  cell and surface. It never asks a model to invent an answer key.
- `diagnose_text(key, raw, lexicon, answer_id=..., rules=None)` is the pure slot
  interface for generation and evaluation adapters. It returns a domain
  `Diagnosis`. Invalid resource/key artifacts raise `ValueError`, not a learner
  failure. `rules=None` builds the deliberately narrow approved rule inventory;
  an explicit `RuleBook()` disables that path.
- `diagnose(key, learner_answer, lexicon, exercise=None, rules=None,
  certificates=None)` is the backend interface. Choice answers require the public
  exercise and a mapping from choice IDs to `DistractorCertificate`. It checks
  revision, supplied presentation identity, public mask/host, expiry, format,
  normalized choice collisions and the selected certificate. Durable lifecycle,
  idempotency and open/closed-presentation checks still belong to storage.
- `validate_key(key, lexicon)` is also available to admission code. It is run
  before exact-key acceptance, so a stale manifest or malformed key cannot hide
  behind a matching answer string.

## Normalization

Each key embeds an immutable serialized `NormalizationPolicy`, its ID and SHA-256;
all are included in the key contract hash. The default is NFC plus outer trim.
Internal-space collapse and whole-surface capitalization aliases require an
explicit policy in that key. There is no global case folding, umlaut/ss/ß repair,
autocorrection or punctuation removal. Every diagnosis preserves the raw surface
and a raw-code-point-boundary to normalized-boundary offset map of length
`len(raw)+1`. For a choice, raw surface means its public choice text. Normalized
accepted-answer and choice collisions are rejected.

## Analysis and certainty

1. Validate the pinned key; normalize the answer with its policy.
2. Accept a dictionary-built exact key, even when enumeration is partial.
3. Look up **all** scoped cells. Filter only sourced, non-assessed hard context
   contradictions. Missing context facts remain unresolved, not false.
4. Compare every assessed primitive feature separately. Subject agreement,
   governed case and requested auxiliary are comparison facts, never filters.
   Any candidate affirmatively satisfying the complete joint tuple licenses a
   correct variant. An unresolved candidate with no contradiction blocks failure.
5. Record per-candidate contradiction sets and their inclusion-minimal antichain.
   Intersect the primitive feature sets and mapped skill sets over **all** viable
   candidates, not just a preferred/minimal analysis. Sufficient enumeration and
   a common assessed skill authorize an incorrect outcome. A common skill does
   not imply any common primitive error; both sets are persisted separately.
6. If there is no observed surface cell, a sourced approved malformed-form rule
   may establish only its `licensed_form` atom. Unrecognized strings stay unknown.
   Multiple conflicting rule artifacts or competing supported skills abstain.

The authored 16-cell definite-article table includes all four cases and all three
singular genders plus plural. It retains `den`'s accusative-singular and
dative-plural readings, and the four readings each of `der` and `die`. Source:
[IDS grammis, Definiter Artikel](https://grammis.ids-mannheim.de/kontrastive-grammatik/3979).
Singular noun number may remove a plural reading; the requested case may not.
When a surviving reading has unknown required context compatibility, the outcome
is `unknown`, not a fabricated failure.

`RuleBook` is a versioned, hashed resource artifact, not an edit-distance engine.
An `ErrorRule` stores its exact source cells, explicit edit, supported atom and
optional approved expected-history mapping. The built-in inventory is purposely
small: weak-past regularization of `fahren`/`gehen`, selected participial affix
errors for `fahren`/`gehen`/`bezahlen`/`studieren`, and `fahrst` from the known
present stem. A rule is instantiated only if its exact sourced cell is available.
Mixed verbs such as `wenden`/`senden` are not in this strong-verb inventory.
Additional rule artifacts require linguistic review and new frozen policy data;
they must not be mined from held-out evaluation outcomes.

`fahrte` is never accepted from a tagger's plausible tag. With the sourced narrow
rule it is incorrect; without that rule's source evidence it is unknown.
Malformed forms do not assert incidental person/tense/number. An explicitly
approved participle mapping may target expected `verb_form:Part` history without
pretending that the malformed token was observed as an infinitive or finite verb.
The saved rule ID/hash and mapping, not a newer rulebook, determine replay credit.

Task compatibility and grammaticality are separate. A sourced `sein` alternative
under an explicit process-passive request can be `incorrect / incompatible / valid`.
Otherwise a slot lookup alone leaves whole-sentence grammaticality undetermined;
correct key acceptance is not a second global grammar validator.

## Evidence compatibility

New diagnoses always set `unit_scoreable` and `skill_scoreable`. Explicit
`dont_know` is `incorrect`, with both compatibility axes undetermined, no
violations, unit scoring enabled and skill scoring disabled. Credit emits one
unit failure and no skill/morphology atoms; feedback adds no outcome.

The obsolete serialized `scoreable` field is replaced by two required,
nonnullable flags. A legacy-input adapter translates old durable records and old
clients; a deprecated Python `.scoreable` accessor returns the skill axis so that
existing storage readers can migrate without changing historical evidence. New
JSON and exported schemas do not carry the obsolete flag. Legacy multifeature
credit checks remain enforced for old method versions. New method records allow
a certified skill failure with no primitive-morphology failure. The knowledge
projector owns host-lemma/history aggregation; this component does not implement
another learner-state reducer.

## Multiple-choice certificates

`build_choices(key, lexicon, rules=None, max_choices=4)` enumerates sibling
surfaces and approved transformations. It rejects normalized accepted/duplicate
surfaces, licensed competing readings, incomplete lookup enumeration,
nonunique minimal explanations and foils requiring an additional unassessed
context error. For example, an auxiliary foil must preserve the subject's person
and number, not merely have the wrong auxiliary identity. It returns 2–4 choices if at least one distractor
is certified; otherwise it returns a typing fallback. `attach_choices` installs
the private tags and recomputes the complete key hash.

Every certificate saves source cells, all surface analyses before hard filtering,
the minimal violation sets, rule identity, coverage/resource/normalization/rulebook
and diagnosis-policy hashes. Its checking-contract hash covers all key content
**except** distractor tags and `contract_sha256`, avoiding a recursive hash. The
complete final key hash still covers all tags and their certificate hashes.
`verify_certificate` recomputes the proof against current resources rather than
trusting a persisted label. An added licensed reading, changed coverage, key,
normalization, rulebook or policy invalidates the certificate. Missing/stale
choice certificates abstain without awarding a learner failure.

These production certificates are **not** independent evaluation gold.

## Offline development artifacts

`DevelopmentPanel` is exported as JSON Schema. It accepts only
`split="development"`, a dataset ID and uniquely identified cases. Each case has
its private key, surface, frozen cells/licenses/coverage and independently
declared expected outcome/skill set. An optional rulebook is frozen once for the
whole panel; case-specific corruption rules and gold certificates are not checker
inputs. No source location is persisted.

```powershell
uv run pytest tests/unit/test_diagnosis_*.py tests/property/test_paradigm_sets.py -q
uv run dlab diagnosis evaluate-dev --dataset handcrafted-v1 --from-file <development-panel.json> --run diagnosis-dev
uv run dlab distractors audit --from-file <development-panel.json> --run distractor-certificates
uv run dlab verify diagnosis --run diagnosis-dev
uv run dlab verify distractors --run distractor-certificates
```

Run outputs include the portable input panel, full diagnoses or certificates,
per-skill handcrafted-control counts and immutable inventories. Verification
recomputes the result exactly. The reader does not pretend an unavailable
synthetic or corpus benchmark has been evaluated. The regression suite supplies
at least ten positive/negative and five unknown controls for every skill, with
full authored sentence contexts for the balanced controls. Case tasks use
accusative, dative or genitive government, never invented nominative government;
passive controls use personal passive predicates. Additional algebraic fixtures
isolate analysis-set invariants without claiming to be a linguistic corpus. The
suite also includes
additional ambiguity, alternative-spelling, incomplete-resource, malformed-form,
normalization and certificate-invalidation cases. Passing them establishes
implementation behavior, not independently measured precision or learning gains.
