# Building the application exercise bank

`dlab app build-bank` compiles the reviewed curriculum against the pinned local dictionary, retrieves contexts from the frozen Tatoeba index, and submits candidates to the ordinary validation cascade. Ready items and their app materials are written to the configured SQLite database. A validated `BankBundle` JSON is exported for `dlab app setup-model`. Predictor files are not inputs to bank construction.

## Install the packaged work bank

The reviewed product artifact is `src/delearn/data/work-bank.json`, with generation
and editorial [provenance](../src/delearn/data/work-bank.provenance.json) beside it.
The shipped 44 entries cover:

| Skill | Ready templates |
| --- | ---: |
| `noun_gender` | 1 |
| `prep_case` | 3 |
| `passive_aux` | 26 |
| `partizip_ii` | 4 |
| `perfekt_aux` | 3 |
| `praesens_form` | 4 |
| `praeteritum_strong` | 3 |

These counts describe prepared content, not measured learning or diagnostic
accuracy. Noun-gender and governed-case coverage remains narrow. Passive auxiliary keys
cover `werden` (4), `wird` (15), `wurde` (4), `wurden` (3). These are prepared
content counts. Export the bank without inference:

```powershell
uv run python -m delearn.app_setup.bank_bundle --output data/processed/app-bank.json
# Optional: combine with a separately authenticated, current general bundle.
# uv run python -m delearn.app_setup.bank_bundle --general <general-bank.json> --output data/processed/app-bank.json
```

Outputs must not exist. Material/certificate validation checks compatibility; it
does not rerun the contextual cascade or measure linguistic quality. Content is
copied unchanged. Duplicate item revisions and conflicting unit definitions fail.
Export the desired combined catalog first, then run `setup-model` and `import-bank`
on that same bundle, in the [README order](../README.md#run-the-local-learning-app).
Use a fresh database, particularly for the external general bundle's
certificate-only rebind revisions. Do not import each bank separately into a
populated database or retain an old predictor with an incomplete catalog.

The bundled work bank is an explicit reviewed product-data exception. Other build
outputs, private configurations, databases and caches stay untracked. Fitted
predictor files and the calibration artifact are external prerequisites documented
in [model setup](model-setup.md). The prepared work/passive session needs no worker
after import. Finite ready content does not guarantee arbitrary scopes or unlimited
practice.

## Install the additional DTZ bank

`src/delearn/data/dtz-bank.json` contains 365 additional validated entries across
all twelve DTZ fields and all seven existing skills. Its
[provenance](../src/delearn/data/dtz-bank.provenance.json) records the subset hash,
sentence authors, source links and independent machine-judge evidence. Independent
editorial review remains pending; automated admission is not a CEFR certification.

The new subset contains 185 Tatoeba and 180 generated entries, with 283 typing and
82 multiple-choice tasks. Each field has 29 to 31 entries. New multiple-choice
items have three or four options. The unchanged work bank remains the default.
Export both banks explicitly, then use this same 409-entry bundle for model setup
and a single import into a fresh application database:

```powershell
uv run python -m delearn.app_setup.bank_bundle --general src/delearn/data/dtz-bank.json --output data/processed/app-dtz-bank.json
```

The 420-new-entry target was not reached: 17 slots remained unfilled after the
bounded candidate pool and existing gates; 34 further generated entries were
omitted to retain a strict corpus majority in the new subset. Four additional
generated entries were excluded as unsuitable. The combined bank,
including the older mostly generated content, has 187 corpus sentences out of 409.
Sein-Perfekt and first/second-person Perfekt are present. New passive auxiliary
keys remain third-person singular: the pinned analyzer does not certify the
available second-person form, and the dictionary slice lacks plural finite
auxiliary readings. Existing analyzer and model behavior are preserved.

The packaged banks are explicit product-data exceptions. Source dumps, databases,
recorded inference caches and build logs remain untracked.

## Add the translation tasks

`src/delearn/data/translation-bank.json` (204 typing tasks built from the lexical inventory,
see [lexical inventory](lexical-inventory.md#translation-bank)) is exported together with
the other banks by adding `--translation`:

```powershell
uv run python -m delearn.app_setup.bank_bundle --general src/delearn/data/dtz-bank.json --translation --output data/processed/app-translation-bank.json
```

Use that bundle for a **new** model setup (`dlab app setup-model ... --output data/models/app-translation`)
and one import into a **fresh** database: meaning units change the predictor feature schema, so
an existing setup or database is not reused. Their forecasts transfer the history model without
validation ([meaning units](learning.md#meaning-units)).

## Add the lexical tasks

`src/delearn/data/lexical-bank.json` (gender, plural, auxiliary, Partizip II, Präteritum and
verb-frame items, and two-slot article and noun tasks; see
[lexical bank](lexical-inventory.md#lexical-facts-and-the-lexical-bank)) is exported with
`--lexical`. Its two-slot tasks share the meaning units of the translation bank, so use it together
with `--translation`, a **new** model setup and a **fresh** database:

```powershell
uv run python -m delearn.app_setup.bank_bundle --general src/delearn/data/dtz-bank.json --translation --lexical --output data/processed/app-lexical-bank.json
```

The catalog of the model setup covers the units of every slot, attached ones included. Without
`--lexical` the export is unchanged.

The topics of the translation and lexical tasks come from the reviewed lemma table `src/delearn/data/lexical-topics.json`
(see [topics](lexical-inventory.md#topics)), not from the grammar sentences a lemma occurs in. A session with a topic filter
serves only tasks tagged with a chosen topic; `general` tasks need no filter or an explicit `general`.

### Balanced bank

`--balanced` replaces the work bank with `src/delearn/data/balanced-bank.json` (the work tasks moved onto rule cells such as
`rule.prep.dat.v1`, plus new generated tasks) and adds `lexical-extra-bank.json`. It needs `--translation` and `--lexical`,
excludes `--general`, and refuses a build that breaks `src/delearn/data/bank-quotas.json`. The model setup should declare the
introduction shares with `--dose-shares src/delearn/data/dose-shares.json` (stacked setups only; a design choice, not a
measurement). Use a **new** setup and a **fresh** database. `python -m delearn.app_setup.bank_balance --bank <files>` prints the
quota report for any bank and never fails unless `--check` is given.

The report can also read what was served. `--database <app.sqlite>` measures an app database and `--simulation <result.json>` a
stacked-simulation result (units and time only), both with `--dose-shares` to name the families. Per presentation and per asked
slot it gives the family and unit-kind shares, new against review and seconds against slots, the gender spread, the shown
position of the key of a multiple-choice task, and the distinct units and lemmas per day. The gate rules `served.family_deviation`
(a family feasible at every decision within 10 points of its dose share, from 100 served slots) and
`served.key_position_deviation` (every position within 15 points of 1/k) apply only when one of the two options is given.

A rule in `bank-quotas.json` has a mode: `gate` (default; a failure refuses the build), `known_gap` (a design threshold the
packaged bank does not yet reach; listed as `GAP` with its number and a note, never gating) and `report` (shown as `info`).
A threshold is never moved to the value the bank has. Dictionary rows that supply the plural present cells and the masculine
`-ling`/`-ismus` nouns are in `src/delearn/data/grammar-extra-facts.json`, each with its source and attribution.
The exporter also requires ready serving permission for every entry, an OpenAI-family judge for the generated entries named in
the provenance, and that the packaged bank text (line ends normalized) matches the digest in its provenance.

#### Writing sentences for preposition cells

A preposition cell such as `rule.prep.acc.v1` for `in`, `an` or `auf` teaches one rule: the case follows from the meaning, a
place gives the dative (Wo?) and a movement to a place gives the accusative (Wohin?). A sentence serves that rule only when
nothing else decides the case. Authors, human or model, keep to this:

- The sentence is a plain spatial statement or movement. The verb is an ordinary action that happens at or moves to a place.
- The verb does not govern the preposition. `denken an`, `warten auf`, `sich erinnern an`, `schreiben an`, `sich bewerben auf`,
  `sich beziehen auf` and similar verbs fix the case themselves, so the learner would apply the verb's pattern and the cell's
  rule would not be what the sentence tests. The packaged pairs are in `src/delearn/data/verb-government.json`, each with its
  Wiktionary entry; the bank gate refuses a preposition-cell entry whose verb governs the cell's preposition
  (`government.fixed_pairs`, reason code `fixed_verb_government` in `generation.checks.GovernmentCheck`).
- No verb that allows both cases for the same meaning (`speichern`, `schreiben`, `notieren`), because the other case would also
  be correct.
- Exactly one answer is licensed: the definite article is the only natural choice, so the noun is unique in the situation, and
  a contracted form (`im`, `am`, `beim`, `zum`, `ins`) is not the natural way to say it. When it is, use another noun.
- Everything stated is true about everyday life in Germany, and the situation is believable.

The pair list is a deterministic filter, not a proof that a sentence is spatial: it covers the common verbs with a
prepositional object, so a sentence with a rarer governing verb still needs a reader. The check runs in the bank gate only; it is
not a generation stage, so recorded generation runs are unaffected.

#### Choices of passive-auxiliary tasks

A passive gap asks for the werden auxiliary. A form of `sein` next to the participle is a valid Zustandspassiv (`sind bestellt`),
and a Konjunktiv form of `werden` (`würde`, `würden`, `werde`) next to the participle is a valid passive too, so such an option can
be a second correct answer. The wrong options of a passive task are therefore the `haben` forms of the gap's person, number and
tense (`hatte`, `hätte` in the past, `haben` in the present plural), which with the participle read as an active perfect and
need an agent; `passive_aux_foils` in `diagnosis/distractors.py` builds that pool and the opt-in bank build uses it for every
passive task. A wrong-number form of `werden` (`wird` for a plural subject) and the participle `worden` are not options: the
item assesses the auxiliary only, so the diagnosis cannot certify them as wrong. A task with fewer than three certified options
is typed, not multiple choice. Where the subject can act (a person or an institution: `die Lehrerin`, `die Eltern`, `die
Werkstatt`) `haben` plus the participle may be a valid active sentence, so such a task is typed too. The gate rule
`passive.valid_passive_choices` refuses a multiple-choice passive task that offers any form of `sein` or any Konjunktiv form of
`werden`. `app_setup/bank_passive.py` rebuilds the options of existing tasks as a new revision with the validation evidence
carried over (stage label `passive_foils_v2`); the default option pool of the other skills is unchanged.

Two-slot tasks are served only by a stacked setup: build the model with `--stacked`
(see [model setup](model-setup.md#stacked-lexical-tasks)) and import the bank into a fresh database.
A bank with two-slot tasks is refused by any other setup, and a database of the other policy is refused
at start.

## Regenerate work-topic content

Use the ordinary build route below with a private copy of
`configs/app-bank.example.json`. Set `topics` to `["work"]`, choose fresh database
and bundle outputs, and set `curriculum` to `configs/work-bank-curriculum.json`.
This curriculum supplies lexical requests only; dictionary data determine all
answer forms and construction facts. The default topic remains `["general"]`.
Unknown or empty topic lists are rejected; topics follow the domain's canonical
set semantics.

Generation uses the DeepSeek family route `deepseek-flash`; independent judging
uses the OpenAI family route `gpt-6.1-sol`. Pin spaCy engine 3.8.16 and
`de_core_news_md` 3.8.0, and the LanguageTool 6.6 policy at
`configs/languagetool-6.6.json`. Configure real endpoint routes, tariffs, resource
hashes, reservations and a bounded budget as described below. Run local
LanguageTool before `build-bank`. Use the existing `GenerationService` and
`CertifiedBank` command path with the full contract/analyzer/LanguageTool/
independent-judge cascade. Do not weaken checks or edit failed candidates into
passing content.

Review every automatic admission for target lemma and meaning, natural usage,
and construction correctness. Keep an unchanged subset of admitted entries;
exclude unsuitable entries and record exclusions, source hashes, models, policy
versions and the final subset hash in a provenance manifest. The shipped artifact
records AI-assisted editorial review. This is not an independent empirical
evaluation, a precision estimate or proof of error-free content. Generation is
stochastic: this route reproduces the procedure rather than exact sentences;
retained recordings and hashes authenticate a particular artifact.

## Regenerate the additional passive forms

The lexical compiler above still selects third-person singular present auxiliary
forms. The additional forms use the existing explicit-target worker interface,
with reviewed source-bound inputs:

- `configs/work-passive-targets.json`: lexical hosts and fixed dictionary-selected
  plural present, singular past and plural past slots; no authored sentences.
- `configs/work-passive-materials.json`: finite auxiliary readings, source links,
  reviewed finite-slot enumeration, and unbound diagnosis materials. They contain
  no ready items or carried-forward contextual approvals.

Use the [content worker](application.md#content-worker-and-explanations) with a
private runtime config referring to those files as `targets` and `materials`.
Supply the real frozen Tatoeba `corpus` index, `reserved_ids`, route configuration,
local LanguageTool policy, and a bounded `cap_usd`. Install the packaged bank and
its matching predictor catalog first using the README order; all selected target
units must belong to that catalog. Request a work/passive session to queue the
scope, then run:

```powershell
uv run dlab app work-content --config data/processed/app-passive-content.json --mode record --cache private/passive-cache
```

Existing compatible ready content is reused before generation; this command is
not a promise to replace the packaged sentences. Fresh requests retain the normal
two-candidate bound, schema-repair limits and all four contextual checks. Record
a cost estimate before paid dispatch, stop at twice that estimate, retain failures,
review every admission, and publish only an unchanged approved subset.

The finite auxiliary table comes from explicitly tagged full Wiktionary/Kaikki
inflection rows: all 72 person/number/tense/mood slots for `haben`, `sein`, `werden`,
plus six recorded variants. The source artifact and per-row references are pinned
in the inputs. Its coverage is for single-token finite process-passive slots,
with fixed time and indicative mood; it does not upgrade the general partial
lexicon or cover multiword tense constructions. The paradigms were cross-checked
against [IDS grammis](https://grammis.ids-mannheim.de/kontrastive-grammatik/3770).

These targets assess auxiliary, person and number, following the existing passive
assessment mapping. Time and indicative mood remain explicit task conditions;
an isolated wrong time is conservatively unscored. Unknown forms also abstain.
The Ukrainian instruction derives these conditions from the immutable key.
Source-bound form selection, checks, certificates and editorial review establish
prepared content, not independently measured linguistic accuracy.

## Prepare private inputs

Copy `configs/app-bank.example.json` to a private local config file. Replace the dictionary paths and zero-hash placeholders with the actual processed lexicon database and its JSON resource manifest, and their exact SHA-256 values. Set the Tatoeba detailed export, CC0 export, raw resource manifest, reservation file, and their pinned values. The manifest path must name the resource JSON itself; its file hash is `manifest_sha256`. The corpus resource manifest's artifact inventory is read from `provenance.artifacts`, and its `upstream_release` must equal `corpus.release`.

Paths in the config are repository-relative unless they are absolute. Environment-variable placeholders are expanded without loading dotenv files. Unresolved placeholders fail closed. The database, corpus index and bundle must be distinct after path resolution and must not overwrite source inputs or either configuration file. Outputs, private runtime config and any cache remain local and untracked.

`curriculum: null` selects the reviewed built-in curriculum. `minimum_contexts_per_skill` is a reporting threshold; shortfalls remain explicit and do not authorize fabricated targets, contexts, or certificates.

The runtime file follows `configs/generation.example.json`. Replace illustrative model identities and tariffs with the frozen routes and quote information for the run. Supply endpoint credentials through the existing process environment, never through either JSON config. LanguageTool must be the configured local service. `record` and `replay_only` require a private cache directory.

## Dictionary-bound curriculum

The built-in seeds are lexical requests, not asserted answers. The compiler reads
source forms and their raw provenance read-only. It recovers person/number only
from explicit source pronoun groups and noun gender only from a uniquely sourced
nominative-singular article. Missing features remain unknown. Present targets use
sourced third-person singular; strong-preterite targets use sourced first-person
singular with `ich`. Perfect targets require one sourced auxiliary and one
participle spelling; variable or missing alternatives are excluded and reported.
The definite-article rule table is the only complete enumeration currently
certified by this compiler. Imported verb paradigms remain partial, so their
exercises may be typing-only. This is a coverage limitation, not evidence of
complete dictionary morphology.

An optional curriculum file is a JSON array of lexical requests, for example
`[{"skill":"noun_gender","lemma":"Mann"}]`. The compiler still derives the key;
this file cannot supply an authored sentence, answer or completeness certificate.
Use the printed coverage shortfalls to review or extend lexical requests rather
than weakening the cascade.

## Run

From the repository root:

```text
uv run dlab app build-bank --config data/processed/app-bank-config.json --mode record --cache private/llm-cache
```

The command also supports `off`, `live`, and `replay_only`. `off` disables LLM calls; if a compatible corpus context reaches the cascade, the configured local analyzer and LanguageTool still run. The cost preflight is printed to standard error before any generation job is run. It is a conservative operational reservation estimate, not an invoice guarantee; the durable generation ledger enforces the configured cap before each dispatch.

The first build creates the Tatoeba index at the configured path. Reservation IDs and every German corpus row with a matching NFC-and-whitespace-normalized sentence hash are excluded before indexing. IDs absent from this export remain reserved; the report records present and absent ID counts, a hash of missing IDs, matched and unmatched normalized-hash counts, and the source reservation file hash. For any selected ID that is present, its sentence hash must match the reservation. An existing index with a different source hash, release, or expanded-reservation hash is rejected rather than silently replaced.

## Sharded topic builds

`authorities` (Ämter und Behörden) and `health` (Gesundheit) are supported bank
topics. The focus parser accepts their German and Ukrainian aliases. Existing
`Jobcenter` and `Arzt` shortcuts retain their original meanings. The UI sends
recognized topics through the ordinary session API.

Set `topic_keywords` in each build config to an explicit list of German word
forms. Corpus retrieval requires at least one whole-word match before selecting
its two candidates. Omission preserves the previous retrieval behavior. This
lexical filter does not certify semantic relevance or a CEFR level; retain that
limitation in the content review. The generator already receives the target topic.

Prepare one config and single-skill curriculum per topic/skill pair. Each shard
needs its own ignored directory containing its database and bundle. Shared
dictionary inputs and an already built corpus index are read-only. A plan contains
repository-relative config and combined-output paths:

```json
{
  "schema_version": "1.0",
  "shards": [
    "data/processed/topic-build/authorities-noun/config.json",
    "data/processed/topic-build/health-noun/config.json"
  ],
  "bundle": "data/processed/topic-build/bank.json",
  "report": "data/processed/topic-build/report.json"
}
```

```powershell
uv run python -m delearn.app_setup.bank_shards --plan data/processed/topic-build/plan.json --workers 2 --mode record --cache private/topic-build-cache
```

The runner uses separate processes and caches, waits before launching while less
than 4 GiB RAM is available, and refuses existing or colliding outputs. Use one
LanguageTool server and bound inference concurrency at the gateway independently;
two workers are a conservative starting point on a shared machine. Child reports
retain the ordinary cascade and token records; child logs contain only safe runner
events. A worker failure stops further launches. Inspect its report before choosing
fresh outputs for another attempt.

Merging validates immutable entries and conflicting unit definitions, then sorts
by topic, skill, unit and sentence. Identical prepared entries produce identical
merged bytes regardless of worker completion order. Independently generated runs
have fresh opaque IDs and clocks; compare their linguistic results and stage
evidence separately. Per-shard coverage includes unused skills from the ordinary
report, so assess the requested topic/skill cells across the plan.

For a plan-backed OpenAI generator, `Route.reasoning_effort: "low"` is an explicit
opt-in request. Omission preserves existing route serialization and payloads. Use
a gateway that translates it to Responses `reasoning.effort`; omit DeepSeek-only
`thinking`/`response_format` and unsupported hard output limits from that generator
route. Freeze the actual model and independent judge family before dispatch.

## Retrieval and validation

### DTZ topic and level policy

The twelve integration-course fields use `authorities`, `work`, `job_search`,
`education`, `finance`, `children`, `shopping`, `health`, `media`, `mobility`,
`lessons` and `housing`. German and Ukrainian names are accepted by focus parsing.
Legacy `travel`, `appointments` and their existing shortcuts remain available.

[`configs/dtz-topics.json`](../configs/dtz-topics.json) contains curated field
descriptions, noun anchors and varied generation settings. Copy the appropriate
`content_policy` into each single-field build config. Omission preserves the
ordinary generation and experiment prompts. With the policy enabled, admission
requires a noun anchor in a predicate-connected topical role, one sentence,
standard orthography and the existing contract, analyzer, LanguageTool and
independent-judge checks. The judge must additionally return valid topic fit,
everyday-situation fit and B1 plausibility. Unknown judgments do not admit content.
Authorities means everyday administration; police/crime contexts are excluded.
Crime, violence, weapons and death vocabulary is rejected across these fields.
Corpus contexts with foreign currency names or symbols and meta references to
"dieser Satz" are excluded. Policy-enabled LLM process-passive targets in the
first person are excluded; corpus examples retain the ordinary linguistic checks.

The deterministic level screen rejects Konjunktiv I, literary patterns and
contexts exceeding twenty whitespace words. Without an offline frequency list,
words over fifteen letters are a conservative rarity proxy, with explicit
everyday compound exceptions and a maximum of two such words. This heuristic
does not establish a CEFR level; the independent B1 judgment remains mandatory.
Visible repetitions of the lexical answer's stem, including compounds, are
rejected. Required article/auxiliary host words and the learner's lemma hint are
not treated as answer leakage. Existing tense/person/number instructions still
define the requested answer; alternative tenses or hidden-lemma assumptions do
not replace those instructions.

Curriculum seeds can opt into sourced finite slots and rotate settings:

```json
{
  "skill": "perfekt_aux",
  "lemma": "gehen",
  "person": 1,
  "number": "Plur",
  "subject": "wir",
  "generation_setting": "an appointment at the Bürgeramt"
}
```

The compiler requires all three finite-slot fields together and sources the
exact person/number from the dictionary. It never fills an absent slot from a
matching surface. Legacy seeds keep their identifiers. Settings diversify
generation; they are not additional acceptance constraints on corpus contexts.

For policy-enabled content, multiple choice retains only three or four certified
options. Two-option sets and visible adjective case cues use typing before
validation. No additional distractor or negative-coverage certificate is invented.
Nominal choices also check authentic noun readings in the visible context. A foil
that is grammatical for a sourced plural reading is removed with its certificate.
If fewer than two foils remain, or noun readings are unknown, the item is rejected.
These checks precede validation and do not rewrite already admitted entries.
Build reports include the preparation decisions. Collection selection in
`delearn.app_setup.bank_diversity` preserves admitted entries and records n-gram
near duplicates, repeated masked templates, lemma caps and cell caps. It reports
coverage deficits and the observed shares of sein-Perfekt and passive forms
outside third-person singular; reported deficits are not silently filled.
Use `prefer_corpus=True` for corpus-first collection when caps require choosing
between admitted entries; source preference never skips linguistic validation.

The shard runner verifies shared pinned resources and the expanded reservation
once per source group. Children check the bound config hash, resolved paths and
immutable-file identities before reuse. Standalone builds retain full input
verification. Use separate fresh paths for every attempt and retain rejected
candidate evidence. Generation remains restricted to retrieval misses; rejection
of a retrieved candidate does not trigger generation.

`LLM_REQUEST_TIMEOUT` optionally sets the portable transport timeout, with the
ordinary default unchanged. A gateway using bounded rate-window waiting can use
a larger explicit value. Route concurrency, request and token limits remain
gateway responsibilities; failed transport calls are not retried by this client.

The compiler supplies per-target `host_surfaces`, `required_tokens` and optional
`required_phrases`. Nominal queries require the selected article directly before
a sourced host form; governed-case queries require `mit` + article + host. Retrieval
requires the answer surface exactly once, a host-surface token when supplied, all
required tokens, at least one listed phrase when supplied, an 8–25-token sentence,
a sentence no longer than 240 characters, and nonreserved provenance. These lexical
checks run before the two-candidate bound. They are not linguistic approval.
Every returned context still passes the ordinary contract, analyzer, LanguageTool
and independent-judge stages. A compatible candidate's cascade failure never
turns into a generation fallback.

The pinned analyzer must positively confirm every known expected and hard-context
feature; a missing or multi-valued observation cannot prove a fixed fact. Declared
subjects bind to the target predicate. Nominal nominatives require a compatible
subject/predicative dependency, and governed articles require the exact requested
noun and its direct governing preposition, not another matching word elsewhere.
The judge receives the target lemma and these explicit morphological facts, but
no earlier verdicts or model metadata. These checks remain fallible linguistic
validation, not a claim of zero contextual error. Changing their qualification
policy requires a fresh bank build; an old ready item is not silently re-certified.

Multiple-choice availability is derived only from current certificates validated with the exported material. A certified multiple-choice template is also available for typing in the app; a typing-only template does not become multiple choice. The report separates stored template counts from available formats and lists skills without currently certified multiple choice.

## Offline recertification of an existing bank

A diagnosis-policy change invalidates old distractor certificates even when the
same foils still pass. Commit `8dfde3a997b4cb230936f6cbff3e86ada5f5c527`
changed `paradigm_sets_v1` to `paradigm_sets_v2`: exact dictionary lookup remains
first; scoped case-insensitive retrieval is analysis-only and must abstain, never
silently license a differently cased answer. Its policy hash changed from
`81c33ace…914c9` to `d5871bf8…caad7`. This conservative policy is intentional.
Import and runtime certificate verification still reject stale proofs.

For **certificate-only** migration, use the authenticated original bundle, not a
partially imported database. This command does not run inference, an analyzer or
LanguageTool, and must not be used to claim renewed contextual qualification after
changes to those checks. It preserves sentences, answers, choices, dictionary
cells, licenses, enumeration and rules. It calls the current `certify` checks for
every original foil and then validates the complete output with `Material.validate_for`.
If any original foil fails, the entire item becomes typing-only; the manifest
lists each failure. No substitute foil or completeness assertion is invented.

Changed entries receive the next immutable revision. The four previous cascade
records are explicitly labelled `certificate_only_rebind_v1`, with original
bindings retained in the manifest. This is carry-forward of evidence for unchanged
linguistic content, **not four fresh external checks**. The original artifact is
never overwritten; existing historical presentations/evidence retain their old
revisions. Import the new bundle into a **fresh application database** and point
`APP_DB` there. The application importer explicitly rejects new certificate-only
rebind revisions when the database already contains items, including quarantined
or retired items. Carrying forward old cascade approval does not authorize an
in-place upgrade or reapproval. The whole import rolls back on rejection; exact
reimports into the freshly populated database remain idempotent. This command
does not migrate learner evidence or clear a database. Retain the old database
read-only for historical replay.

This certificate-only restriction is separate from ordinary validated revision
activation. A separately validated newer revision may advance the active pointer
and restore a pending session without rewriting old items, presentations or
learning evidence. Monotonic activation, immutable-revision and same-revision
reapproval guards still apply; recertification is not a bypass for those guards.

`configs/app-bank.lock.json` authenticates the retained 54-entry bank's original
and repaired bytes without distributing private content. Set `APP_BANK_SOURCE`
to the retained original bundle and run from the repository root (outputs must
not already exist):

```powershell
$env:APP_LLM_MODE = 'off'
uv run dlab app recertify-bank --from-file $env:APP_BANK_SOURCE --expected-sha256 60a76e76c547f386d79cfd12a53e851598b3fddf72947c6dc279115881e5e4d3 --output data/processed/app-bank.json --manifest data/processed/app-bank-recertification.json
uv run python -c "import json; from pathlib import Path; from delearn.repro import sha256; p=Path('data/processed'); lock=json.loads(Path('configs/app-bank.lock.json').read_text()); assert sha256(p/'app-bank.json') == lock['output_sha256']; assert sha256(Path('uv.lock')) == lock['uv_lock_hash']"
uv run pytest tests/test_bank_recertify.py tests/research/test_saved_app_bank.py -q -p no:cacheprovider
```

The repaired bundle hash is
`0fd59d86f2027c1e158940863d7be4a87bf8e619b91559ca3192a38b92e6c124`:
54 entries, 41 typing templates and the same 13 MC templates, with all 26 foil
certificates recomputed and no typing downgrades. Those 13 entries move from
revision 1 to 2; the 41 typing entries are unchanged. The manifest binds input,
output, current policy, source-file inventory, dependency lock, previous validation
records and per-item outcomes. It records zero LLM calls. Generated bundles and
manifests stay untracked.

Run the existing `setup-model` and `import-bank` commands with this new bundle;
model setup records its new bank hash without refitting any weights. The saved-bank
regression uses the default output path, or `DELEARN_APP_BANK` for an external
copy. It asserts all 54 imports, all 13 original MC identities, scheduler serving
in MC format and grading of every original choice. Without private content it
explicitly skips rather than substituting authored exercises; the ordinary
migration and stale-rejection controls remain runnable. For release qualification,
install the artifact first and require that this real-data test actually passes.
Run the full suite with `APP_LLM_MODE=off` and `uv run pytest -q -p no:cacheprovider`.

This is a product-artifact compatibility repair only. Published experiment inputs,
predictions, model weights, metrics and conclusions are unchanged; neither the
manifest nor these tests constitutes a new experiment or linguistic evaluation.

## Outputs and report

The configured SQLite database is the application database: point the app at this same file. The bundle contains every active ready item in that database that has app material, not pending or quarantined items. `setup-model` can consume the exported bundle directly.

Generation keeps failed drafts for audit in that database. Only revisions with
atomically published app material enter the learner's key catalog; unadmitted
drafts do not require model encodings. Published revisions keep their catalog
membership after flagging or retirement so existing evidence still replays.
Missing model coverage for an admitted revision remains a startup error.

The JSON report includes per-skill distinct-context coverage, threshold shortfalls, stored and available format counts, retrieval-filter counts, pending reasons, reservation expansion, ledger results, and actual cost records where known. A partial build still exports only validated ready entries and reports the gaps; inspect the report before installing the model or serving the bank.

No source corpus, dictionary dump, private runtime config, cache, database or index
belongs in version control. Generated bundles stay untracked except for the
packaged 44-entry work bank, the 365-entry DTZ subset and their provenance
manifests. The DTZ subset has passed automated gates; independent editorial
review remains pending.
