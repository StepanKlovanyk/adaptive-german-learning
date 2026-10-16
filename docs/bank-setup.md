# Building the application exercise bank

`dlab app build-bank` compiles the reviewed curriculum against the pinned local dictionary, retrieves contexts from the frozen Tatoeba index, and submits candidates to the ordinary validation cascade. Ready items and their app materials are written to the configured SQLite database. A validated `BankBundle` JSON is exported for `dlab app setup-model`. Predictor files are not inputs to bank construction.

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

## Retrieval and validation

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

## Outputs and report

The configured SQLite database is the application database: point the app at this same file. The bundle contains every active ready item in that database that has app material, not pending or quarantined items. `setup-model` can consume the exported bundle directly.

Generation keeps failed drafts for audit in that database. Only revisions with
atomically published app material enter the learner's key catalog; unadmitted
drafts do not require model encodings. Published revisions keep their catalog
membership after flagging or retirement so existing evidence still replays.
Missing model coverage for an admitted revision remains a startup error.

The JSON report includes per-skill distinct-context coverage, threshold shortfalls, stored and available format counts, retrieval-filter counts, pending reasons, reservation expansion, ledger results, and actual cost records where known. A partial build still exports only validated ready entries and reports the gaps; inspect the report before installing the model or serving the bank.

No source corpus, dictionary dump, private runtime config, cache, database, index, or generated bundle belongs in version control.
