# Adaptive German Learning Research

A reproducible Python research foundation for an adaptive German-learning system. The first experiment studies recall prediction with half-life regression (HLR), including strictly causal personal lemma and morphology histories. It tests predictive association on held-out users—not whether a scheduler improves human learning.

**Current implementation:** resource acquisition, provenance, preregistration, full dataset audit and resolution, a memory-bounded source-port reference reproduction, strictly causal German features, train/validation model fitting, strict domain contracts, durable SQLite evidence, and offline verification. German test scoring and decision classification remain unavailable pending independent review; the application and learning algorithms are not implemented. Neither reference reproduction, validation selection, nor storage checks establish the history extension's held-out quality.

## Setup

Install [uv](https://docs.astral.sh/uv/) and Git. Python 3.12 is managed by uv. The explicit download command also requires `curl` with a working system TLS trust store.

```powershell
uv sync --locked
uv run dlab doctor --offline
uv run pytest -q
uv run dlab verify bootstrap --run bootstrap
```

Commands run from the repository root. Downloaded data, environments, processed tables, and immutable run evidence are ignored by Git. Tests disable network access; local-resource tests skip explicitly when their frozen inputs are absent.

## Data acquisition and audit

The checked-in manifests fix the source versions and checksums. Network access for raw research artifacts happens only in the explicit `resources freeze` command; `uv sync` also retrieves the locked runtime dependencies, including the pinned spaCy model. The dataset DOI is resolved using the Dataverse API; the documented filename, release, size, MD5, license, and newly computed SHA-256 are checked. Existing cached bytes are reverified. Source files are never fetched during a benchmark or test.

```powershell
# Download through the DOI, or verify existing frozen local bytes.
uv run dlab resources freeze --only duolingo,hlr_reference --run e1-resources
# Alternatively import an existing compressed dataset without recompression.
uv run dlab resources freeze --only duolingo,hlr_reference --from-file $env:DUOLINGO_FILE --run e1-import
uv run dlab e1 audit --run e1-audit
uv run dlab verify e1-audit --run e1-audit
```

Set `DUOLINGO_FILE` in the shell to your own source file when using the import option. No local source path is persisted in the run record. Run IDs are immutable: choose a new ID for a new execution. Verification does not modify its target; it saves its own timestamped verification run. Repeating verification is safe.

The audit reads **every original row**, checks the 12-column schema, bounds, targets, identities, timestamps, duplicate records, language distribution, and German cumulative-history transitions. It prints 20 reproducible German raw records alongside their parsed forms, including wildcard and missing-surface cases. Large evidence tables live in `runs/<run-id>/`; the materialized German input and its manifest live in `data/processed/e1/`.

Reference input remains the complete compressed source in original order. The separate modern input excludes only invalid numeric/count rows and later exact duplicate raw records under the registered rule. Nonidentical conflicts are retained. Audit findings and their accepted resolutions are explicit; read `findings.json`, not just the exit code. The accepted counter inconsistencies do not change the primary input; a separately registered pair-filtered final-comparison sensitivity is required. See the reproducibility guide for sourced tag revisions and reference commands.

## Domain contracts and storage

```powershell
uv run dlab schemas export --out schemas
uv run dlab db migrate --db runs/storage/app.sqlite
uv run pytest tests/contracts tests/integration/test_transactions.py tests/integration/test_idempotency.py -q
uv run dlab verify storage --run storage
```

The eight core families are `Exercise`, `AnswerKey`, `LearnerAnswer`, `Diagnosis`, `LearningEvent`, `ModelState`, `TaskBankItem`, and `LLMCallRecord`; supporting records are exported too. Public exercises cannot reach private key fields through their schema. Unknown properties are rejected. Immutable evidence and SQL uniqueness constraints protect answer submissions and feedback acknowledgements against duplicate requests.

The migration command seals an immutable migration snapshot; use a new run ID for another execution. Verification leaves it unchanged and records separate handcrafted SQLite probes, including 100 concurrent duplicate submissions, direct SQL constraint checks, rollback, event hashes, and checkpoint replay. These are storage tests, not linguistic or learning-quality results. Runtime callers can use `delearn.storage.database.migrate()` and `Store` for a mutable local database. See [`docs/contracts.md`](docs/contracts.md) for identifier, clock, credit, revision, text-only endpoint, reservation, and model-projector boundaries. The evidence index does not invent a fitted learner model.

## German linguistic resources

The checksum-pinned resource recipes cover Kaikki/Wiktextract German, the German Tatoeba detail/CC0/German–Ukrainian exports, spaCy with `de_core_news_md` 3.8.0, and the local LanguageTool 6.6 server. Raw corpus and server artifacts are downloaded only by the explicit freeze command; `uv sync` installs the locked Python dependencies and model wheel. Downloaded files and extracted paradigms remain under ignored `data/`.

```powershell
uv run dlab resources freeze --only kaikki,tatoeba,spacy,languagetool --run language-resources
uv run dlab linguistics build --run lexicon-raw
uv run dlab verify resources --run lexicon-raw
```

The lexicon is a local SQLite database. It preserves raw tags, source line/form identifiers, artifact hashes, license/attribution metadata, article candidate sets, and all observed auxiliary candidates. Kaikki does not certify complete paradigms, so observed forms are marked partial and missing evidence unknown. Tatoeba sentence text is not indexed by this acquisition stage; any later reuse must join the CC0 IDs or retain author attribution, and exclude non-CC0 sentences without a recoverable author.

LanguageTool runs as a local HTTP server and uses the standard-library HTTP client, not the GPL Python wrapper. Java 17 or newer must be available on `PATH`, in `LANGUAGETOOL_JAVA`, or passed with `--java`; `.env.example` documents the variable without a machine-specific value. Start the server in one terminal and run the HTTP smoke check in another:

```powershell
uv run dlab languagetool serve --java <path-to-java-executable> --port 8081
uv run dlab languagetool smoke --base-url http://127.0.0.1:8081 --run languagetool-smoke
```

The smoke request explicitly sets `de-DE`. The pinned 6.6 ZIP is the last fixed-version standalone release; its published SHA-256 is checked before launch.

## Research contracts

- [`experiments/e1/protocol.json`](experiments/e1/protocol.json): model matrix, loss, user split, selection grid, bootstrap, checks, and frozen decision rule.
- [`configs/e1.yaml`](configs/e1.yaml): seeds, resource locations, expected counts, offline defaults.
- [`docs/reproducibility.md`](docs/reproducibility.md): run format, filtering, verification, limitations.
- [`docs/research-scope.md`](docs/research-scope.md): intended scope and module boundaries.
- [`fixtures/manifests/`](fixtures/manifests/): portable, content-addressed source recipes, not dataset content.

## Causal features and validation selection

After the audit limitations have been accepted and resolved:

```powershell
uv run dlab e1 prepare --seed 1729 --run e1-german-data
uv run dlab e1 fit --data-run e1-german-data --config configs/e1.yaml --run e1-fit
uv run dlab verify e1-fit --run e1-fit
```

Preparation fixes disjoint training/validation/test users and the training-only vocabulary. Within each user, every row of a timestamp group is featurized before any outcome in that group updates personal histories. Frozen test features are saved, but the fitting loader rejects test data and the prediction writer accepts validation users only.

Fitting retains all four regularization candidates for each of the six trainable primary variants and both registered squared-loss sensitivities. The constant baseline is analytic; Leitner has no fitted parameters. Every lambda/start has the same registered 5,000-iteration cap; the grid remains [1e-6,1e-4,1e-2,1], and edge selections are explicitly marked without extending it. Each lambda gets the same three deterministic starts: zero, a training positive-median-lag intercept, and a training-only intercept search. Choose starts by training objective, not validation. Plateau/identifiable-recovery controls and training saturation diagnostics distinguish fit acceptance from solver success. Selection and a fresh, deterministic training-only refit never use test scores. `selection.json` contains validation losses, grid-boundary selection flags, acceptance, convergence and resource evidence; `validation_diagnostics.json` describes prediction distributions and loss contributions relative to the constant baseline without changing selection or inference; `feature_diagnostics.json` records training-only correlation/condition and static-component diagnostics without changing the design. These are predictive representations, not identified causal effects. ECE is descriptive only, never a population-calibration claim from percentile-bootstrap bounds; `freeze.json` binds data, reference code, features, user split, environment, configuration, protocol, source inventory and every selected model to actual SHA-256 hashes. Nonconvergence is a recorded blocker, not permission to change the budget. Independent review is required before any future test-scoring implementation.

## Sources and licenses

**Duolingo learning traces:** Burr Settles, *Replication Data for: A Trainable Spaced Repetition Model for Language Learning*, Harvard Dataverse, version 1.0, [DOI 10.7910/DVN/N8XJME](https://doi.org/10.7910/DVN/N8XJME). Dataset terms: **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**. Noncommercial research use; the dataset is not redistributed here. The metadata's terms of use govern the data, separately from the software license.

**HLR source:** [duolingo/halflife-regression](https://github.com/duolingo/halflife-regression), commit `0041df0dcd436bf1b4aa7a17a020d9c670db70d8`, copyright © 2016 Duolingo Inc., **MIT**. Five unmodified software/documentation files are vendored under `vendor/hlr_reference/`, with the original license. The paper PDF is not vendored. This code is archival evidence; it is not imported into the Python 3 package or executed by the audit.

Please cite: Burr Settles and Brendan Meeder (2016), “A Trainable Spaced Repetition Model for Language Learning,” *ACL*, pp. 1848–1858, [DOI 10.18653/v1/P16-1174](https://doi.org/10.18653/v1/P16-1174).
