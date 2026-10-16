# Adaptive German Learning Research

A reproducible Python research foundation for an adaptive German-learning system. The first experiment studies recall prediction with half-life regression (HLR), including strictly causal personal lemma and morphology histories. It tests predictive association on held-out users—not whether a scheduler improves human learning.

**Current implementation:** resource acquisition, provenance, preregistration, full dataset audit and resolution, a memory-bounded source-port reference reproduction, and offline verification. Modern German models and the application are not implemented. A successful audit or reference run does not establish the proposed history extension's quality.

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

Before the first test score, a future fitting workflow must freeze the data, reference, features, split, environment, and every fitted model hash. This repository intentionally does not invent hashes for artifacts that do not yet exist.

## Sources and licenses

**Duolingo learning traces:** Burr Settles, *Replication Data for: A Trainable Spaced Repetition Model for Language Learning*, Harvard Dataverse, version 1.0, [DOI 10.7910/DVN/N8XJME](https://doi.org/10.7910/DVN/N8XJME). Dataset terms: **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**. Noncommercial research use; the dataset is not redistributed here. The metadata's terms of use govern the data, separately from the software license.

**HLR source:** [duolingo/halflife-regression](https://github.com/duolingo/halflife-regression), commit `0041df0dcd436bf1b4aa7a17a020d9c670db70d8`, copyright © 2016 Duolingo Inc., **MIT**. Five unmodified software/documentation files are vendored under `vendor/hlr_reference/`, with the original license. The paper PDF is not vendored. This code is archival evidence; it is not imported into the Python 3 package or executed by the audit.

Please cite: Burr Settles and Brendan Meeder (2016), “A Trainable Spaced Repetition Model for Language Learning,” *ACL*, pp. 1848–1858, [DOI 10.18653/v1/P16-1174](https://doi.org/10.18653/v1/P16-1174).
