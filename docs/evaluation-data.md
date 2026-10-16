# Independent evaluation data

The offline `delearn.evaluation_data` package constructs evaluator-only answer/key
pairs. It never calls the application diagnosis, distractor, generation,
validation cascade, analyzer, LanguageTool or judge. Sharing dictionary bytes with
a dictionary-based method is still a shared assumption, not full independence.
Synthetic accuracy is conditional on these local constructions, not an estimate
of unrestricted learner-error diagnosis accuracy.

## Reproduce

Set the environment variables to local input files. No input is downloaded by
these commands. Outputs must be new directories; existing ones are refused.

```powershell
uv run dlab eval-data build-synthetic --tatoeba $env:TATOEBA_FILE --kaikki $env:KAIKKI_FILE --output runs/data/synthetic-v1
uv run dlab eval-data build-merlin --relannis $env:MERLIN_RELANNIS_FILE --metadata $env:MERLIN_METADATA_FILE --text-archive $env:MERLIN_TEXT_FILE --kaikki $env:KAIKKI_FILE --output runs/data/merlin-v1
uv run dlab eval-data seal --data runs/data/synthetic-v1
uv run dlab eval-data seal --data runs/data/merlin-v1
uv run dlab eval-data verify --data runs/data/synthetic-v1
uv run dlab eval-data verify --data runs/data/merlin-v1
uv run pytest tests/research/test_evaluation_data.py -q
```

Run construction and sealing from a committed checkout. The seal identifies the
Git commit, builder hash, environment and dependency-contract hash, and every
artifact's SHA-256 and byte count. Verification detects additions, deletions,
changed files, inconsistent joins, cluster leakage and missing paired controls.
The seal is an integrity inventory, not a digital signature or a claim that an
independent reviewer has approved the labels. Reviewer status remains pending.

Export strict schemas with:

```powershell
uv run dlab eval-data schemas --out schemas/evaluation-data
```

## Source and sampling policy

Synthetic inputs use the entire six-column German Tatoeba detailed export, not
translation links. Each retained example preserves source ID, author attribution
and the exact source artifact hash. The Kaikki input is the German-language
Wiktionary extraction at `dictionary/downloads/de/de-extract.jsonl.gz`, whose
German glosses and `Flexion:` sources differ from the English-edition export.
Do not infer the German dump version from the English-edition footer on the
[raw downloads page](https://kaikki.org/dictionary/rawdata.html). The local bytes
are identified by SHA-256. Source record/form indices and raw-line hashes bind
every used paradigm cell back to those bytes. Tatoeba attribution is CC BY 2.0 FR;
Wiktionary adaptations retain applicable share-alike attribution obligations.
Raw or derived corpus data are not redistributed in this repository.

Eligibility excludes malformed encoding, URLs, quotations/ellipsis,
missing attribution, multiple-sentence/unterminated records, and records outside
3–30 tokenizer tokens (punctuation included). The preferred 8–25-token stratum is
reported separately. These are conservative text rules, not a grammaticality
filter. Nominal fragments may remain: only the local slot is certified.

All eligible German records are clustered **before target selection**. Exact
NFC/whitespace matches and token 5-gram Jaccard similarity at least .9 form
deterministic connected components, using a prefix-filtered all-pairs join.
`corpus_clusters.jsonl` inventories the full eligible source; the smaller
`corpus_reservation.jsonl` includes every source ID in a selected evaluation
component, including unselected duplicates. A later bank importer must exclude
these reserved IDs. This package does not claim an existing bank has been audited
or enforce ingestion in another module. Identifiable translations should inherit
the reservation if a later importer introduces them.

Split seed is 1729, synthetic sampling seed 31415, and MERLIN sampling seed
161803. Sub-seeds/orderings use SHA-256 of the seed, namespace and stable IDs.
Synthetic sentence components are allocated approximately one sixth to
development and the rest to ordinary test, subject to the stress reservation.
One tenth of eligible lexical hosts is selected by lemma hash for a separate
lemma-held-out stress slice. Every component touching a held-out lemma is barred
from ordinary development/test. This is a **lemma holdout**, not an independent
factorial test of template generalization. Sample by subtype, then lemma, then
context, with one pair per skill/component. Targets are 100 development, 500 test,
and up to 100 stress pairs per skill. Test caps are 20 per lemma and 10 per exact
local template (construction, host lemma, two tokens on each side of the slot).
Caps apply to primary pairs, not their controls. Shortfalls are retained, never
filled with duplicate or unsupported examples.

The construction subset uses fixed-singular noun/article contexts, single-case
prepositions, overt-pronoun finite forms, and independently sourced perfect and
process-passive constructions. Capitalized ambiguous `Sie`, noun number
overlaps, variable perfect auxiliaries without a license, Ersatzinfinitiv and
passive `worden` are excluded from primary transformations. Malformed
regularizations that collide with **any observed German verb surface** are
excluded; dictionary absence alone never creates a label. A separate declarative
certificate checker checks transformation parameters. Exact local licenses are
not certificates of complete dictionary coverage or whole-sentence correctness.

## MERLIN adapter

The adapter is explicitly frozen for the official **1.2** relANNIS, metadata and
text component archives, not the older 1.1 text-only archive. It reads ZIP
members without extracting them, checks UTF-8 and legacy headerless table widths,
and records the actual members, field positions, annotation values and source
hashes in `merlin_schema_map.json`. Source character anchors, not heuristic token
alignment, identify nonempty single-word `CHA` edits. Insertions/deletions,
uncertain TH1, overlapping or conflicting anchors, out-of-scope causes, and
nonunique group/host mappings are excluded. The corrected context must uniquely
match a contiguous token subsequence of the official text-export **TH1**.
TH2 is never used. Token boundary repair prevents source whitespace anchors for
inserted words from gluing adjacent TH1 words together.

Broad groups derive from source morphology/article/agreement/verb-complement
annotations plus independently checked target cells and local context. MERLIN
uses all German verb entries in the supplied extraction, not the smaller
synthetic construction whitelist. Surface/participle indexes avoid a repeated
full-dictionary scan. Used target cells retain raw form data, line/form indices
and line hashes in the certificates. A learner POS tag alone never establishes
Partizip II. Finite verb-form edits require an
overt unambiguous nominative pronoun in the punctuation-bounded local clause,
so imperative or mood-ambiguous target forms are not guessed to be present-form
agreement errors. Fine skill labels are not invented for MERLIN. Selection
round-robins available CEFR/L1 strata, with at most 100 per broad group and two
edits per source text. `_author_L1` and `_rating_fair_cefr` preserve supplied
metadata; absent values are reported. Cross-text writer identity is not
established, so allocation groups texts and identifiable duplicate sentence
components, approximately 20% development and 80% test. This limitation does not
become an unverified assertion that every text is an independent writer.

`schema_review_ten_texts.jsonl` provides ten complete source texts, reconstructed
TH1 and anchors for semantic review. `reviewer_sample.jsonl` provides up to 30
MERLIN edits, or up to 20 per synthetic skill. Another reviewer must inspect these
without the method under test; producing a sample is not that review.

## Blind artifacts and two axes

- `inputs/*.jsonl`: opaque example IDs, neutral Ukrainian instruction, canonical
  key, actual candidate, code-point spans, lexical host and task facts only.
  Input order is hash-shuffled; IDs do not encode clean/corrupt status. No gold
  skill, source group, rule ID, certificate or prior-stage decision is exposed.
- `gold/labels.jsonl`, `gold/certificates.jsonl`: evaluator-only truth and lineage.
  Keep this directory unavailable to retrieval and prompt construction; join
  predictions by opaque ID only **after** they are finalized. Filesystem
  isolation is the experiment runner's responsibility.
- `e3_manifest.json`, `gold/e3_axes.jsonl`: the same independent test candidates,
  separately labeled for task validity and grammaticality. Send candidate, never
  canonical, sentences to linguistic stages. Preflight rejection is not evidence
  of LanguageTool or judge grammatical-error detection.
- `original_context_sensitivity.jsonl`: unmodified learner contexts with source
  spans, other-edit counts and the same split, separate from the controlled
  TH1-background reconstruction.
- `attrition.json`, `exclusions.jsonl`, `distributions.json` (synthetic),
  `holdout.json` (synthetic): realized support, all discarded proposed
  corruptions/sampling exclusions, form/lemma/template concentration and holdout.

Paired synthetic clean contexts carry **corpus-silver** whole-sentence grammar,
not strong grammatical gold. A certified local contradiction can be grammatical
invalidity; passive `sein` substitutions can instead be grammatical but
incompatible with a requested process passive. Uncertain grammar stays unknown.
Gender/case task facts do not silently certify a whole-sentence grammar verdict.

Separate controls include source-listed indefinite articles with the same
assessed tuple (definiteness is unassessed), arbitrary spelling noise, different
lemmas, and unresolved variable auxiliaries. These are outside per-error-class
primary denominators. Unknown strings are labeled unknown, not a certified
skill error. There is no independently certified separate underspecified-article
ambiguous-outcome family yet. Source strength and control families must remain
separate in downstream tables. No provider calls, diagnoses, cascade scores,
statistical improvement claims or native-speaker verdicts are produced here.
