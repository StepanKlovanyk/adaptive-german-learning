# Independent evaluation data

The offline `delearn.evaluation_data` package constructs evaluator-only answer/key
pairs. It never calls the application diagnosis, distractor, generation,
validation cascade, production analyzer adapter, LanguageTool or judge. Construction
rules use the pinned spaCy dependency parser directly for verbal binding, lexical
particles and repair-graph structure. The parser's model/version/content hash is
recorded in `sources.json`. It supplies restrictive evidence, never grammar gold.
This shares a parser with an evaluated baseline and conditions support on its
analyses; report that selection dependence rather than claiming full linguistic
independence. Sharing dictionary bytes is a further shared assumption.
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
uv run pytest tests/research/test_evaluation_data*.py -q
```

Run construction and sealing from a committed checkout. The seal identifies the
Git commit, builder hash, environment and dependency-contract hash, and every
artifact's SHA-256 and byte count. Verification detects additions, deletions,
changed files, inconsistent joins, cluster leakage and missing paired controls.
The seal is an integrity inventory, not a digital signature or a claim that an
independent reviewer has approved the labels. New seals carry `reviewer_status=pending_acceptance`; older
`pending_independent_review` seals remain readable. Current construction rules
are versioned `independent_v3`; changing the rules does not inherit approval of an
older sample. Optionally pass `--review-verdicts $env:REVIEW_VERDICTS_FILE` to either
builder. Non-accepted pair reviews (`reject` or `uncertain`) are frozen in
`review_quarantine.jsonl`; their synthetic source sentences or MERLIN edit IDs
are barred from primary pairs. The input review hash is recorded in `sources.json`.
This is conservative quarantine in addition to generic rule fixes, not a
blacklist masquerading as a general solution. Omission means no external review
was supplied, not that unseen examples were approved.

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
filter. Construction guards additionally exclude prepositional fragments without
finite-clause evidence (with an explicit conventional `Danke für` utterance
exception), isolated editorial dashes, and narrow unresolved unpunctuated clause
patterns; they do not certify discourse or reference quality.
`reference_quality.jsonl` separates finite-clause evidence, discourse sufficiency,
register, punctuation and corpus-silver grammar. There is no automatically
certified whole-sentence reviewed-reference subset.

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
regularizations that collide with **any observed German verb surface** or an
observed adjective surface are excluded; dictionary absence alone never creates
a label. Candidate noun phrases are checked against all observed same-surface
noun paradigms/aliases, not only the intended singular cell. Finite candidates
are checked against observed agreeing and imperative/subjunctive readings across
German verb entries. These are dump-scoped exclusions, not exhaustive linguistic
analysis. A separate declarative
certificate checker checks transformation parameters. Exact local licenses are
not certificates of complete dictionary coverage or whole-sentence correctness.

### Skill scopes and secure negatives

The seven identifiers are unchanged. `noun_gender` assesses noun/article gender;
`prep_case` assesses a single-case preposition's article case; `praesens_form`
assesses present finite person/number; `partizip_ii` assesses a verbal participle;
`perfekt_aux` assesses perfect-auxiliary selection. `praeteritum_strong` is the
historical identifier for **non-regular preterite** formation, including strong,
mixed (for example *bringen*, *denken*, *kennen*, *wenden*, *senden*) and
preterite-present verbs (for example *wissen*), not a literal strong-verb-only
category. Dictionary-listed standard keys for the same person/number are recorded
in `accepted_key_surfaces`; *wandte/wendete* and *sandte/sendete* are never made
negatives of one another. A single pair still has one canonical source key.
The dictionary key API supports multiple accepted cells; this does not assert
that every lemma has a production malformed-form rule. That small approved
rule inventory remains intentionally narrower than the skill scope.

`passive_aux` retains its task skill identifier but the new negative changes
singular `wird` to plural/infinitival `werden` in a source-licensed process
passive with an overt unambiguous singular subject. It no longer substitutes
`sein`. State passives are not grammatical negatives, and a time adverb or
`von` phrase does not prove otherwise. Perfect `haben` to `sein` substitutions
require an accusative `oa` direct dependent of the certified participle, not an
accusative NP embedded inside a PP. Certificates preserve object span, governor
span, role and case. The auxiliary must directly govern its own participial
`oc` complement; a second finite verb in a coordinated clause cannot supply it.
The same verbal-complex guard applies to participle and passive construction.
Participle span, dependency and lemma are preserved for perfect certificates.
Copulas and unresolved/mismatched hosts are excluded. This is deliberately low coverage.
Present-form certificates carry the actual controller's text, person/number,
span and function. Presentational `Es` with *jemand/niemand* uses that real
controller; other unresolved presentational subjects are excluded.

Separated lexical particles are bound by the `svp` dependency. The full particle
verb is the lexical host used by `lemma_id`, caps and lemma holdout; the base
inflection lemma and particle surface/span are separate certificate facts. Keys
come from the full verb's dictionary paradigm, preserving the original multiword
cell while assessing only its finite head. If that paradigm or particle binding
is unavailable, exclude rather than fall back to the base host. This changes the
lexical holdout membership before sampling; old split assignments are not reused.
Imperative cells ending in `!` retain their lexical surface in the alternative-
reading index, so an imperative such as `liege!` cannot be lost to punctuation.

Grammar boundaries follow the independent review and, for lexical/morphological
checks, [German Wiktionary, Glaube](https://de.wiktionary.org/wiki/Glaube) and
[IDS grammis, mixed verbs and standard variants](https://grammis.ids-mannheim.de/progr@mm/4073).
Wiktionary ancestry remains shared with the frozen dictionary input.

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
Partizip II. A participial target requires a locally linked, source-supported
auxiliary; copular/adjectival alternatives and fragments lacking that evidence
are excluded. Final-e apocope of attested first-person present forms is excluded
as register normalization, not grammar gold. AUX inflection remains `verb_form`
but uses `pos=AUX`, the auxiliary lemma and perfect construction when a linked
participle supplies that evidence; `auxiliary` means selection, not agreement.
Finite verb-form edits require an
overt unambiguous nominative pronoun in the punctuation-bounded local clause,
so imperative or mood-ambiguous target forms are not guessed to be present-form
agreement errors. Fine skill labels are not invented for MERLIN. Selection
round-robins available CEFR/L1 strata, with at most 100 per broad group and two
edits per source text. `_author_L1` and `_rating_fair_cefr` preserve supplied
metadata; absent values are reported. Cross-text writer identity is not
established, so allocation groups texts and identifiable duplicate sentence
components, approximately 20% development and 80% test. This limitation does not
become an unverified assertion that every text is an independent writer.

Raw verb repairs are checked before pure-group scoring. A simultaneous case
change or unsupported stem/spelling repair is excluded as
`composite_or_unsupported_raw_verb_repair`, even with a source agreement label.
Same-paradigm finite cells and source-stem/ending changes are supported, including
an **empty ending**: `man brauch -> braucht`, `er kauf -> kauft`, and `du bis -> bist`
are not composite merely because the raw form is absent from the finite cells.
New bare-stem admission requires an actual `sb` controller of the target predicate,
with the person/number licensed by its dictionary cell. First-person present
final-e apocope (`ich kauf -> kaufe`, `ich freu -> freue`) remains a separate
register exclusion. A second-person imperative cannot block agreement gold when
the predicate has an explicitly bound first/third-person subject; agreeing
indicative/subjunctive alternatives and second-person imperative ambiguity remain
excluded.

Finite stem allomorphs come only from the same lexical paradigm and lemma, so
`woll -> will` and `müss -> muss` are finite inflection errors, not arbitrary
vowel/spelling normalization. The source inventory additionally retains active
indicative pronoun-wrapped table cells such as `wir sind`, with raw cell and line
references. Wrapped indicative/subjunctive readings are also checked for the
actual controller: `er/sie/es brauche` or `ich sei` must not become negatives
merely because an incompatible imperative reading was discarded. Only indicative
cells supply new finite-stem witnesses. These source-only inventories do not
expand target keys, synthetic finite-clause evidence or the synthetic
alternative-reading index. Used learner finite witnesses are included in MERLIN
certificates as competing-cell evidence, separate from target cells. Unlisted
participle changes still require an explicit affix transformation. No silent casefold or
spelling correction of the learner input is allowed. Unsupported decompositions
remain excluded rather than being forced into an inflection family.

Changed TH1 anchors are grouped by phrase-governor repair edges, not token
proximity. Nominal ending changes share a head; nested genitives remain separate.
A changed single-case preposition joins its dependent case change only when the
governed case changes, or a preposition is inserted. Contraction/determiner
expansions, subject/finite agreement, auxiliary/complement, and inserted predicate/
argument reconstructions have separate reasons. An inserted correlate and its
`zu` complement may represent the chosen TH1 reconstruction, not proof that the
source bare infinitive was ungrammatical. Edges carry evidence layer/status and
source spans in `repair_units.jsonl`. Parser structure is fallible and is not a
proof of semantic necessity; unresolved reconstruction never licenses a scored
singleton. Multi-anchor units are excluded from
single-slot scoring. Definite-article singleton licenses additionally cover a
parser-supported direct object of lexical `haben`, and the explicit lexical
frame `Interesse an + Dat` (compare the attested examples in
[German Wiktionary, Interesse](https://de.wiktionary.org/wiki/Interesse)). The
latter is not a rule assigning dative to every `an` phrase. Both licenses still
require fixed-singular dictionary noun cells and rejection of licensed source
alternatives. Additionally, an eligible singleton must yield the same
broad group, host and expected morphology in the original learner context with
only its own target repaired. A corrected TH1 background alone cannot license a
singleton error. This rejects manufactured errors but reduces coverage; it does
not prove every dependency has been found. Sentence-wide overlapping annotation
layers do not veto unrelated inner edits. Retained source causes must resolve
to the exact edit span, and all supporting source annotation IDs are preserved.

`schema_review_ten_texts.jsonl` provides ten complete source texts, reconstructed
and official TH1, source annotations, all target anchors (including no-change
and unannotated changes), and actual per-edit/per-annotation retained/excluded
decisions. Each edit carries stable identity, source/TH1 spans, raw operations,
observed target verb analyses, rule version, exclusion reason, dependency unit,
acceptability/register caveats, geometric links and separately resolved causes.
`merlin_schema_map.json` describes the actual archive mapping. The review rows
include a warning when source annotations are absent despite TH1 changes; this
is checked against the frozen archive, not attributed to a guessed adapter bug.
`extraction_ledger.jsonl` covers every raw diff-node decision. The separate
`coverage_inventory.json` reports operations, target-inventory/POS scope,
observed verb-analysis tags, source-subject observations and repair-unit sizes.
These counts are not corpus-wide recall or native judgments. Article scope is
**definite DET replacement only**: adjective/noun declension, possessives,
contractions and insertion/deletion are scope exclusions, not correct German.

`reviewer_sample.jsonl` provides up to 30 MERLIN edits, or up to 20 per synthetic
skill. `followup_reviewer_sample.jsonl` samples changed synthetic classes and
MERLIN groups; `followup_repair_units.jsonl` separately exposes excluded complex
repairs from the ten complete texts. Another reviewer must inspect these without
the method under test; producing a sample is not that review.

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
not strong grammatical gold. MERLIN TH1 backgrounds carry **unknown** whole-sentence
grammar even when the local correction is accepted: residual spelling, lexical
intent and other errors can remain. A certified local contradiction can support
a negative; a grammatical construction mismatch cannot. Passive `sein`
substitutions have been removed rather than relabeled as grammatical errors.
Uncertain grammar stays unknown. Gender/case task facts do not silently certify
a whole-sentence grammar verdict.

The follow-up reference review found local-correction-valid TH1 references with
broken locative/ending context, missing arguments for the apparent intended verb,
and residual `Arbeitplatz` spelling. It also withheld clean-reference approval
for lexical awkwardness (`mit der Fahrkarte gehen`), nonparallel coordination,
unresolved `man/er` or `man/sie` reference, an extracted `Ob ...?` fragment, and a
truncated comma-final reference. These remain known reference-only limitations,
not reasons to rewrite TH1 or relabel valid local corrections. Review-specific
identities/dispositions are kept with the external audit rather than embedded
in construction rules. No clean-reference subset is certified here.

Source-annotation geometric links remain verbatim. They do not exhaust semantic
causes: an insertion can relate to an unchanged annotated verb. A reviewed
semantic-cause layer is not inferred from geometry or fabricated here; insertions
remain outside single-slot scoring. Optional `in Zukunft`, dative/register
`während`, and noun-number alternatives must not be promoted to grammar negatives.

Separate controls include source-listed indefinite articles with the same
assessed tuple (definiteness is unassessed), arbitrary spelling noise, different
lemmas, and unresolved variable auxiliaries. These are outside per-error-class
primary denominators. Unknown strings are labeled unknown, not a certified
skill error. There is no independently certified separate underspecified-article
ambiguous-outcome family yet. Source strength and control families must remain
separate in downstream tables. No provider calls, diagnoses, cascade scores,
statistical improvement claims or native-speaker verdicts are produced here.
