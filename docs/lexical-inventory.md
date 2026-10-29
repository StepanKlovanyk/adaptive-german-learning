# Lexical inventory

A data-only inventory for the 202 noun and verb lemmas of the packaged DTZ bank
(`entry.item.answer_key.target_units[*].lemma` with `form.pos` NOUN or VERB). It
is built and validated here. The translation bank (below) is the first consumer.

Output: `src/delearn/data/lexical-inventory.json`, derived from German and
Russian Wiktionary extracts and the hand-written
`src/delearn/data/lexical-curation.json`. Licensed CC BY-SA 4.0 (see the
`license` and `attribution` fields and the data README).

## Contents

Per learning sense (`Termin#appointment`; one sense per lemma unless the
Ukrainian translation differs):

- the German construction key (article + noun, `sich` + verb + preposition +
  case, or a smaller chunk);
- Ukrainian prompt texts for the uk to de direction;
- accepted Ukrainian answers for the de to uk direction;
- `bank_items`: the ids of the bank items whose target lemma is used in this
  sense. Every (bank item, target lemma) pair belongs to exactly one sense, and
  validation fails otherwise;
- dictionary candidates for the chosen dictionary sense, kept as `evidence`
  and never used as a key.

A new sense exists only when the Ukrainian translation differs; a preposition
or a reflexive pronoun is part of the construction key (`sich vorbereiten auf +
Akk` and `etwas vorbereiten` are two senses). In the curation file,
`de_sense` selects the dictionary sense and `de_gloss` pins the start of its
gloss, so a changed extract fails the build instead of attaching translations to
another meaning; `items` is required for lemmas with several senses.

A sense whose construction has the word `sich` is reflexive and records
`reflexive_case`: `Akk` (`sich freuen`, ich freue mich) or `Dat` (`sich merken`,
ich merke mir etwas); the field is empty for every other sense, and validation
requires it exactly for reflexive senses. The dictionary extracts do not list the
case, so it is a `curated` fact per construction (impersonal `es empfiehlt sich` is
`Akk`); the report counts reflexive senses per case. A case that changes the Ukrainian
translation is a separate sense.

Per lemma: noun gender and plural; verb Perfekt auxiliary, Partizip II,
Praeteritum and, for stem-changing or irregular verbs only, the du/er Praesens
forms. Nouns without a plural carry the value `(no plural)`.

## Provenance

Every key field is a `Fact` with a provenance:

| kind | meaning |
|---|---|
| `wiktionary-de` | value offered verbatim by the German Wiktionary entry: a Ukrainian translation listed under the selected dictionary sense, or gender, plural and verb forms |
| `ru-pivot` | Ukrainian word offered by Russian Wiktionary for a Russian translation listed under the selected dictionary sense of the German entry |
| `ai` | written by a model; carries `ai_family` and `ai_model` |
| `curated` | a choice among values the dictionary lists (the Perfekt auxiliary when several are listed) |

A word offered only under another dictionary sense, or by no dictionary, is
`ai`. Validation fails on any key field without provenance.

## Commands

Run from the repository root.

```powershell
# Fetch the Wiktionary extracts into the cache (about 450 requests, throttled; about 10 minutes) and write a fresh inventory.
# The cache is a download cache and is not committed; compare the output with the packaged file.
uv run python -m delearn.lexicon build --cache data/lexical-cache --output data/lexical-rebuild/inventory.json
uv run python -m delearn.lexicon validate --inventory data/lexical-rebuild/inventory.json

# Check the packaged inventory against the bank (lemma set, one sense per bank item and lemma, article/gender,
# auxiliary of the bank's Perfekt units, blank values, provenance).
uv run python -m delearn.lexicon validate

# Fields per provenance, usable sense-translation pairs per direction, lemmas without any translation.
uv run python -m delearn.lexicon report
```

`build` refuses an existing output file before fetching anything; pass a fresh
`--output`, and to replace the packaged file move the old one away first. Tests: `uv run pytest tests/unit/test_lexicon.py -q`.

## Translation bank

`src/delearn/data/translation-bank.json` holds one-slot typing tasks built from the
inventory by `delearn.translation`, without any network or model call. A sense gives
up to two tasks, one per direction, each on its own meaning unit.

- Ukrainian to German is served only when the Ukrainian prompt is dictionary-sourced
  (provenance other than `ai`). The key is the lemma: a noun without the article, a verb as
  the infinitive with `sich` when the sense is reflexive. Prepositions and cases are not asked.
- German to Ukrainian is served only when at least one Ukrainian answer is dictionary-sourced.
  The German form shown is the construction when a dictionary wrote it. A construction written
  by a model is shortened by rule (a trailing governed preposition and case are dropped) or by
  an entry of `src/delearn/data/translation-curation.json`, which may only keep words of the
  construction and quotes the de.wiktionary line that shows the form; a sense that needs a
  form and has neither stops the build.
- Senses that are grammar functions, not vocabulary (`werden#passive-auxiliary`), are excluded
  through an explicit `exclude` marker in the curation file.
- No two tasks of one direction share a prompt (Ukrainian prompts after the comparison rule below,
  German forms by letter case); colliding senses are all excluded and listed in the report.

```powershell
uv run python -m delearn.translation report     # served senses per direction, exclusions per reason
uv run python -m delearn.translation validate   # packaged bank equals a fresh build and passes the registry checks
uv run python -m delearn.translation build --output data/translation-bank.json   # refuses to overwrite
```

Two builds give identical bytes. Answer checking:

| answer | rule |
|---|---|
| Ukrainian to German | compared exactly after Unicode NFC and trimming; a leading `der`/`die`/`das` before a noun is ignored for scoring, and the feedback shows the noun with its article. German capitalization is strict |
| German to Ukrainian | compared after `uk_text_v1`: NFC, letter case, the apostrophes `'` `’` `ʼ` read as `'`, outer spaces and final `. , ; : ! ? …` removed. A change to the rule needs a new id |
| dictionary-sourced answer | success, credit weight 1 |
| answer found only among model-written translations | neutral: no credit, no blame; the feedback says the dictionary does not confirm it |
| anything else, and "don't know" | failure, weight 1 |
| empty answer | abstention, neutral (as for grammar tasks) |

A translation answer yields one evidence atom for its meaning unit and no grammar
feature atoms.

## Limits

- A Ukrainian to German task accepts one German answer; a synonym counts as a failure.
- The check does not normalize doubled inner spaces and treats German capitalization strictly.
- Only senses with a dictionary-sourced prompt or answer become tasks; most
  Ukrainian prompts and many constructions are model-written, so far fewer senses are
  served in the Ukrainian to German direction than in the other.

- Ukrainian prompts and constructions written by the model are not reviewed by
  a native speaker.
- Senses follow the bank sentences, so a meaning the bank never uses is not
  recorded (for example `abfahren` only as driving along a route).
