# Lexical inventory

A data-only inventory for the 202 noun and verb lemmas of the packaged DTZ bank
(`entry.item.answer_key.target_units[*].lemma` with `form.pos` NOUN or VERB). It
is built and validated here; no learning, generation or web code reads it yet.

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

## Limits

- Ukrainian prompts and constructions written by the model are not reviewed by
  a native speaker.
- Senses follow the bank sentences, so a meaning the bank never uses is not
  recorded (for example `abfahren` only as driving along a route).
