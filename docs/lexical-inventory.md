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

## Lexical facts and the lexical bank

`src/delearn/data/lexical-facts.json` holds what the inventory does not: per lemma the form
variants and every form token of the German Wiktionary entry (so a real form is never offered as a
wrong option) and the auxiliaries the entry lists; per verb sense the governed preposition and
case of its construction with preposition prompts that are wrong for it, and, for the six verbs
whose entry lists both `haben` and `sein`, the auxiliary of the sense. It pins the SHA-256 of the
inventory (line ends normalized), so the inventory file stays byte-identical and the translation
bank keeps its pin. `src/delearn/data/lexical-frames.json` is the curation behind it: the not-accepted
prepositions (written by `claude-sonnet-5-5`, provenance `ai`, a fixed-case key keeps fixed-case
foils and a two-way key two-way ones) and the auxiliary of each sense with its justification.

```powershell
uv run python -m delearn.lexicon facts --cache data/lexical-cache --output data/lexical-rebuild/facts.json   # refuses to overwrite
```

`src/delearn/data/lexical-bank.json` is built from the inventory and the facts by
`delearn.lexical`, without any network or model call, and two builds give identical bytes.
Each entry is a valid item for its anchor slot (choice or typing) and may carry a task of
one or two slots with a composite certificate:

| shape | unit | choice presentation | typing key |
|---|---|---|---|
| `gender` | `gender.v1` | der / die / das | the article |
| `plural` | `plural.v1` | the key and three forms written by rule | the plural |
| `aux` | `aux.v1`, or `aux.<sense>.v1` for a sense of a verb listing both | hat / ist | `hat` or `ist` |
| `part2`, `praet` | `part2.v1`, `praet.v1` | the key and three forms written by rule | the form |
| `frame` | `frame.<sense>.v1` | preposition (and, for a two-way preposition, case) | the preposition |
| `article_noun` | meaning unit plus `gender.v1` | meaning among four lemmas, then the article | the lemma, then the article |
| `verb_frame` | meaning unit plus `frame.<sense>.v1` | meaning, `sich` or not, then preposition (and case) | the lemma, then the preposition |

A wrong option exists only with a certificate that `delearn.lexical.options.verify_option`
recomputes from the certificate's own evidence: another value of a closed domain, a form that
a rule writes and the dictionary does not list, a preposition from the not-accepted list of the
key's class, or a lemma of the same part of speech with disjoint dictionary-sourced translations.
The composite certificate records the leak checks of the whole task and is verified again when
a bank entry is loaded: the key of an asked slot is not visible in the sentence, in the typing text
or in the options of the other slot; a noun whose ending settles its gender is not asked for it;
the meaning slot of a verb always carries the `sich` control and of a noun never; the case control
exists exactly for a two-way preposition and all prepositions of a slot are two-way or all fixed-case;
at most two slots, the second depending on the first. A noun, verb or sense that cannot be served
is excluded with a named reason and listed by the report.

A Ukrainian prompt that a model wrote (provenance `ai`) is used for a task only if a judge of
another model family accepted it. `src/delearn/data/lexical-judgements.json` holds the verdicts per sense: the judged
prompt text (repeated, so an edited prompt is no longer covered by an old verdict), the verb construction a frame
is read from, the verdict on the frame and one verdict per not-accepted preposition. A rejected prompt excludes
the sense from the two-slot tasks (`prompt_rejected_by_judge`), a rejected preposition is never offered as a wrong
option, a rejected frame is not served. The meaning options of a task still need dictionary translations of the
other lemmas, so a verb whose lemma has none is excluded (`no_dictionary_translation`). The packaged bank has 43
`article_noun` tasks (33 with a dictionary prompt, 10 with a judged prompt) and 7 `verb_frame` tasks, all with
judged prompts; the report lists the other senses with their reason. The build only reads the judgements and checks that each covers the prompt and construction the inventory now
has, that every frame has a verdict, that a frame's construction was not written by the judge's family and
agrees in provenance with the construction judged, and that the judge's family did not write the text it judged.

The task for the auxiliary of one sense (`aux.<sense>.v1`) shows the Ukrainian prompt of that sense. When that prompt was written by a model, the task is built only with an accepted verdict of the sense
(`prompt_not_judged` without one, `prompt_rejected_by_judge` with a rejection); a dictionary prompt needs none.
`excluded_units` in the judgements file names units whose fact depends on the sense, not on the lemma (the plural of
`Bank`, the auxiliary of `einziehen`), with a reason and sources. Such a unit gets no plain task and is not attached to
a meaning task (`sense_dependent_fact`). The instruction of a verb meaning slot is one text for every verb on a
stacked setup, so it never tells whether the verb is reflexive; a task whose attached fact belongs to another lemma or
sense is refused by the leak check.

```powershell
uv run python -m delearn.lexical report     # tasks per shape and mode, exclusions per reason, units per kind, auxiliary checks
uv run python -m delearn.lexical validate   # packaged bank equals a fresh build and passes the registry and leak checks
uv run python -m delearn.lexical build --output data/lexical-bank.json   # refuses to overwrite
```

Tests: `uv run pytest tests/unit/test_lexical_bank.py tests/unit/test_lexical_leak.py -q`.

## Topics

Translation and lexical tasks take their topics from `src/delearn/data/lexical-topics.json`, one row per lemma (207 lemmas: the
inventory and the five extra nouns of `lexical-extra-nouns.json`). A row holds one or more of the twelve DTZ fields
(`work`, `finance`, `media`, `authorities`, `education`, `shopping`, `lessons`, `job_search`, `children`, `housing`,
`mobility`, `health`), or exactly `general` for an everyday word that no field claims (34 lemmas, such as `Stadt` or
`Frühstück`). The topics were assigned per lemma by meaning, not read off the grammar sentences the lemma occurs in: two
independent model raters (`claude-sonnet-5-5` and `claude-haiku-5-5`, family `anthropic`) rated each lemma against the
twelve fields, and their disagreements were resolved in a third review. The file records this in its `reason`
and `raters` fields; it is a judgement, not a measurement.

Every sense and every task of a lemma has the lemma's topics, so all the units a gate or a two-slot task joins (a frame
and its meaning, a preterite and its auxiliary) share them. The `bank_items` of a sense no longer play a role in topics.
A lemma without a row stops both builds (`<lemma>: no row in lexical-topics.json`), and the topics written in
`lexical-extra-nouns.json` must equal the table's. After editing the table, rebuild the three packaged banks
(`translation`, `lexical`, `lexical --profile extra`; the task ids do not change, the topics and their hashes do) and
set up the model and the learner database again.

A session with a topic filter serves only tasks tagged with a chosen topic, so `general` tasks appear only in a
session without a topic filter, or when `general` is chosen explicitly. The badge of a task in such a session shows the
first chosen topic the task carries, otherwise the task's first topic.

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
