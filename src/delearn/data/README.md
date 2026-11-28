# Packaged exercise banks

`work-bank.json` contains 44 work-topic entries and is the default export.
Import it through the documented bank export, model setup and fresh-database
import procedure. The adjacent
`work-bank.provenance.json` records the validation versions, editorial exclusions,
scope and limitations.

`dtz-bank.json` adds 365 entries across twelve DTZ fields and seven skills:
`authorities`, `work`, `job_search`, `education`, `finance`, `children`,
`shopping`, `health`, `media`, `mobility`, `lessons` and `housing`.
It contains 185 Tatoeba and 180 generated entries, with 283 typing and 82
multiple-choice tasks. Its adjacent `dtz-bank.provenance.json` records the
subset hash, per-item attribution and automated validation evidence. Independent
editorial review remains pending. Neither bank is held-out evaluation data.

To export the combined 409-entry bank from the repository root:

```powershell
uv run python -m delearn.app_setup.bank_bundle --general src/delearn/data/dtz-bank.json --output data/processed/app-dtz-bank.json
```

Use that same bundle for model setup and a single import into a fresh database,
following [bank installation](../../../docs/bank-setup.md#install-the-additional-dtz-bank).
Fitted predictor and calibration artifacts remain external prerequisites.

Dictionary-derived material is redistributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each source record
retains its Wiktionary contributors attribution, source URL, extraction release,
record reference and artifact hash. The original source offers
`CC-BY-SA-4.0 OR GFDL-1.2-or-later`; this distribution selects CC BY-SA 4.0.
Only the narrow forms and facts needed for the exercises are included, together
with their normalized representations and grammatical-rule bindings. No full
dictionary dump is included.

The 187 retained Tatoeba sentences preserve their authors, sentence URLs and source
licenses in the items and exercises. Their attribution and licenses remain applicable;
see [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/).
Generated contexts are identified separately from corpus sentences. Authored
article and construction rules retain their IDS grammis source URLs.

Editorial review of the work bank is AI-assisted and excludes unsuitable automatic admissions.
It is not a human-expert review or a measured linguistic accuracy claim. Regenerate
with the complete checks and review procedure in [bank setup](../../../docs/bank-setup.md).

`lexical-inventory.json` is derived from German and Russian Wiktionary extracts and the
hand-written `lexical-curation.json`; it is redistributed under CC BY-SA 4.0 and each
key field records its provenance. See [lexical inventory](../../../docs/lexical-inventory.md).

`translation-bank.json` holds 204 typing tasks (Ukrainian to German and German to Ukrainian) built
from the lexical inventory by `uv run python -m delearn.translation build`; `translation-curation.json`
lists the few display forms and the one grammar-function exclusion that a rule cannot derive.
See [translation bank](../../../docs/lexical-inventory.md#translation-bank).

`lexical-bank.json` holds the one-slot and two-slot lexical tasks built from the lexical inventory and
`lexical-judgements.json` by `python -m delearn.lexical build`; `uv run python -m delearn.lexical validate`
checks that the packaged file equals a fresh build. `lexical-judgements.json` holds the
verdicts of a judge model on model-written Ukrainian prompts, frames and not-accepted prepositions, with the
judged text repeated. Both carry inventory-derived text and, like the inventory, are redistributed under
CC BY-SA 4.0, as is `translation-bank.json`. See [lexical inventory](../../../docs/lexical-inventory.md).

`lexical-topics.json` holds the topics of each lexical and translation lemma: one or more of the twelve DTZ fields, or
`general`. Two independent model raters assigned them per lemma by meaning and a third review resolved their disagreements; the file's
`reason` and `raters` say how. The translation and lexical builds read it, and a lemma without a row stops them. See
[topics](../../../docs/lexical-inventory.md#topics).

`verb-government.json` lists verbs that govern a preposition whose case a preposition cell would otherwise decide by the spatial
rule (`denken an`, `warten auf`); `generation.checks.GovernmentCheck` and the bank gate use it to refuse such sentences in those
cells. Each pair cites the German Wiktionary entry of the verb (`https://de.wiktionary.org/wiki/<verb>`) and one line of that
entry that shows the construction; `verb_forms` lists the single-word forms from the inflection table of the same entries. The
entry texts were retrieved on 2026-10-31. The content is from Wiktionary contributors and is redistributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (the source offers `CC-BY-SA-4.0 OR GFDL-1.2-or-later`;
this file selects CC BY-SA 4.0). No DWDS or Duden text is used.
