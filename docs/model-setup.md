# Install the local recall predictor

The app never downloads weights or fits on learner answers at startup. Model setup
copies three authenticated files from a frozen selected `hlr_history` fit and the
all-validation temperature artifact, validates their arrays, and writes a private
predictor configuration and a hash receipt. Existing output directories are
refused. No research input or output belongs in Git.

## Produce or locate the inputs

If you already ran the documented [recall experiment](../README.md#causal-features-and-validation-selection)
and [exploratory calibration](../README.md#post-hoc-calibration-analysis-exploratory),
set `APP_MODEL_SOURCE` to `<fit-run>/models/hlr_history` and
`APP_CALIBRATORS` to `<calibration-run>/all_validation_calibrators.json`.
These are local paths in your shell, not checked-in machine-specific configuration.
The artifacts are not bundled and there is no unauthenticated weight download.

For a fresh checkout without those artifacts, follow the README's resource
acquisition, audit/resolution, preparation, fitting, independent verification,
frozen evaluation and calibration commands in order. Calibration reads saved
validation predictions; it does not refit the HLR coefficients. The full research
pipeline has additional data, registration and independent-review prerequisites;
`setup-model` does not bypass them or claim to replace them with synthetic fits.

After building `data/processed/app-bank.json` with the bank command:

```powershell
uv run dlab app setup-model --model-dir $env:APP_MODEL_SOURCE --calibrators $env:APP_CALIBRATORS --bank data/processed/app-bank.json --output data/models/app
$env:APP_PREDICTOR_CONFIG = 'data/models/app/predictor.json'
```

The default requires `hlr_history`, an accepted optimizer record, selected-on-
validation status, exact coefficient/index hashes, the complete validation-panel
support (1,438 users and 141,861 rows), and the frozen map
`T=2.5030548448775112`. It rejects a different map rather than silently choosing a
new engineering default. The source JSON spells the temperature
`2.503054844877511`; that decimal and the documented product literal parse to the
same float64 value. Setup accepts only numerical agreement within `1e-15`,
authenticates the original map bytes and records the source and configured values.
The map's `parameter` is inverse temperature; the app
receives `temperature`, not that inverse. `setup.json` records the model JSON,
coefficient/index, complete calibration artifact, bank and unit-encoding hashes,
as well as the deployed predictor identity. No test-set metric is computed.

## Optional sign-bounded model

The frozen `hlr_history` is an unconstrained regression, and its coefficients let one more correct answer *shorten* the
believed half-life: `lemma_success` is strongly negative and the lemma's history count grows with every answer (the
app model has `unit_success` +0.43, `lemma_success` -0.88 and `lemma_failure` -0.87). The monotone variant,
`hlr_history_monotone`, uses the same features fitted under sign bounds: success-history coefficients in [0, 20],
failure-history coefficients in [-20, 0], the rest in [-20, 20]. A wholly correct answer then never shortens a half-life
and a wholly wrong one never lengthens it. A partly right answer updates each history with its own sign: a right
sub-choice inside a wrong slot can lengthen the half-life through its feature history, and a wrong anchor shortens the
attached unit through the shared lemma history even when the attached slot was right.

It is produced from the frozen E1 features. Training users fit the coefficients, validation users select the
regularization (the same grid as E1) and fit one temperature for all validation users; test rows are never opened:

```powershell
uv run dlab app fit-monotone-model --data-dir runs/e1-german-data --output data/models/hlr_history_monotone
uv run dlab app setup-model --model-dir data/models/hlr_history_monotone --calibrators data/models/hlr_history_monotone/temperature.json --bank data/processed/app-bank.json --output data/models/app-monotone
```

The output directory has the same layout as an E1 model directory plus `temperature.json` (the temperature map with the
hash of the model it was fitted for) and `fit.json` (candidates, selection and the sign rule). `setup-model` checks this
pair against its own recorded hashes instead of the frozen default: the map must name the model's `model.json` hash and
the coefficients must respect the sign bounds. The pair `hlr_history` with the frozen `T=2.5030548448775112` is checked
exactly as before. The registered E1 protocol, its numbers and the frozen default setup are unchanged; the monotone model
is an exploratory alternative, and its temperature is a validation fit, not evaluated app calibration.

## Stacked lexical tasks

A learner can get one-slot and two-slot lexical tasks (a meaning with its article or with its preposition, in
choice or typing) only on a setup of the second learning policy. `setup-model --stacked` writes it into the
predictor configuration (`learning_policy`, absent for the default policy, so the default setup file is unchanged)
and requires a bank whose catalog covers the units of every slot:

```powershell
uv run python -m delearn.app_setup.bank_bundle --general src/delearn/data/dtz-bank.json --translation --lexical --output data/processed/app-lexical-bank.json
uv run dlab app setup-model --model-dir data/models/hlr_history_monotone --calibrators data/models/hlr_history_monotone/temperature.json --bank data/processed/app-lexical-bank.json --stacked --output data/models/app-stacked
```

Then point `APP_PREDICTOR_CONFIG` at the new model directory and `APP_DB` at a new database (and set `APP_SECRET`), and
run `uv run dlab app init --db <database>`, `uv run dlab app import-bank --from-file data/processed/app-lexical-bank.json` and
`uv run dlab app serve` as in [application](application.md). The database is marked with its policy at the first start: every event of a stacked database records the credit policy
and, for a scored answer, the modes in which each slot was presented, and state replay reproduces it exactly, a
void included. The old policy refuses a stacked database and the stacked policy refuses a database with events of the
old one, so the two never mix; migration 023 only adds the tables of the two-slot task records, existing rows are not
touched. Prerequisites between slots are data (`delearn.lexical.gates`): a verb frame needs the meaning of that
sense introduced earlier, a Präteritum task needs the auxiliary and the Partizip II introduced earlier; a prerequisite
needs to have been introduced, not proven. A frame is also not offered together with the meaning it waits for in the
same task: the meaning is introduced first. A stacked setup accepts the lexical kinds in the `skills` of a session and
lists them in `/scope/parse`; the original setup refuses them with `invalid_request` as before.

## Unit mapping and limits

The bank is the canonical unit catalog. Every material/key/certificate is checked
before setup. Contradictory definitions of one unit are rejected. The default
encoding deliberately does **not** guess training lexeme coordinates from a
German surface string. Unmapped lexical effects are zero. Lemma aggregates remain
those explicitly defined by the app's canonical host identity.

For known unit-slot values assessed by the bank, only exact supported gender,
case, number, person, infinitive and participle correspondences are mapped to the
training morphology vocabulary. The meanings come from the vendored lexeme
reference and the sourced tag revision in `configs/duolingo-tags-v2.json`.
Unassessed facts, unknown slot values, ambiguous tense/mood compounds and
auxiliary conventions are not inferred. The receipt identifies this conservative
mapping policy. A reviewed explicit JSON array of `UnitEncoding` records can be
supplied with `--encodings`; it must cover the exact same unit definitions.

The transform is `sigmoid(logit(p)/T)`. This is a product engineering default,
not independently evaluated app calibration, a human-learning effect, or a change
to the original frozen experiment's classification. Transfer from corpus-derived
units and weighted app evidence to the training population is an assumption.
Changing the bank's unit catalog requires a new model setup and, for an existing
learning database, an explicit migration/replay; startup rejects silent predictor
changes. Keep the generated model directory and configuration private/local.
