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
