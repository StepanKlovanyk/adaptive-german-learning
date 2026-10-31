# Local learning backend

The FastAPI application connects the dictionary checker, conservative credit,
learning reducer, constrained scheduler, bank and portable completion client.
It is a **single local user** service, not an Internet-facing deployment. The
same-origin static learner UI is included; no provider adapter is included. All learner messages and explanation templates
are Ukrainian. German forms and stable protocol codes remain unchanged.

## Setup and startup

Run from the repository root:

```powershell
uv sync --locked
uv run dlab app init --db runs/app.sqlite
uv run pytest -q
uv run dlab app self-test --restart-at-each-boundary --run app-e2e
uv run dlab verify app --run app-e2e
```

For the packaged work bank and the frozen recall default, follow the README's
ordered [startup recipe](../README.md#run-the-local-learning-app),
[bank builder](bank-setup.md) and [model installer](model-setup.md). Bank building
writes directly to the configured app database. The packaged bank instead needs
export, model setup and import into a fresh database, in that order. Fitted model
weights and calibration artifacts remain external prerequisites.

`init` only creates/migrates SQLite; it does not fabricate a bank, resource license
or fitted predictor. Use a local disk, not a network/synchronized database. WAL,
foreign keys, full synchronous writes and a five-second busy timeout are enabled.
The self-test needs the source checkout and development dependencies. Its outputs,
including temporary databases and exact killed positions, stay under ignored
`runs/`. Run IDs cannot be reused.

Before serving, set these process environment variables (the program does not
automatically load `.env`):

- `APP_SECRET`: a randomly generated local secret, at least 32 ASCII characters.
  Generate it privately with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
- `APP_DB`: database filename, default `runs/app.sqlite`.
- `APP_PREDICTOR_CONFIG`: private/local JSON matching `PredictorConfig`.
- Optionally `APP_SERVE_UNJUDGED`: `1` serves tasks that no judge of another model
  family has accepted yet (see [Trust and certification](#trust-and-certification));
  empty or `0` (the default) holds them back. Any other value is rejected.
- Optionally `APP_ALLOWED_ORIGINS`: comma-separated exact trusted origins for the
  request-origin guard. This is not a CORS grant. The included browser UI is served
  directly at `/`; no development/reverse proxy is needed. Cross-origin browser
  preflight support is not implemented. No wildcard CORS is enabled.

`configs/predictor.example.json` is a **template**, not runnable weights: replace
the zero model hash and supply the reviewed `UnitEncoding` catalog. The model
folder must contain authenticated `model.json`, `coefficients.npy` and
`feature_indices.npy` from a frozen accepted fit. Encodings explicitly map each
canonical unit to optional training lexeme/lemma/tag coordinates. Missing mappings
contribute zero, not inferred morphology. Artifacts and mappings remain local.

The engineering default is the frozen **hlr_history** fit with
`logit_temperature`, `T=2.5030548448775112`, from the all-validation-user calibration
fit. The transform is `sigmoid(logit(p)/T)` and due times invert it. This is an
explicit product configuration, **not** evidence of app calibration, educational
benefit or successful scientific deployment qualification. The post hoc analysis
does not reverse the original uncalibrated experiment's conclusion. Both the model
family and calibration can be explicitly changed in configuration. The complete
model, mapping and calibration identify the persisted predictor; an existing
event stream cannot silently switch to a different one.

Admit a trusted local `BankBundle` (array field `entries`, each containing `item`,
`exercise`, `material`) and start:

```powershell
uv run dlab app import-bank --from-file data/processed/app-bank.json
uv run dlab app replay
uv run dlab app serve --port 8000
```

The server binds **127.0.0.1**, one worker, and disables access logs and interactive
API documentation. Supply `Authorization: Bearer <local application secret>` on
every API request except `/health`, or enter it privately at the browser login
form to receive a purpose-bound HttpOnly, SameSite=Strict cookie. `/`, `/static/`
and `/ui/login` are public. Public static GETs, including `/` and `/static/`,
are served even on cross-site requests. The secret is not a provider credential. Never
put either secret in a URL, browser bundle, committed config or log. Origin and
`Sec-Fetch-Site` checks cover unsafe methods (including `POST /ui/login`) and the
stateful `GET /sessions/{id}/next`, which selects and reserves an exercise. They
reject an untrusted origin or `Sec-Fetch-Site: cross-site`; other safe requests
are outside this guard. Successful application responses use `Cache-Control: no-store`.
Hostnames are restricted
to loopback (and the in-memory test hostname). This is not multi-user auth or TLS.

The UI is available at **http://127.0.0.1:8000/** after the same serve command.
There is no asset build and no external font/CDN request. See [browser
interface](browser.md) for recovery, keyboard controls and browser verification.

## HTTP contracts

Every JSON input rejects extra fields. Invalid input is 422; missing records 404;
idempotency/lifecycle conflicts 409; missing auth 401; origin-guard rejection 403.
Protocol errors have `code` and a Ukrainian `message`; internal exception text and
submitted input are not echoed. All request bodies are limited to **16,384 received
bytes**, including chunked/streamed bodies, public and GET endpoints, and routes
that do not consume a body. A bounded ASGI read/replay guard returns 413 with the
same `code`/`message` shape before any handler or persistent side effect. Declared
lengths over the limit (or malformed lengths) are rejected without reading the
body; a smaller declared length never waives the received-byte check. The limit
counts encoded bytes, not Unicode code points. Application time is nonnegative
integer UTC milliseconds.

| Endpoint | Input | Successful response |
| --- | --- | --- |
| `GET /health` | none, no auth | `{status:"ok"}` |
| `GET /readiness` | auth | `{status:"ready",ready_items,predictor_artifact_sha256,inference_mode}`; `ready_items` counts the tasks that may be served under the current flag; an empty bank is operationally valid |
| `POST /sessions` | `{budget_seconds:600,skills:[],topics:[],unit_ids:[],format:"auto"}` | 201: `{id,status,reason,budget_seconds,remaining_seconds,horizon_at_ms,items_done,presentation_id,pending_feedback}` |
| `GET /sessions/{id}` | none | same session status; pending feedback survives restart |
| `GET /sessions/{id}/next` | none | 200 public exercise; 202 `{code:"content_pending",job_id,job_status,reason,message}` (reason `certify_chosen`/`certify_lookahead` while a task waits for its judge); a task served unjudged carries `unjudged:true`; 204 with reason in session status; 409 `feedback_pending` |
| `GET /sessions/{id}/summary` | none | session status plus `budget_min,items_answered,items_correct,strengthened,weakened,next_review:null,availability` |
| `POST /answers` | `Idempotency-Key` header; answer body below | immutable feedback result below |
| `GET /answers/{id}` | none | original immutable feedback result |
| `POST /feedback/{answer_id}/ack` | `{received_at_ms,elapsed_ms,interruption_ms:0}` | `{answer_id,feedback_acknowledged:true,event_sequence}` |
| `POST /answers/{id}/explanation` | no body | `{diagnosis_id,outcome,key,deterministic,explanation_uk,source,reason,call_id}` |
| `POST /bank/{id}/flag` | `{revision,reason,void_evidence:false}` | `{item_id,revision,status:"quarantined"}` |
| `GET /jobs/{id}` | none | `{job_id,status,reason}` for the durable content request |
| `POST /scope/parse` | `{text}` up to 1,000 code points | `{topics,skills,unresolved,unrecognized_fragments,allowed_topics,allowed_skills}` |
| `GET /progress` | none | `{skills,words,words_due,forecast:null,state_revision,pending_feedback_answer_ids}` |
| `POST /state/replay` | no body | `{equal:true,last_event_sequence,checkpoint_sha256}`; verification does not mutate learning |

Session format is `auto`, `type_form` or `multiple_choice`; budget is 0 through
86,400 seconds. Skill/topic names use the fixed catalogs. Scope parsing is only a
small deterministic keyword/catalog demonstration, not an evaluated intent model.
The fixed skill catalog accepts protocol IDs, displayed Ukrainian labels and a
small explicit German/Ukrainian/English alias table. For example, `Jobcenter,
more Passiv` maps to work plus passive auxiliary. Any unrecognized remainder is
returned in `unrecognized_fragments` and sets `unresolved`, including requests
with a recognized topic or skill. The browser requires correction or clearing
before creating a session. Unknown input never creates a new tag or SQL expression.

When selection stops, `availability` preserves the recorded selection constraints
together with `gain_threshold` when remaining feasible candidates fail that gate.
`new_material_blocked_count` counts distinct unseen items excluded by
`new_dose_cap`, not every unseen item in the bank. The summary explains that the
session's remaining new-material allocation cannot fit those tasks and that a
new session may select them, subject to its budget and other selection rules.
The record and model review time are saved at the stop; reads and restarts do not
recalculate them. Older saved records can omit the new count.

### Public exercise and submission

The public exercise contains the domain `Exercise` fields, plus UI conveniences:
`id`, `type` (`typed` or `multiple_choice`), Ukrainian `kind`/`instruction`,
`situation` (a topic code), `before`/`after`, `hint`, `prompt_lang`/`answer_lang`
(`de` for grammar tasks; `uk`/`de` or `de`/`uk` for the two translation directions),
`options:[{id,text}]`, `skill:{id,label,before,ci:null}` and `recall`. Translation tasks
have no `target_lemma` or `hint` (they would reveal a German answer) and no skill
propensity (`skill.before` is `null`). There is **no** accepted-answer list,
answer key, certificate, correct-choice ID or post-answer propensity in this JSON.
Choice order is randomly shuffled per presentation; all visible choice IDs are
random aliases, not private labels such as an accepted-answer identifier. Aliases,
order, format, snapshot and expiry are persisted and identical on a resumed GET.

Submit this shape:

```json
{
  "presentation_id": "copied-from-exercise",
  "exercise_id": "copied-from-exercise",
  "exercise_revision": 1,
  "kind": "text",
  "raw_text": "gegangen",
  "choice_id": null,
  "submitted_at_ms": 1001000,
  "elapsed_ms": 1000,
  "interruption_ms": 0
}
```

For `choice`, send only the visible `choice_id`; for `dont_know`, both value fields
are null. Exercise revisions are integers from 1 through `2**63 - 1`; larger
values return 422 before resource lookup. Text is at most 256 code points. Exact NFC/outer-trim normalization is
key-bound; there is no global lowercasing or spelling correction.

Answer acceptance is a separate application decision above feature diagnosis.
The UI shows correct, accepted with a spelling note, or not accepted. An unmatched
nonempty answer gives the lexical unit one failure; it affects the skill only
when feature diagnosis certifies a violated skill. Thus `gehst` for `geht` is not
accepted even when incomplete dictionary coverage prevents feature blame.
The heading says “Не зараховано”; the message says “Правильна відповідь: geht.” and “Яку саме
ознаку порушено, визначити не вдалося; навичку не змінено.”

`laeuft` for `läuft` and `DIE` for `die` count as correct with the proper spelling
shown. Umlaut/ß transliteration is checked from a licensed spelling to the input
only; `dass` does not license `daß`. Case changes are allowed only for a non-noun
form without case-significant resource evidence. `mann` for `Mann` fails only the
lexical channel with “Іменники пишуться з великої літери”. Both spelling exceptions
credit a correct answer; they do not rewrite feature diagnosis. Empty answers,
explicit don't-know and invalid items retain their prior handling.

The saved answer has nullable `acceptance:{outcome,reason_code,proper_spelling}`.
New nonempty scored answers persist this decision before the learning event in
the same transaction. Retry returns the original immutable result. Historical
answers without this field keep their original credit and replay state; no SQL
migration or historical rewriting is needed. The result's `verdict` is answer
acceptance (`correct`/`incorrect`); `acceptance` gives the three-state detail and
`feature_diagnosis` preserves the original outcome, reason and scoring flags.
The result's top-level scoring flags describe the effective learning channels.
Session correctness totals and progress use the saved answer verdict and events.

Any observed zero false-incorrect claim applies to feature diagnosis. At answer
level, a valid form absent from the key's licensed variants can still be marked
not accepted; the app does not claim to eliminate this residual risk.

`elapsed_ms` is cumulative **active** browser action time, measured with a browser
monotonic clock, including feedback at acknowledgement. `interruption_ms` is the
cumulative excluded interruption time. Both values are persisted, checked against
the server wall-duration envelope, and may not decrease at acknowledgement. The
backend validates these reports; it does not claim to independently measure human
attention or paused browser activity. No monotonic timestamp survives a restart.
An already started action may overrun its reservation/budget. Completion and its
duration adaptation happen once on acknowledgement; no new action starts in that
session while feedback is pending.

The answer result preserves prototype-oriented fields `item_id,verdict,your_answer,
accepted,filled,diagnosis:[{feature,status,note}],explanation,skill:{id,label,before,
after,ci:null}` and adds `answer_id,diagnosis_id,certain_features,certain_skills,
unit_scoreable,skill_scoreable,task_compatibility,grammaticality,facts,
features:[{feature,expected,status}],feedback_acknowledged:false,state_revision,elapsed_ms,interruption_ms,
reserved_seconds,projections`. Accepted forms are disclosed **only after scoring**.
The saved response is immutable, so a replay still says `feedback_acknowledged:false`;
use the acknowledgement response/session state for the later lifecycle status.

`features` contains one entry per assessed constraint feature, excluding
`licensed_form`. `feature` and `expected` are Ukrainian display labels (German
grammatical terms and word forms are retained). `status` is `error` only for a
member of `certain_features`; `ok` requires a correct outcome or unanimous,
non-missing matching observations saved in an exhaustively enumerated dictionary
violation for that constraint; otherwise it is `unknown`. Absence of a certified
error is not agreement. Unknown, ambiguous, invalid and explicit don't-know
responses do not fabricate feature errors. The skill-level `diagnosis` list is
unchanged. The browser uses it as a fallback for historical results with no
non-empty `features` list. Expected values are disclosed only after submission,
never in a public exercise.

The prototype's fake confidence intervals, forecasts, glosses, fixed due counts,
precomputed right/wrong state changes, blanket case-insensitive grading and public keys
are deliberately absent. Null intervals/forecasts mean unmeasured, not zero.
The seven actual skill IDs replace prototype aliases. `strengthened`/`weakened`
contain observed propensity changes, not measured causal learning effects.

## Transactions, clocks and restart

Session review backlog and the initial new-material cap use only ready material
matching the requested skills, topics and units. The original catalog scope and
filters remain saved so that missing requested content can arrive later.
Completed sessions retain their terminal status, reason and summary after the
fixed horizon. Expiry applies only to sessions that have not completed.
Stopped sessions save an `availability` receipt with the selection constraints
and earliest future model review time among matching ready units (or null).
The summary explains the applicable gate and when to check a new session. A
model due time does not guarantee an eligible task: format, budget, spacing and
gain rules still apply. Older sessions without a receipt return null.

The local content analyzer uses an explicitly annotated, confirmed `svp` particle
as positive separability evidence in joint morphology checks. It abstains when
that evidence is missing; absence of a particle does not prove inseparability.

- Diagnosis is pure and runs before the answer write lock. The transaction rechecks
  the active item/key/resource, presentation lifecycle, pinned predictor and saved
  resource digest. It atomically inserts answer, diagnosis, original evidence index,
  rich checkpoint, effective-time envelope, immutable feedback result and request
  identity, then closes the presentation. There is no network/model/analyzer call
  inside it. Same key plus identical canonical request returns the saved response;
  different content is rejected. SQLite uniqueness also prevents a second accepted
  answer under a different key.
- Session selection, decision, public exercise, random choice aliases, immutable
  prediction snapshot and open-action pointer commit together. Snapshots bind the
  committed revision, sequence, prefix hash, predictor and prediction time. Equal
  wall milliseconds are ordered by event sequence. Read-only status/progress never
  advances the stored clock. Expired fixed horizons cannot resume learning.
- Effective append time is `max(server recorded time, previous effective time)`;
  raw client/server timestamps remain on the original event. This prevents a
  server clock rollback from creating negative decay. An older client occurrence
  time is not a backdated effective append. Imported/backdated corrections need an
  explicitly ordered complete replay, not ordinary submission.
- Acknowledgement commits the no-count feedback event, exposure reset, rich
  checkpoint and session/duration completion together. Failure counts do not imply
  feedback receipt. Historical unresolved or empty responses give no count projections, but an
  acknowledged verified key can expose the unit. A repeated acknowledgement adds
  neither counts nor another completed action.
- Replacing a bank revision cancels its attached open or answered action in the
  import transaction. Reported answer time is accounted once; unreported feedback
  time is not inferred. The session can continue under ordinary scheduling rules.
  No acknowledgement or exposure is created for the superseded key. Immutable
  answer evidence stays in the journal; progress lists only actionable pending
  feedback, excluding cancelled presentations.
- An uncommitted acknowledgement at or beyond its session horizon is rejected
  with 409 inside the acknowledgement transaction. Expiry cancels the pending
  action and accounts only previously reported answer time, without a learning
  event or exposure. Retrying an acknowledgement committed before expiry still
  returns its original event, without applying it again. Status and progress reads
  project the same expiry state using the effective clock without writing to the
  database; expired feedback is no longer actionable in these views.
- Immutable results persist projection assessment/atom identities beside rich
  checkpoints, separate certain skill/primitive evidence and saved approved
  expected-target mappings. The binary
  scheduler forecast excludes `licensed_form` from categorical morphology. Replay
  uses frozen keys/rules, not a newly inferred malformed-form diagnosis.
- A flag immediately removes the revision and invalidates open presentations.
  Explicit `void_evidence:true` appends revocations and rebuilds state, preserving
  all original evidence. Merely flagging does not assert prior evidence was false.
  Flagged actions cannot expose a disputed key; reported answer time is accounted
  once and the session can continue. A flag is not a reapproval mechanism.
- Existing legacy events without application effective-time envelopes are rejected,
  not silently imported. Predictor/catalog changes likewise require an explicit
  migration/replay. Restart verifies both learning and evidence-index replay.

This implementation favors inspectable correctness over large-scale performance:
it reloads the frozen key inventory and stores full rich checkpoints. No constant-
time answer-write, large-bank latency, human learning or production coverage claim
is established by the small software controls.

## Trust and certification

Every task carries a serving permission derived from its stage results, its
authors and the verdicts of independent judges. It is never stored as a free
field:

- `quarantined`: the task is quarantined or flagged, a stage failed, or a judge
  rejected it. It is never served.
- `ready`: the deterministic stages passed and either no model wrote the task, or
  a passing judge of a known model family different from the family of every
  author exists.
- `unjudged`: everything else, including a task whose author or judge family is
  unknown. Unknown identities never count as different. One exception: a task
  that the generation service built (it names its generator call) and whose
  build-time judge stage passed with a known judge stays `ready` when the bank no
  longer records the generator, since that service refuses a judge of its
  generator's family.

Model families come from the identity prefix (`gpt-` is `openai`, `deepseek-` is
`deepseek`, `claude-` is `anthropic`; a leading `provider/` is ignored). The author of
a task is, in order: the author declared at import, the expected model of the
generation call that wrote it, the packaged generator record of an LLM-written
bank, or the recorded annotator models of the lexical inventory. Human-written
packaged tasks have no author and are `ready` once their deterministic stages passed.
The packaged banks all map to `ready` without a changed key:

```powershell
uv run dlab app permission-report
uv run dlab app serving-report --db runs/app.sqlite
```

`permission-report` lists, per packaged bank, one row per entry (item, revision,
permission, author or null), the model-written count, the count per permission and
a digest of the keys (item, revision, contract hash). `serving-report` counts what a
database presented, by permission, and gives a verdict: `clean`, `served_unjudged`,
or `unknown` when some presentations carry no permission record (a database that
predates the record), since then nothing can be said about what was served.

With `APP_SERVE_UNJUDGED` off, `next` never presents an unjudged task. With it on
the task is served and the browser marks it "Без незалежної перевірки" on the task
and on its feedback. Each presentation records the permission it was served with.
The permission is checked again when an open presentation is resumed: if it is no
longer servable (the flag was switched off, or a judge rejected the task), the
presentation is withdrawn as for a learner flag and the planner chooses again. A
learner flag quarantines the task like any other. The storage method
`Store.present` applies the same gate and refuses an unjudged task unless
`serve_unjudged=True` is passed.

When unjudged tasks fall in the session scope, `next` queues a certification job
for the planner's top candidates (the chosen one and up to two more) through the
content-job queue. If the chosen task is unjudged and the flag is off, the answer
is 202 with that job; otherwise the next servable task is chosen. The worker
(`work-content`) judges them with the configured `judge` route:

- a judge of the same family as an author, or of an unknown family, is refused
  before any call (`judge_family_matches_author`, `judge_family_unknown`,
  `author_unknown`, `author_family_unknown`), as is a task kind without a judge
  (`no_judge_for_kind`). A job that no judge could ever finish (unknown author or
  author family, or a kind without a judge) is never queued: the task stays
  unjudged, is left out while the flag is off, and a session never waits on it;
- a passing verdict certifies that revision, a failing one quarantines it, and an
  abstention or provider error leaves it unjudged;
- a job exists once per revision, and a revision written by one family is never
  certified by that family, even when its predecessor was.

Tasks written outside the application are imported with their author:

```powershell
uv run dlab app import-tasks --from-jsonl data/processed/new-tasks.jsonl
```

Each line holds `item`, `exercise`, `material`, an optional `author` (a known model
identity) and optional `fixed_argument_facts`. The item arrives as `validating` with
no stage results. The import runs the contract, analyzer and LanguageTool stages
(local LanguageTool, see `--languagetool-url`), leaves the judge for the worker,
and writes all lines or none. Without an author the task stays unjudged for good.
A task of a kind that has no judge (translation, lexical) is refused with
`no_judge_for_kind` when it names an author. Importing a revision again is accepted
only with the same author; another author is refused with `author_conflict`.

## Content worker and explanations

`next` never runs generation synchronously. It creates one durable request for its
exact scope and returns 202. Inspect `/jobs/{id}`. An explicit single worker drains
queued requests with the existing bounded bank/corpus/generation cascade:

```powershell
uv run dlab app work-content --config data/processed/app-content.json --mode off
```

The worker config extends the generation config with `targets`, `materials`
(target-ID to `Material` JSON map), `corpus` and `reserved_ids` local filenames.
It retains `cap_usd,generator,judge,languagetool_policy,languagetool_url`.
Targets, slot facts, dictionary/coverage/rule artifacts and resource licenses are
operator-reviewed inputs, never an LLM-created curriculum. A `Material` contains
`cells,manifest_sha256,licenses,enumeration,rules,certificates`. No imported partial
dictionary automatically gains an enumeration certificate.

The worker binds the trusted target tuple to the candidate context, obtains current
certified choices (or typing fallback) **before** the full cascade, and publishes
private resources and the ready item in the same transaction. spaCy, local
LanguageTool and a distinct-family judge still have to pass. A generic generation
bank item without diagnosis materials is not app-ready. Interrupted requests remain
pending and do not silently receive another retry tree. One worker process owns
the queue; parallel workers are not supported. Pending jobs require explicit
operator investigation/new target allocation, not repeated user polling/spending.
The packaged work-topic bank supports prepared sessions with inference off and
no worker. Export its 44 entries with `uv run python -m delearn.app_setup.bank_bundle --output <bundle.json>`
and follow the ordered README setup. The retained general bank remains external;
combine it using `--general <general-bank.json>` before model setup and import.
The optional bundled DTZ bank adds 365 entries across twelve fields and seven
skills. Pass `--general src/delearn/data/dtz-bank.json` to that export command
to produce a combined 409-entry bundle, then use that same bundle for model
setup and one import into a fresh database. Its independent editorial review
remains pending; see [DTZ bank installation](bank-setup.md#install-the-additional-dtz-bank).
The prepared passive expansion includes plural present and singular/plural past
auxiliary forms, with explicit Ukrainian time/person/number/mood instructions.
New targets assess auxiliary, person and number; isolated time or mood mismatches
conservatively abstain. Its reviewed regeneration inputs and finite-slot
coverage limits are described in [bank setup](bank-setup.md#regenerate-the-additional-passive-forms).
The predictor catalog must cover all imported units. A worker is needed to produce
further content when supported ready items are exhausted or another scope is
requested. The explicit
`app build-bank` command compiles dictionary-bound curriculum targets, applies
the full cascade and exports private materials; see [bank setup](bank-setup.md).

For optional explanations set `APP_LLM_CONFIG` to JSON with `cap_usd` and an
`explanation` object following the documented generation `Route` schema. It uses
the same integer-micro-USD budget and physical-call ledger as generation; caps
must agree. `APP_LLM_MODE` defaults to `off`; `record`/`replay_only` also need a
private `APP_LLM_CACHE`. The only completion endpoint is configured by
`LLM_BASE_URL`/`LLM_API_KEY`. No provider route, OAuth or secret is bundled.
One request means one physical upstream attempt; hidden endpoint retries must be
disabled. No transport retry, one schema repair at most, no repair of a repair.

Prose must echo the diagnosis ID, use only supplied fact IDs, declare Ukrainian,
include the exact authoritative key and pass basic contradiction/language checks.
These checks **cannot prove semantic faithfulness or fully identify language**.
The deterministic Ukrainian facts are always shown separately: outcome/key,
assessed expected values quoted from frozen constraints with source-cell links,
and, when present, the exact source-bound malformed-form rule with its saved hash.
Templates describe only the scoped construction, not a general grammar diagnosis.
A timeout, disabled inference, cache miss, unknown usage, bad schema or detectable
contradiction never changes grading or learning. Each answer has one durable
explanation job; a lost/interrupted request does not automatically spend again.

An explicitly authorized live smoke command, **not part of offline acceptance**:

```powershell
$env:APP_LLM_MODE = 'record'
uv run dlab app live-smoke --answer-id <new-scored-answer-id> --confirm-live
```

Supply real frozen endpoint/route/tariff bounds, private cache and application
configuration first. Use an answer without an existing explanation job. Inspect
its durable call record and retained liabilities. A live smoke is not a generation
quality evaluation, and no live-provider smoke is claimed by offline tests.

## Evidence boundary

The default suite uses real SQLite, production diagnosis/credit/replay/scheduler,
the actual pinned analyzer for the worker control, and authored transport/LT
responses. Explanation protocol recordings are produced from clearly authored
responses, then replayed in a cloned saved-answer database with dispatch forbidden.
They are **not prior-live recordings** or model-quality evidence. No external
LanguageTool server or live provider is exercised by these application controls.

The hard-restart suite kills worker processes with `os._exit` at every observed
SQL write/BEGIN/COMMIT position and after completion before response delivery for
session creation, presentation selection, answer commit, acknowledgement and
quarantine/revocation. Each database is reopened, the operation retried where
appropriate, and exact event/count/session accounting and full replay checked.
These are actual unclosed-connection exits, not raised exceptions. The self-test
saves the exact boundary counts. Separate generation tests cover publication and
unknown-usage interruption safety. In-memory ASGI transport makes no HTTP network
request; Windows asyncio uses only its private loopback wakeup socket pair.
