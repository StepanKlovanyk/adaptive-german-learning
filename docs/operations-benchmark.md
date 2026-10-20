# Local operational benchmark

Run from a clean, committed checkout after `uv sync --locked`:

```powershell
$env:APP_LLM_MODE = 'off'
uv run python experiments/operations/benchmark.py --out runs/operations-local
```

This **one command** measures the local backend and SQLite, exercises hard-exit
recovery, and generates raw evidence and plots. It downloads nothing, requires no
model weights, bank, provider key, LanguageTool service or browser, and makes no
paid calls. It explicitly sets inference off in itself and every child process
and removes inherited credential-like variables. HTTP is only to the dedicated
loopback address `127.0.170.1:21401`; clients bypass environment proxies. Override
`--host`/`--port` only within the script's dedicated loopback range and port range.
All started servers are stopped in `finally`, including on failure.

Use a **new** `--out` directory for each execution; existing directories are
refused. `runs/` is ignored by Git. Never commit machine-specific results or
SQLite databases. An external results directory is also supported. For an
editable environment pointing at a different checkout, first set `PYTHONPATH`
to this checkout's `src` and root, joined with the platform path separator.
The script also selects its own checkout explicitly for all workers.

## Fixed workload and measurement boundaries

Defaults: seed **2718**, **3 repetitions**, concurrent-client levels **1, 2, 4,
8**, **28 learning actions per level per repetition**, and **20 isolated storage
submissions per repetition**. These are an authored operational protocol, not a
registered human experiment. No numeric load or performance target was specified
by the application; these explicit defaults define the reproducible local load.
Record other machine activity when interpreting comparisons. Do not run the full
test suite or another benchmark simultaneously with a measured run.

### HTTP and scaling

- Use the committed seven-skill authored integration bank and predictor from
  `tests/e2e/support.py` and `tests/diagnosis_cases.py`, with real dictionary
  diagnosis, distractor certificates, scheduler, reducer and SQLite transactions.
  Fixture validator passes are declarations, not external linguistic validation.
- Each repetition/load level gets a fresh database, bank and empty learner state.
  There is one uvicorn process and one shared SQLite database: concurrency means
  overlapping local tabs/sessions, **not** independent learners or server workers.
- Before server launch, create 28 sessions: two sessions per skill/format pair,
  using all seven skills and both typing and certified multiple choice. The seed
  fixes their shuffled order. UUIDs/choice aliases and real timestamps remain
  intentionally nondeterministic; workload and checks, not wall times or IDs,
  are reproducible.
- **Cold readiness** is parent wall time from launching a fresh interpreter until
  the first successful authenticated `/readiness` response. It includes Python
  imports, fixture predictor reconstruction, application initialization/replay,
  TCP/server startup and polling (10 ms polling resolution). Database creation,
  bank import and session provisioning are excluded. OS caches are not flushed:
  this is process-cold, not disk-cold. `/health` then warms the HTTP connection.
- In the **next phase**, fetch `/sessions/{id}/next` for all precreated sessions
  at the selected concurrency, reserving real new presentations. Only then run
  the **answer/ack phase** at that concurrency. This avoids advancing the clock
  or fabricating due reviews after the small catalog is introduced. It is not a
  continuous human learning session.
- Alternate correct/incorrect answers by the seeded session index. Send accepted
  text or a certified wrong choice as appropriate (the lexically first wrong
  option by text, independent of randomized aliases/order). Each answer is followed by
  feedback acknowledgement, with no user think time and zero reported active
  duration. Real server/client clocks validate those synthetic timing payloads.
- HTTP latency is `perf_counter_ns` around each complete client request and JSON
  decode: local TCP, middleware/authentication, request handling, dictionary
  diagnosis (answers), SQLite commit and response serialization are included.
  Worker queue wait before a request starts is excluded from per-request latency.
- Phase throughput uses wall time from submitting the workload to receiving all
  results; scheduling/queueing and contention are included, worker creation and
  session provisioning excluded. Report next **requests/s**, answer+ack **completed
  actions/s**, and answer+ack **requests/s** (two requests/action). Do not add
  endpoint latencies and call their inverse sustained throughput.
- A shared thread-safe HTTP client uses persistent connections. The endpoint
  sample count per level is 28 x 3 = 84 for each of next, answer and ack. Cold
  readiness has 3 samples per level. Each level has 3 independent throughput
  observations; the plot shows median and min–max across repetitions.
- Unexpected HTTP statuses fail the run rather than disappearing from latency
  denominators. Each trial verifies full replay and exact counts: 28 answers,
  28 diagnoses, 56 events and 56 application checkpoints. There are no automatic
  HTTP retries and no dropped error samples.

### Isolated durable event storage

For each of 20 samples/repetition, initialize a new authored storage fixture
(`delearn.storage.probes.initialize`) outside the timer. Time `Store.submit`
through its return: validation, evidence credit, the answer/diagnosis/event and
checkpoint transaction, and SQLite commit are included. Dictionary diagnosis,
HTTP, application-specific projections and fixture initialization are excluded.
Check one durable event afterwards. This reports **storage submission service
latency**, not sustained write throughput or a production history-size curve.
HTTP answer timing above includes the application's additional projections.

### Repeated recovery

For each of five operations (session creation, next, answer, feedback ack and
item flag), execute an unbroken control to enumerate observed SQL boundaries.
Use `tests/e2e/crash_worker.py`: stop a fresh worker with `os._exit(87)` immediately
before every observed BEGIN/write/COMMIT boundary and at the lost-response
boundary. SQLite trace callbacks run **before** the labelled statement, so a
COMMIT boundary is not a claim that the transaction already committed. Repeated
trigger traces are coalesced by the existing worker. The final RESPONSE boundary
is after the operation returned. Repeat **every position three times**, each on
a fresh SQLite backup of the corresponding pre-operation database.

For each killed process, launch a fresh interpreter to open/replay the database,
resume or inspect the interrupted operation, and verify replay, integrity and
foreign keys. Record parent wall time from recovery-process launch through
successful verification/exit, plus child initialization, retry and verification
service times. The parent number includes Python/fixture imports and process
startup/shutdown. It excludes crash injection, outage detection, operator delay
and backup creation; it is **not** time to restore a browser or an HTTP server.
Cold HTTP readiness is measured separately above.

Answer and ack are retried twice with the same request identity and must yield
one answer or one ack event. Next must return one persisted presentation on
repetition. Flagging must preserve the two-event stream and replay. Session
creation has **no idempotency key**: inspect whether zero or one additional
session committed, do not retry it or claim exactly-once creation. The raw trace
retains the number and label of every killed position. This is process crash
recovery, not power-loss/storage-device durability, network recovery or a bound
on all possible interleavings. The databases are intentionally tiny.

## Evidence and reporting

- `result.json`: commit and dirty flag, SHA-256 source/fixture/lock inventory,
  fixed configuration, anonymous CPU/core/RAM/OS/Python/package/SQLite description,
  UTC times, raw endpoint/storage/recovery samples, counts and limitations.
  It records no user name, host name, local source/output path or credential.
- `summary.md`: endpoint p50/p95 with repetition ranges, throughput/cold-start
  medians and min–max, isolated storage latency, and per-operation recovery counts
  and spread, all computed directly from raw samples.
- `backend-scaling.png`: phase throughput versus concurrent clients (median with
  repetition min–max) and warm endpoint empirical latency CDFs, with load levels
  pooled only in the explicitly labelled CDF panel.
- `recovery.png`: per-operation distribution across all positions/repetitions.
- `manifest.json`: SHA-256 of every generated result artifact (excluding itself).
- Subdirectories: trial databases, server logs, recovery contexts, SQL traces,
  and fresh-process recovery results. These are raw, ignored outputs.

The result is usable only after `complete: true`; a partial JSON is retained
on failure. Source provenance must match before and after measurement. A dirty
run can support development, but cite a **clean committed** run. To cite latency,
use linear empirical p50 and p95 with sample counts, per-repetition values and
min–max spread. These are descriptive statistics, **not confidence intervals**.
Compare runs only with workload, commit, machine and timing boundaries stated.
There is no pass/fail performance threshold and no fabricated target.

## Deliberately unmeasured

Provider latency/throughput and provider latency plots cannot be measured with
inference off; replay or a local stub would not substitute for them. Paid
context generation and an external LanguageTool service are likewise outside
this run. The authored seven-item bank is available locally without external
artifacts; a production/large-bank sweep, long event-history scaling, multiple
server processes, independent-learner scaling and human learning outcomes are
not established. A qualified production bank and fitted model would be separate
inputs to a separately specified workload; this protocol never silently presents
the fixture as that deployment.
