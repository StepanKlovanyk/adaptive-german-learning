CREATE TABLE items (
    item_id TEXT NOT NULL, revision INTEGER NOT NULL CHECK(revision >= 1),
    resource_hash TEXT NOT NULL, contract_hash TEXT NOT NULL,
    body TEXT NOT NULL CHECK(json_valid(body)),
    exercise TEXT NOT NULL CHECK(json_valid(exercise)),
    PRIMARY KEY(item_id, revision)
);
CREATE TABLE active_items (
    item_id TEXT PRIMARY KEY, revision INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('ready','pending','quarantined','retired')),
    FOREIGN KEY(item_id, revision) REFERENCES items(item_id, revision)
);
CREATE TABLE scheduler_decisions (
    decision_id TEXT PRIMARY KEY, body TEXT NOT NULL CHECK(json_valid(body))
);
CREATE TABLE presentations (
    presentation_id TEXT PRIMARY KEY,
    item_id TEXT NOT NULL, revision INTEGER NOT NULL,
    decision_id TEXT NOT NULL REFERENCES scheduler_decisions(decision_id),
    body TEXT NOT NULL CHECK(json_valid(body)),
    FOREIGN KEY(item_id, revision) REFERENCES items(item_id, revision)
);
CREATE TABLE presentation_status (
    presentation_id TEXT PRIMARY KEY REFERENCES presentations(presentation_id),
    status TEXT NOT NULL CHECK(status IN ('open','answered','expired','invalidated')),
    accepted_answer_id TEXT UNIQUE REFERENCES answers(answer_id), closed_at_ms INTEGER
);
CREATE TABLE answers (
    answer_id TEXT PRIMARY KEY,
    presentation_id TEXT NOT NULL REFERENCES presentations(presentation_id),
    accepted_submission INTEGER NOT NULL DEFAULT 1 CHECK(accepted_submission = 1),
    idempotency_key TEXT NOT NULL UNIQUE,
    payload_hash TEXT NOT NULL,
    body TEXT NOT NULL CHECK(json_valid(body)),
    UNIQUE(presentation_id, accepted_submission)
);
CREATE TABLE diagnoses (
    diagnosis_id TEXT PRIMARY KEY, answer_id TEXT NOT NULL UNIQUE REFERENCES answers(answer_id),
    body TEXT NOT NULL CHECK(json_valid(body))
);
CREATE TABLE events (
    sequence INTEGER PRIMARY KEY CHECK(sequence >= 1), event_id TEXT NOT NULL UNIQUE,
    answer_id TEXT NOT NULL REFERENCES answers(answer_id),
    diagnosis_id TEXT REFERENCES diagnoses(diagnosis_id),
    kind TEXT NOT NULL CHECK(kind IN ('answer_scored','feedback_received','evidence_voided')),
    supersedes_event_id TEXT UNIQUE REFERENCES events(event_id),
    previous_event_hash TEXT, event_hash TEXT NOT NULL UNIQUE,
    body TEXT NOT NULL CHECK(json_valid(body))
);
CREATE UNIQUE INDEX one_scored_event_per_answer ON events(answer_id) WHERE kind = 'answer_scored';
CREATE UNIQUE INDEX one_feedback_event_per_answer ON events(answer_id) WHERE kind = 'feedback_received';
CREATE TABLE checkpoints (
    sequence INTEGER PRIMARY KEY REFERENCES events(sequence),
    event_prefix_hash TEXT NOT NULL REFERENCES events(event_hash),
    state_hash TEXT NOT NULL,
    projection_version TEXT NOT NULL,
    body TEXT NOT NULL CHECK(json_valid(body))
);
CREATE TABLE llm_calls (
    call_id TEXT PRIMARY KEY, logical_request_id TEXT NOT NULL, attempt_number INTEGER NOT NULL,
    body TEXT NOT NULL CHECK(json_valid(body)), UNIQUE(logical_request_id, attempt_number)
);
CREATE TABLE records (
    family TEXT NOT NULL, record_id TEXT NOT NULL, body TEXT NOT NULL CHECK(json_valid(body)),
    PRIMARY KEY(family, record_id)
);
CREATE UNIQUE INDEX one_model_checkpoint_per_sequence ON records(json_extract(body, '$.last_event_sequence')) WHERE family = 'ModelState';
CREATE TABLE reservations (
    reservation_id TEXT PRIMARY KEY, logical_request_id TEXT NOT NULL UNIQUE,
    maximum_usd REAL NOT NULL CHECK(maximum_usd >= 0),
    status TEXT NOT NULL CHECK(status IN ('reserved','settled','released')),
    accrued_usd REAL CHECK(accrued_usd >= 0),
    body TEXT NOT NULL CHECK(json_valid(body))
);
