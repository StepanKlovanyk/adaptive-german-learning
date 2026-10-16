CREATE TABLE app_checkpoints (
    sequence INTEGER PRIMARY KEY CHECK(sequence >= 0),
    body TEXT NOT NULL CHECK(json_valid(body))
);
CREATE TABLE app_effective_events (
    sequence INTEGER PRIMARY KEY REFERENCES events(sequence),
    effective_at_ms INTEGER NOT NULL CHECK(effective_at_ms >= 0)
);
CREATE TABLE app_materials (
    item_id TEXT NOT NULL, revision INTEGER NOT NULL,
    body TEXT NOT NULL CHECK(json_valid(body)),
    PRIMARY KEY(item_id,revision),
    FOREIGN KEY(item_id,revision) REFERENCES items(item_id,revision)
);
CREATE TABLE app_sessions (
    session_id TEXT PRIMARY KEY, body TEXT NOT NULL CHECK(json_valid(body)),
    status TEXT NOT NULL, reason TEXT, open_presentation_id TEXT
);
CREATE TABLE app_presentations (
    presentation_id TEXT PRIMARY KEY REFERENCES presentations(presentation_id),
    session_id TEXT NOT NULL REFERENCES app_sessions(session_id),
    exercise TEXT NOT NULL CHECK(json_valid(exercise)),
    selection TEXT NOT NULL CHECK(json_valid(selection)),
    snapshot TEXT NOT NULL CHECK(json_valid(snapshot)),
    material_sha256 TEXT NOT NULL
);
CREATE TABLE app_results (
    answer_id TEXT PRIMARY KEY REFERENCES answers(answer_id),
    body TEXT NOT NULL CHECK(json_valid(body))
);
CREATE TABLE app_requests (
    request_key TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL,
    answer_id TEXT NOT NULL UNIQUE REFERENCES answers(answer_id)
);
CREATE TABLE app_content_jobs (
    job_id TEXT PRIMARY KEY, scope_sha256 TEXT NOT NULL UNIQUE,
    body TEXT NOT NULL CHECK(json_valid(body)),
    status TEXT NOT NULL, reason TEXT
);
CREATE TABLE app_flags (
    flag_id TEXT PRIMARY KEY, item_id TEXT NOT NULL, revision INTEGER NOT NULL,
    reason TEXT NOT NULL, recorded_at_ms INTEGER NOT NULL,
    FOREIGN KEY(item_id,revision) REFERENCES items(item_id,revision)
);
CREATE INDEX app_session_presentations ON app_presentations(session_id);
CREATE INDEX bank_skill_unit ON items(json_extract(body,'$.target_skill'), json_extract(body,'$.answer_key.target_units[0].unit_id'));
CREATE TRIGGER app_checkpoints_no_update BEFORE UPDATE ON app_checkpoints BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_checkpoints_no_delete BEFORE DELETE ON app_checkpoints BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_effective_events_no_update BEFORE UPDATE ON app_effective_events BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_effective_events_no_delete BEFORE DELETE ON app_effective_events BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_materials_no_update BEFORE UPDATE ON app_materials BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_materials_no_delete BEFORE DELETE ON app_materials BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_presentations_no_update BEFORE UPDATE ON app_presentations BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_presentations_no_delete BEFORE DELETE ON app_presentations BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_results_no_update BEFORE UPDATE ON app_results BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_results_no_delete BEFORE DELETE ON app_results BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_requests_no_update BEFORE UPDATE ON app_requests BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_requests_no_delete BEFORE DELETE ON app_requests BEGIN SELECT RAISE(ABORT,'append-only record'); END;
