CREATE TABLE app_item_authors (
    item_id TEXT NOT NULL, revision INTEGER NOT NULL,
    author TEXT,
    PRIMARY KEY(item_id,revision),
    FOREIGN KEY(item_id,revision) REFERENCES items(item_id,revision)
);
CREATE TABLE app_item_verdicts (
    verdict_id TEXT PRIMARY KEY,
    item_id TEXT NOT NULL, revision INTEGER NOT NULL,
    judge_identity TEXT NOT NULL,
    result TEXT NOT NULL CHECK(result IN ('pass','fail','abstain','error')),
    reason_codes TEXT NOT NULL CHECK(json_valid(reason_codes)),
    llm_call_id TEXT,
    content_sha256 TEXT NOT NULL,
    recorded_at_ms INTEGER NOT NULL CHECK(recorded_at_ms >= 0),
    FOREIGN KEY(item_id,revision) REFERENCES items(item_id,revision)
);
CREATE INDEX app_item_verdicts_item ON app_item_verdicts(item_id,revision);
CREATE TABLE app_presentation_permission (
    presentation_id TEXT PRIMARY KEY REFERENCES presentations(presentation_id),
    permission TEXT NOT NULL CHECK(permission IN ('ready','unjudged'))
);
CREATE TRIGGER app_item_authors_no_update BEFORE UPDATE ON app_item_authors BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_item_authors_no_delete BEFORE DELETE ON app_item_authors BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_item_verdicts_no_update BEFORE UPDATE ON app_item_verdicts BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_item_verdicts_no_delete BEFORE DELETE ON app_item_verdicts BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_presentation_permission_no_update BEFORE UPDATE ON app_presentation_permission BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_presentation_permission_no_delete BEFORE DELETE ON app_presentation_permission BEGIN SELECT RAISE(ABORT,'append-only record'); END;
