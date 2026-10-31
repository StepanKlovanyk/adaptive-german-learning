CREATE TABLE app_tasks (
    item_id TEXT NOT NULL, revision INTEGER NOT NULL,
    body TEXT NOT NULL CHECK(json_valid(body)),
    PRIMARY KEY(item_id,revision),
    FOREIGN KEY(item_id,revision) REFERENCES items(item_id,revision)
);
CREATE TABLE app_task_presentations (
    presentation_id TEXT PRIMARY KEY REFERENCES presentations(presentation_id),
    task_id TEXT NOT NULL,
    modes TEXT NOT NULL CHECK(json_valid(modes)),
    controls TEXT NOT NULL CHECK(json_valid(controls))
);
CREATE TABLE app_task_answers (
    answer_id TEXT PRIMARY KEY REFERENCES answers(answer_id),
    body TEXT NOT NULL CHECK(json_valid(body))
);
CREATE TRIGGER app_tasks_no_update BEFORE UPDATE ON app_tasks BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_tasks_no_delete BEFORE DELETE ON app_tasks BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_task_presentations_no_update BEFORE UPDATE ON app_task_presentations BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_task_presentations_no_delete BEFORE DELETE ON app_task_presentations BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_task_answers_no_update BEFORE UPDATE ON app_task_answers BEGIN SELECT RAISE(ABORT,'append-only record'); END;
CREATE TRIGGER app_task_answers_no_delete BEFORE DELETE ON app_task_answers BEGIN SELECT RAISE(ABORT,'append-only record'); END;
