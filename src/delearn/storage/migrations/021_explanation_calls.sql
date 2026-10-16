ALTER TABLE generation_calls RENAME TO generation_calls_old;
CREATE TABLE generation_calls (
    call_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES generation_jobs(job_id),
    logical_id TEXT NOT NULL,
    component TEXT NOT NULL CHECK(component IN ('context','judge','explanation')),
    candidate_number INTEGER NOT NULL CHECK(candidate_number BETWEEN 1 AND 2),
    repair INTEGER NOT NULL CHECK(repair IN (0,1)),
    liability INTEGER NOT NULL CHECK(liability>=0),
    status TEXT NOT NULL CHECK(status IN ('active','resolved','unresolved')),
    request_json TEXT NOT NULL,
    record_json TEXT,
    UNIQUE(job_id,component,candidate_number,repair)
);
INSERT INTO generation_calls SELECT * FROM generation_calls_old;
DROP TABLE generation_calls_old;
CREATE TABLE app_explanations (
    answer_id TEXT PRIMARY KEY REFERENCES answers(answer_id),
    job_id TEXT NOT NULL UNIQUE REFERENCES generation_jobs(job_id),
    body TEXT CHECK(body IS NULL OR json_valid(body))
);
