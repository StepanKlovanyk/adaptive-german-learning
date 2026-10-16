CREATE TABLE generation_jobs (
    job_id TEXT PRIMARY KEY,
    cohort TEXT NOT NULL,
    target_hash TEXT NOT NULL,
    target_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('queued','leased','ready','pending','quarantined')),
    lease_owner TEXT,
    lease_until_ms INTEGER,
    candidates_used INTEGER NOT NULL DEFAULT 0 CHECK(candidates_used BETWEEN 0 AND 2),
    corpus_hit INTEGER NOT NULL DEFAULT 0,
    retrieval_attempted INTEGER NOT NULL DEFAULT 0,
    result_item_id TEXT,
    result_item_revision INTEGER,
    reason TEXT,
    FOREIGN KEY(result_item_id,result_item_revision) REFERENCES items(item_id,revision),
    CHECK(status<>'ready' OR (result_item_id IS NOT NULL AND result_item_revision IS NOT NULL)),
    CHECK((status='leased') = (lease_owner IS NOT NULL)),
    CHECK((lease_owner IS NULL) = (lease_until_ms IS NULL))
);
CREATE INDEX generation_jobs_cohort ON generation_jobs(cohort,status);
CREATE TABLE generation_budget (
    id INTEGER PRIMARY KEY CHECK(id=1),
    cap INTEGER NOT NULL CHECK(cap>=0),
    accrued INTEGER NOT NULL DEFAULT 0 CHECK(accrued>=0)
);
CREATE TABLE generation_reservations (
    job_id TEXT PRIMARY KEY REFERENCES generation_jobs(job_id),
    unspent INTEGER NOT NULL CHECK(unspent>=0)
);
CREATE TABLE generation_calls (
    call_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES generation_jobs(job_id),
    logical_id TEXT NOT NULL,
    component TEXT NOT NULL CHECK(component IN ('context','judge')),
    candidate_number INTEGER NOT NULL CHECK(candidate_number BETWEEN 1 AND 2),
    repair INTEGER NOT NULL CHECK(repair IN (0,1)),
    liability INTEGER NOT NULL CHECK(liability>=0),
    status TEXT NOT NULL CHECK(status IN ('active','resolved','unresolved')),
    request_json TEXT NOT NULL,
    record_json TEXT,
    UNIQUE(job_id,component,candidate_number,repair)
);
CREATE TABLE generation_evidence (
    job_id TEXT NOT NULL REFERENCES generation_jobs(job_id),
    candidate_id TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY(job_id,candidate_id)
);
CREATE TRIGGER generation_evidence_no_update BEFORE UPDATE ON generation_evidence BEGIN SELECT RAISE(ABORT,'append-only evidence'); END;
CREATE TRIGGER generation_evidence_no_delete BEFORE DELETE ON generation_evidence BEGIN SELECT RAISE(ABORT,'append-only evidence'); END;
