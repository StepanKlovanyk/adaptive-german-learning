CREATE TRIGGER items_no_replace BEFORE INSERT ON items
WHEN EXISTS (SELECT 1 FROM items WHERE item_id=NEW.item_id AND revision=NEW.revision)
BEGIN SELECT RAISE(ABORT, 'append-only record'); END;
CREATE TRIGGER scheduler_decisions_no_replace BEFORE INSERT ON scheduler_decisions
WHEN EXISTS (SELECT 1 FROM scheduler_decisions WHERE decision_id=NEW.decision_id)
BEGIN SELECT RAISE(ABORT, 'append-only record'); END;
CREATE TRIGGER presentations_no_replace BEFORE INSERT ON presentations
WHEN EXISTS (SELECT 1 FROM presentations WHERE presentation_id=NEW.presentation_id)
BEGIN SELECT RAISE(ABORT, 'append-only record'); END;
CREATE TRIGGER answers_no_replace BEFORE INSERT ON answers
WHEN EXISTS (SELECT 1 FROM answers WHERE answer_id=NEW.answer_id OR idempotency_key=NEW.idempotency_key
    OR (presentation_id=NEW.presentation_id AND accepted_submission=NEW.accepted_submission))
BEGIN SELECT RAISE(ABORT, 'append-only record'); END;
CREATE TRIGGER diagnoses_no_replace BEFORE INSERT ON diagnoses
WHEN EXISTS (SELECT 1 FROM diagnoses WHERE diagnosis_id=NEW.diagnosis_id OR answer_id=NEW.answer_id)
BEGIN SELECT RAISE(ABORT, 'append-only record'); END;
CREATE TRIGGER events_no_replace BEFORE INSERT ON events
WHEN EXISTS (SELECT 1 FROM events WHERE sequence=NEW.sequence OR event_id=NEW.event_id
    OR event_hash=NEW.event_hash OR supersedes_event_id=NEW.supersedes_event_id
    OR (answer_id=NEW.answer_id AND kind=NEW.kind AND NEW.kind IN ('answer_scored','feedback_received')))
BEGIN SELECT RAISE(ABORT, 'append-only record'); END;
CREATE TRIGGER checkpoints_no_replace BEFORE INSERT ON checkpoints
WHEN EXISTS (SELECT 1 FROM checkpoints WHERE sequence=NEW.sequence)
BEGIN SELECT RAISE(ABORT, 'append-only record'); END;
CREATE TRIGGER llm_calls_no_replace BEFORE INSERT ON llm_calls
WHEN EXISTS (SELECT 1 FROM llm_calls WHERE call_id=NEW.call_id
    OR (logical_request_id=NEW.logical_request_id AND attempt_number=NEW.attempt_number))
BEGIN SELECT RAISE(ABORT, 'append-only record'); END;
CREATE TRIGGER records_no_replace BEFORE INSERT ON records
WHEN EXISTS (SELECT 1 FROM records WHERE (family=NEW.family AND record_id=NEW.record_id)
    OR (family='ModelState' AND NEW.family='ModelState'
        AND json_extract(body,'$.last_event_sequence')=json_extract(NEW.body,'$.last_event_sequence')))
BEGIN SELECT RAISE(ABORT, 'append-only record'); END;
