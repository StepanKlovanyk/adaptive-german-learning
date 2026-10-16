CREATE TRIGGER active_items_ready_insert_guard BEFORE INSERT ON active_items
WHEN NEW.status='ready' AND NOT EXISTS (
    SELECT 1 FROM items WHERE item_id=NEW.item_id AND revision=NEW.revision
    AND json_extract(body,'$.status')='ready'
    AND json_array_length(body,'$.answer_key.target_units')=1
)
BEGIN SELECT RAISE(ABORT, 'ready requires exactly one validated target unit'); END;
CREATE TRIGGER active_items_ready_update_guard BEFORE UPDATE ON active_items
WHEN NEW.status='ready' AND NOT EXISTS (
    SELECT 1 FROM items WHERE item_id=NEW.item_id AND revision=NEW.revision
    AND json_extract(body,'$.status')='ready'
    AND json_array_length(body,'$.answer_key.target_units')=1
)
BEGIN SELECT RAISE(ABORT, 'ready requires exactly one validated target unit'); END;
