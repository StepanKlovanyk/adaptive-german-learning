CREATE TRIGGER active_items_no_replace BEFORE INSERT ON active_items
WHEN EXISTS (SELECT 1 FROM active_items WHERE item_id=NEW.item_id)
BEGIN SELECT RAISE(ABORT, 'active revision cannot be replaced'); END;
CREATE TRIGGER active_items_monotonic BEFORE UPDATE ON active_items
WHEN NEW.item_id<>OLD.item_id OR NEW.revision<OLD.revision
BEGIN SELECT RAISE(ABORT, 'active revision cannot decrease or change identity'); END;
CREATE TRIGGER active_items_no_delete BEFORE DELETE ON active_items
BEGIN SELECT RAISE(ABORT, 'active revision cannot be erased'); END;
CREATE TRIGGER active_items_no_reapproval BEFORE UPDATE ON active_items
WHEN NEW.revision=OLD.revision AND NEW.status='ready' AND OLD.status<>'ready'
BEGIN SELECT RAISE(ABORT, 'active revision needs a new validated revision to become ready'); END;
