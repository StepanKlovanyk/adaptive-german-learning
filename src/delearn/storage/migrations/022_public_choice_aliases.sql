ALTER TABLE app_presentations ADD COLUMN choice_map TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(choice_map));
