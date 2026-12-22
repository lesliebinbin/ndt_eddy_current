# Local FER archive

```sh
mise run fer_to_lance_db --src data/raw --project "RFT trial" --output outputs/database/absolute
mise run fers db --verify --input data/raw --project "RFT trial" --output outputs/database/absolute
mise run fers db --stats
mise run fers db --tree
```

Choose a directory under `outputs/`. Stats, tree and viewers default to `outputs/database/absolute`. Use a fresh destination for four-channel imports. The older `outputs/database/projects` contains six channels and remains viewable. Tree aliases identifiers for privacy. Keep the database local and private.

The importer recursively finds `.fer` files case-insensitively. The only namespaces are the explicit project name and each file’s immediate parent folder name. `fer` is the table. No report fields or higher directories are inferred. For example `root/area/Third Pass Front/sample.fer` becomes `RFT trial → Third Pass Front → fer`. Files directly in the input directory use that directory’s name. Identical parent names anywhere in the same project share one table. Unsupported characters such as spaces are escaped reversibly; use `namespace_id` for native lookups and `display_name` for the original names.

Each row preserves source relative path, SHA-256, original record and tube metadata, inclusive gates, recorded status, length, int16 X/Y [L,4,2] and uint8 flags [L]. Only Abs1 and Abs2 at 40 and 80 Hz are stored, in source order. Use FER or HDF5 for exact recorded Diff. Unrecorded entries have empty arrays. Identify rows by source and record ID within a scan. Builds compare every retained field against fresh decoding, skip identical tables and refuse conflicts. Each scan is written separately; after a failure verify the whole project. Use a distinct project for revised inputs.

Both `mise run fers vis --basic` and `mise run fers vis --clustering` take a database folder, project and scan. They open `fer` automatically. Earlier seven-level archives require reimport into a fresh directory. The current snapshot has four scans, 338 pulls, 166853 frames and 152 unrecorded entries.
