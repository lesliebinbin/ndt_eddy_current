# NDT eddy current project handoff

Work from this project root. The user works with PyTorch, Lightning and Ultralytics YOLO and prefers `uv run python` and `uv add`. Ask before system package installation. The current milestone is data access and verification. Wait for a task before training, changing the blueprint or choosing a model.

1. Read [the data reference](references/fer.md), [Magnifi / Eddyfi research](references/magnifi.md) and `.agents/skills/fer-inspection/SKILL.md`. The original Magnifi hypothesis remains relevant for future imports. The supplied FER recordings are from Russell Ferroscope 308 / Adept Pro 3.4.0.
2. Run `uv run --no-project --with numpy --with h5py python scripts/check_data.py`. This avoids syncing the large Torch/CUDA scaffold. Expected: 338 pulls and 166853 frames.
3. Use `src/my_pytorch_extension/fer.py` for raw input or `data/trial/inspection.h5` for convenient arrays. The template package name is intentional for now. `main.py`, `add.cu`, `README.org` and the original test are template examples, not FER tooling.
4. Read [LanceDB ingestion](references/lancedb.md). `mise run fer_to_lance_db --src data/raw --project "RFT trial" --output outputs/database/absolute` imports only the four absolute channels recursively. Both viewers use project → immediate parent folder → fer. Keep private namespaces and paths out of logs.

Keep all code under this project. Treat `data/` as a private read-only snapshot; never commit, upload, overwrite or log client records. Write derived work under `outputs/`. If the snapshot is absent, request the local copy. No external data download is needed. Keep `data/` and `outputs/` ignored. Do not infer negative labels from an empty database or make safety judgments from these research signals.

The previous trial source was removed before handoff. The FER reader was reconstructed and checked against saved arrays; the previous figure and HDF5 generators are not included. Preserve the snapshot as a regression fixture. If asked to build a training pipeline, start with a CPU Dataset, retain flags and metadata, and group related pulls/windows before splitting. No model, train/test split or preprocessing policy has been chosen.
