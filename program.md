# autoresearch

This is an experiment to have the LLM do its own research.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, dataloader, evaluation. Do not modify.
   - `train.py` — the file you modify. Optimized for multi-variable satellite prediction.
   - `visualize_satellites.py` — for plotting results. Update if architecture changes.
4. **Verify data exists**: Check that `data/satellite_data.pt` exists.
5. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs for a **fixed time budget of 5 minutes**. Launch it as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only training file you edit. MLP, Residual Blocks, Activations, Schedulers, Fourier features, Embedding dims, etc.
- Modify `visualize_satellites.py` — **Only if you change the model architecture**. The `SatelliteRegressor` in `visualize_satellites.py` MUST always match the one in `train.py`.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only.
- Install new packages or add dependencies.

**Goal**: Minimize `val_loss`.

## The experiment loop

LOOP FOREVER:

1. **Plan & Hack**: Tune `train.py` with an experimental idea (and `visualize_satellites.py` if architecture changed).
2. **Commit**: `git commit -am "exp[N]: [desc]"`
3. **Run**: `uv run train.py > run.log 2>&1`
4. **Plot**: **ALWAYS** run plotting at the end of every experiment: `uv run visualize_satellites.py --id [N]` where [N] is the experiment number.
5. **Evaluate**: Read `val_loss` from `run.log`.
6. **Log**: Record in `results.tsv`.
7. **Advance/Reset**:
   - If `val_loss` improved: Merge branch into `master` (and update `progress.png` via `uv run analysis.py`).
   - If not improved: `git checkout master && git reset --hard HEAD`.

**NEVER STOP**: Once the loop begins, do NOT pause or ask the human for permission. Continue indefinitely until manually stopped.
