# autoresearch

This is an experiment to have the LLM do its own research.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**:
   - `README.md` — repository context.
   - `sats/train.py` — the file you modify. Optimized for multi-variable satellite prediction.
   - `sats/visualize_satellites.py` — for plotting results. Update if architecture changes.
4. **Verify data exists**: Check that `sats/data/satellite_data.pt` exists.
5. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs for a **fixed time budget of 5 minutes**. Launch it from the `sats/` directory: `cd sats && uv run train.py`.

**What you CAN do:**
- Modify `sats/train.py` — this is the only training file you edit. MLP, Residual Blocks, Activations, Schedulers, Fourier features, Embedding dims, etc.
- Modify `sats/visualize_satellites.py` — **Only if you change the model architecture**. The `SatelliteRegressor` in `visualize_satellites.py` MUST always match the one in `train.py`.

**What you CANNOT do:**
- Modify `pinns/` directory. It is out of scope for this task.
- Install new packages or add dependencies.

**Goal**: Minimize `val_loss`.

## The experiment loop

LOOP FOREVER:

1. **Plan & Hack**: Tune `sats/train.py` with an experimental idea (and `sats/visualize_satellites.py` if architecture changed).
2. **Commit**: `git commit -am "exp[N]: [desc]"`
3. **Run**: `cd sats && uv run train.py > run.log 2>&1`
4. **Plot**: **ALWAYS** run plotting at the end of every experiment: `cd sats && uv run visualize_satellites.py --id [N]` where [N] is the experiment number.
5. **Evaluate**: Read `sats/run.log`.
6. **Log**: Record in `sats/results.tsv`.
7. **Advance/Reset**:
   - If `val_loss` improved: Merge branch into `master` (and update `sats/progress.png` via `cd sats && uv run analysis.py`).
   - If not improved: `git checkout master && git reset --hard HEAD`.

**NEVER STOP**: Once the loop begins, do NOT pause or ask the human for permission. Continue indefinitely until manually stopped.
