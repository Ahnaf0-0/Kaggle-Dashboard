# Training status page

Public status page for the skin-lesion review training jobs.

`trainstat` (Rust, `src/main.rs`) does all the work:

- `trainstat serve` - local dashboard on http://127.0.0.1:8765 (lab PC, keys from `~/.kaggle/<member>/`)
- `trainstat publish` - lab PC writes `site/data/jobs.json` + `local.json`, commits and pushes
- `trainstat check` - GitHub Actions asks Kaggle for each kernel state

Build: `cargo build --release` (binary: `target/release/trainstat`).

- `.github/workflows/status.yml` runs every 15 min (and on every push): `trainstat check` asks Kaggle for each
  member's kernel state using the `<MEMBER>_KAGGLE` secrets (passed to trainstat as `KAGGLE_JSON_<MEMBER>`), then the `site/` folder is deployed to GitHub Pages.
- `site/data/jobs.json` and `site/data/local.json` are pushed by the lab PC
  (`trainstat publish`). When the lab PC is off they stay at their last values.

No API keys are stored in this repo or written to the page.
