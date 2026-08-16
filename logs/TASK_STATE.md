# West Africa Climate Project — Task State Log (updated Aug 16, 2026)

## Deployment: RESOLVED (GitHub push GH013)

The repository is now live at https://github.com/Akin-Tunde/west-africa-climate with a clean two-commit history on `main`.

The GH013 push rejections that blocked deployment across several sessions were caused by the account-level **"Block command line pushes that expose my email"** setting. The commits produced in the earlier session were authored with `Akin-Tunde@users.noreply.github.com` (matching the username capitalization), but GitHub's private noreply address matching requires the exact lowercase form `akin-tunde@users.noreply.github.com`. Every push carrying those commits was therefore declined, even on new branches, while single commits with the correct author identity were accepted on the same repositories. The fix was to squash the entire project into a clean history authored with the correct lowercase noreply email and to push it from a fresh local clone.

The local repository at `/home/ubuntu/west-africa-climate` is now synced to the remote `main`. Stray test branches were deleted from the remote. Two leftover repositories (`Ryde9ja-com/west-africa-climate-org` and `Akin-Tunde/fresh-test-push`) could not be deleted with the provided token (missing admin scopes) but contain no sensitive content and are harmless.

## Repository contents (verified on the remote)

The remote tree contains `README.md` (results-first documentation), `LICENSE` (MIT, Akin Tunde), `requirements.txt` (pinned Cartopy 0.24.1 / Matplotlib 3.10.0), `run_notebooks.sh`, and `.gitignore` at the root; all six analysis notebooks in both `.py` and `.ipynb` form under `notebooks/`; all eleven research figures under `figures/`; and the shared modules and data download scripts under `src/` (including `wac_config.py`, `wac_plot.py`, `wac_stats.py`, `wac_load.py`, the CHIRPS/CRU/OISST/NCEP downloaders, `subset_ncep.py`, and `py2ipynb.py`).

## Data status

The raw data (~8.6 GB: CHIRPS, CRU, OISST, NCEP) is deliberately not committed to Git in accordance with `.gitignore`. The download scripts in `src/` re-fetch everything on demand, and the notebooks write intermediate arrays to `data/processed/` (also ignored).

## Remaining TODO

Package the project as a ZIP archive (excluding raw data) for final delivery to the user.
