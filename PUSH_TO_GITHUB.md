# Pushing this to GitHub

Everything is staged and checked. Three steps, all run by you — your GitHub
credentials are yours, and I do not handle them.

## 1. Put your real repository name into the download links

The links in `SAMPLE_IMAGES.md` currently point at a placeholder. Regenerate
them once you know your repo:

```bash
cd ~/Downloads/sarvision-repo
python3 scripts/build_download_links.py YOUR-USERNAME/YOUR-REPO main
```

Until you do this, the 530 download links will 404.

## 2. Create the repository and push

```bash
cd ~/Downloads/sarvision-repo
git init -b main
git add .
git status            # read this before committing
git commit -m "SARVision: SAR land-cover classification with flood extent mapping"
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git
git push -u origin main
```

If GitHub asks for a password, use a **personal access token**, not your
account password — github.com/settings/tokens.

## 3. Attach the trained model as a Release

The weights are 97 MB. They are gitignored, because GitHub's per-file limit is
100 MB and that is uncomfortably close. Releases allow up to 2 GB:

1. On your repo page: **Releases → Draft a new release**
2. Tag `v1.0`, attach
   `"Major Phase2 review 1/sar-review1/models/sar_resnet50_dual_clean.keras"`
3. Publish

## Before you push — check these yourself

Do not take my word for any of this. Run it:

```bash
cd ~/Downloads/sarvision-repo

# 1. no .env, and no key-shaped strings anywhere
ls -a | grep -c '^\.env$'          # must print 0
grep -rIl "gsk_" . | head           # must print nothing

# 2. nothing near GitHub's 100 MB limit
find . -type f -size +50M           # must print nothing

# 3. no RESISC45 images (its licence forbids republishing)
find . -name "*resisc45*" -name "*.png" -o -name "*resisc45*" -name "*.jpg"
```

## What was deliberately left out, and why

| left out | reason |
|---|---|
| `.env` | holds your live GROQ_API_KEY. If it ever reaches a public repo the key is burned — git history keeps it even after deletion |
| `models/*.keras` | 97–266 MB each, at or over GitHub's file limit |
| `venv/` | 660 MB of platform-specific binaries; `requirements.txt` replaces it |
| RESISC45 images | licence permits research use, not republication. The split CSVs still reference them, and a fetch script retrieves them from source |
| raw `.SAFE` products | 2.9 GB |
| `_backups/`, `_to_delete/`, `*.zip` | scratch |

The repository is **43 MB**.
