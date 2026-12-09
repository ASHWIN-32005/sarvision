#!/usr/bin/env bash
# Publish this project to GitHub.
#
#   ./push.sh YOUR-USERNAME YOUR-REPO-NAME
#
# Runs the safety checks, rewrites the 530 image download links to point at
# your repository, then creates the commit and pushes. Stops on the first
# problem rather than pushing something broken.
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: ./push.sh YOUR-USERNAME YOUR-REPO-NAME [branch]"
  echo "example: ./push.sh ashwin-ba sarvision"
  exit 1
fi
USER="$1"; REPO="$2"; BRANCH="${3:-main}"
cd "$(dirname "$0")"

echo "==> 1/5  safety checks"
fail=0
if ls -a | grep -q '^\.env$'; then
  echo "    STOP: a .env file is here. It holds your API key and must not be published."; fail=1
fi
if grep -rIlE "gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{36}" . --exclude-dir=.git 2>/dev/null | grep -q .; then
  echo "    STOP: something key-shaped is in the files:"
  grep -rIlE "gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{36}" . --exclude-dir=.git | sed 's/^/      /'
  fail=1
fi
big=$(find . -type f -size +95M -not -path "./.git/*" | head -5)
if [ -n "$big" ]; then
  echo "    STOP: files at or over GitHub's 100 MB limit:"; echo "$big" | sed 's/^/      /'; fail=1
fi
if find . \( -name '*resisc45*.png' -o -name '*resisc45*.jpg' \) | grep -q .; then
  echo "    STOP: RESISC45 images present. Its licence does not permit republishing."; fail=1
fi
[ "$fail" -eq 1 ] && { echo; echo "Nothing was pushed. Fix the above first."; exit 1; }
echo "    all clear"

echo "==> 2/5  pointing the 530 image links at ${USER}/${REPO}"
python3 scripts/build_download_links.py "${USER}/${REPO}" "${BRANCH}"

echo "==> 3/5  preparing the commit"
if [ ! -d .git ]; then git init -b "${BRANCH}" >/dev/null; fi
git add -A
echo "    $(git diff --cached --numstat | wc -l | tr -d ' ') files staged"

echo "==> 4/5  committing"
git -c user.name="${GIT_NAME:-$USER}" \
    -c user.email="${GIT_EMAIL:-$USER@users.noreply.github.com}" \
    commit -q -m "SARVision: SAR land-cover classification with flood extent mapping" \
  || echo "    nothing new to commit"

echo "==> 5/5  pushing to https://github.com/${USER}/${REPO}"
echo "    Create that repository on GitHub first (empty, no README)."
echo "    When asked for a password, paste a personal access token:"
echo "    https://github.com/settings/tokens"
echo
git remote remove origin 2>/dev/null || true
git remote add origin "https://github.com/${USER}/${REPO}.git"
git push -u origin "${BRANCH}"

echo
echo "Done. Next: attach the trained model as a Release —"
echo "  Releases > Draft a new release > tag v1.0 > attach"
echo "  '../../Desktop/Major Phase2 review 1/sar-review1/models/sar_resnet50_dual_clean.keras'"
