#!/bin/bash
# itabi.sh "mensahe" mga file o folder: sine-save sa repo ang mga ginawa ng GitHub Actions
set -e
git config user.name 'github-actions[bot]'
git config user.email '41898282+github-actions[bot]@users.noreply.github.com'
git add -A -- "${@:2}"
if git diff --cached --quiet; then echo 'Walang bago.'; exit 0; fi
git commit -q -m "$1"
git pull -q --rebase
git push -q
echo "Na-save: $1"
