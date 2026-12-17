#!/bin/bash
# Runs scripts/sync_upstream.sh for the "Sync upstream" workflow and publishes
# the result.
#
# Every run starts again from main, so the sync-upstream branch always holds
# the newest upstream commit and replaces what the last run left there.
#
# - Clean sync, PR open: force-push the branch, update the PR, and start CI.
#   Pushes made with the workflow's token don't start CI on their own.
# - Clean sync, no PR: force-push the branch. The workflow's token can't open
#   PRs here, so the tracking issue links to opening one.
# - Conflicts, or upstream changed a workflow file (which the token can't
#   push): leave the branch alone and say so in the tracking issue.
#
# uv.lock conflicts are resolved by regenerating it.
#
# Needs GH_TOKEN and GITHUB_REPOSITORY, and an `upstream` remote. Arguments go
# to scripts/sync_upstream.sh.

set -euo pipefail

BRANCH=sync-upstream
ISSUE_TITLE="Upstream sync needs attention"
UPSTREAM_URL=https://github.com/open-telemetry/opentelemetry-python-genai

repo_url="https://github.com/$GITHUB_REPOSITORY"
old_sha="$(cat UPSTREAM_COMMIT)"
sync_log="$(mktemp)"

tracking_issue() {
  gh issue list --state open --search "in:title \"$ISSUE_TITLE\"" \
    --json number,title --jq ".[] | select(.title == \"$ISSUE_TITLE\") | .number" | head -n 1
}

report() {
  local body_file="$1" issue
  issue="$(tracking_issue)"
  if [ -n "$issue" ]; then
    gh issue edit "$issue" --body-file "$body_file"
  else
    gh issue create --title "$ISSUE_TITLE" --body-file "$body_file"
  fi
}

close_report() {
  local issue
  issue="$(tracking_issue)"
  if [ -n "$issue" ]; then
    gh issue close "$issue" --comment "$1"
  fi
}

scripts/sync_upstream.sh "$@" | tee "$sync_log"

if git diff --quiet && git diff --cached --quiet; then
  close_report "main is up to date with upstream."
  exit 0
fi

new_sha="$(cat UPSTREAM_COMMIT)"
range="${old_sha:0:8}..${new_sha:0:8}"
compare_url="$UPSTREAM_URL/compare/$old_sha...$new_sha"
commits="$(git rev-list --count "$old_sha..$new_sha")"

conflicts="$(git diff --name-only --diff-filter=U | grep -vx uv.lock || true)"
if [ -n "$conflicts" ]; then
  body="$(mktemp)"
  cat >"$body" <<EOF
The weekly sync of upstream $range ([$commits commits]($compare_url)) has conflicts, so \`$BRANCH\` was not updated:

$(echo "$conflicts" | sed 's/^/- `/; s/$/`/')

Run \`scripts/sync_upstream.sh\` locally, resolve them, and open a PR. The next run after that merges picks up from there.
EOF
  report "$body"
  exit 0
fi

if grep -qx uv.lock < <(git diff --name-only --diff-filter=U); then
  git checkout --ours -- uv.lock
fi
uv lock
git add uv.lock
git commit -q -m "Sync upstream $range"

workflows="$(git diff --name-only HEAD~1 HEAD -- .github/workflows)"
if [ -n "$workflows" ]; then
  body="$(mktemp)"
  cat >"$body" <<EOF
The weekly sync of upstream $range ([$commits commits]($compare_url)) changes workflow files, which the workflow's token isn't allowed to push, so \`$BRANCH\` was not updated:

$(echo "$workflows" | sed 's/^/- `/; s/$/`/')

Run \`scripts/sync_upstream.sh\` locally and open a PR.
EOF
  report "$body"
  exit 0
fi

pr_body="$(mktemp)"
cat >"$pr_body" <<EOF
Syncs upstream $range ([$commits commits]($compare_url)).

Opened from the weekly "Sync upstream" workflow, which force-pushes \`$BRANCH\` with the newest upstream commit on every run. Don't push to the branch by hand: the next run replaces it.
EOF
deleted="$(sed -n '/^==> Keeping .* we deleted/,/^[^ ]/{/^    /s/^    //p}' "$sync_log")"
if [ -n "$deleted" ]; then
  cat >>"$pr_body" <<EOF

Upstream changed these files, which this fork deleted. They stay deleted; check none of them matter:

$(echo "$deleted" | sed 's/^/- `/; s/$/`/')
EOF
fi

git push -q --force origin "HEAD:refs/heads/$BRANCH"

pr="$(gh pr list --head "$BRANCH" --state open --json number --jq '.[0].number // empty')"
if [ -n "$pr" ]; then
  gh pr edit "$pr" --title "Sync upstream $range" --body-file "$pr_body"
  gh workflow run ci.yml --ref "$BRANCH"
  gh workflow run breaking-changes.yml --ref "$BRANCH"
  close_report "#$pr is up to date with upstream $range."
  exit 0
fi

pr_url="$(python3 -c '
import sys, urllib.parse
repo_url, branch, title, body_path = sys.argv[1:]
query = urllib.parse.urlencode({
    "quick_pull": 1,
    "title": title,
    "labels": "Skip Changelog",
    "body": open(body_path).read(),
})
print(f"{repo_url}/compare/main...{branch}?{query}")
' "$repo_url" "$BRANCH" "Sync upstream $range" "$pr_body")"
body="$(mktemp)"
cat >"$body" <<EOF
\`$BRANCH\` holds upstream $range ([$commits commits]($compare_url)) with no conflicts. [Open the PR]($pr_url).

After that, each weekly run updates the PR and starts its CI.
EOF
report "$body"
