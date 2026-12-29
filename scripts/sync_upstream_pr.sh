#!/bin/bash
# Runs scripts/sync_upstream.sh for the "Sync upstream" workflow and publishes
# the result, in two steps that the workflow runs as separate jobs:
#
#   prepare DIR [upstream-ref]   Syncs, regenerates uv.lock, and writes the
#                                result to DIR. Locking can run build code from
#                                the merged tree, so this needs no token and
#                                must not be given one that can write.
#   publish DIR                  Pushes the branch and updates the PR and the
#                                tracking issue. Runs in a checkout of main and
#                                only handles the synced commit as git data: it
#                                never checks it out or runs anything from it.
#
# DIR holds `status` (up-to-date, attention or clean), and unless up to date,
# `body.md`. A clean sync adds `range` and `sync.bundle`.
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
# `prepare` needs an `upstream` remote; `publish` needs GH_TOKEN and
# GITHUB_REPOSITORY.

set -euo pipefail

BRANCH=sync-upstream
ISSUE_TITLE="Upstream sync needs attention"
UPSTREAM_URL=https://github.com/open-telemetry/opentelemetry-python-genai

prepare() {
  local out="$1"
  shift
  mkdir -p "$out"
  out="$(cd "$out" && pwd)"

  local old_sha sync_log
  old_sha="$(cat UPSTREAM_COMMIT)"
  sync_log="$(mktemp)"
  scripts/sync_upstream.sh "$@" | tee "$sync_log"

  if git diff --quiet && git diff --cached --quiet; then
    echo up-to-date >"$out/status"
    return
  fi

  local new_sha range upstream conflicts
  new_sha="$(cat UPSTREAM_COMMIT)"
  range="${old_sha:0:8}..${new_sha:0:8}"
  upstream="upstream $range ([$(git rev-list --count "$old_sha..$new_sha") commits]($UPSTREAM_URL/compare/$old_sha...$new_sha))"

  conflicts="$(git diff --name-only --diff-filter=U | grep -vx uv.lock || true)"
  if [ -n "$conflicts" ]; then
    echo attention >"$out/status"
    cat >"$out/body.md" <<EOF
The weekly sync of $upstream has conflicts, so \`$BRANCH\` was not updated:

$(echo "$conflicts" | sed 's/^/- `/; s/$/`/')

Run \`scripts/sync_upstream.sh\` locally, resolve them, and open a PR. The next run after that merges picks up from there.
EOF
    return
  fi

  if grep -qx uv.lock < <(git diff --name-only --diff-filter=U); then
    git checkout --ours -- uv.lock
  fi
  uv lock
  git add uv.lock
  git commit -q -m "Sync upstream $range"

  local workflows
  workflows="$(git diff --name-only HEAD~1 HEAD -- .github/workflows)"
  if [ -n "$workflows" ]; then
    echo attention >"$out/status"
    cat >"$out/body.md" <<EOF
The weekly sync of $upstream changes workflow files, which the workflow's token isn't allowed to push, so \`$BRANCH\` was not updated:

$(echo "$workflows" | sed 's/^/- `/; s/$/`/')

Run \`scripts/sync_upstream.sh\` locally and open a PR.
EOF
    return
  fi

  cat >"$out/body.md" <<EOF
Syncs $upstream.

Opened from the weekly "Sync upstream" workflow, which force-pushes \`$BRANCH\` with the newest upstream commit on every run. Don't push to the branch by hand: the next run replaces it.
EOF
  local deleted
  deleted="$(sed -n '/^==> Keeping .* we deleted/,/^[^ ]/{/^    /s/^    //p}' "$sync_log")"
  if [ -n "$deleted" ]; then
    cat >>"$out/body.md" <<EOF

Upstream changed these files, which this fork deleted. They stay deleted; check none of them matter:

$(echo "$deleted" | sed 's/^/- `/; s/$/`/')
EOF
  fi
  echo "$range" >"$out/range"
  git bundle create -q "$out/sync.bundle" HEAD~1..HEAD
  echo clean >"$out/status"
}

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

# Sets synced_sha. The checks hold even if code run by `prepare` changed the result.
fetch_synced_commit() {
  git -c fetch.fsckObjects=true fetch -q "$1" HEAD
  synced_sha="$(git rev-parse FETCH_HEAD)"
  if [ "$(git rev-list --count "HEAD..$synced_sha")" != 1 ] ||
    ! git merge-base --is-ancestor "$synced_sha^" HEAD; then
    echo "The synced commit is not a single commit on top of main." >&2
    exit 1
  fi
  if ! git diff --quiet "$synced_sha^" "$synced_sha" -- .github/workflows; then
    echo "The synced commit changes workflow files." >&2
    exit 1
  fi
}

publish() {
  local dir="$1" status range pr
  status="$(cat "$dir/status")"
  case "$status" in
    up-to-date)
      close_report "main is up to date with upstream."
      return
      ;;
    attention)
      report "$dir/body.md"
      return
      ;;
    clean) ;;
    *)
      echo "Unknown sync status." >&2
      exit 1
      ;;
  esac

  range="$(cat "$dir/range")"
  if ! [[ "$range" =~ ^[0-9a-f]{8}\.\.[0-9a-f]{8}$ ]]; then
    echo "Unexpected upstream range." >&2
    exit 1
  fi
  fetch_synced_commit "$dir/sync.bundle"
  git push -q --force origin "$synced_sha:refs/heads/$BRANCH"

  pr="$(gh pr list --head "$BRANCH" --state open --json number --jq '.[0].number // empty')"
  if [ -n "$pr" ]; then
    gh pr edit "$pr" --title "Sync upstream $range" --body-file "$dir/body.md"
    gh workflow run ci.yml --ref "$BRANCH"
    gh workflow run breaking-changes.yml --ref "$BRANCH"
    close_report "#$pr is up to date with upstream $range."
    return
  fi

  local pr_url issue_body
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
' "https://github.com/$GITHUB_REPOSITORY" "$BRANCH" "Sync upstream $range" "$dir/body.md")"
  issue_body="$(mktemp)"
  cat >"$issue_body" <<EOF
\`$BRANCH\` holds upstream $range with no conflicts. [Open the PR]($pr_url).

After that, each weekly run updates the PR and starts its CI.
EOF
  report "$issue_body"
}

case "${1:-}" in
  prepare | publish) "$@" ;;
  *)
    echo "Usage: $0 prepare DIR [upstream-ref] | publish DIR" >&2
    exit 2
    ;;
esac
