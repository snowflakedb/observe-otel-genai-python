#!/bin/bash
# Fails if the changelog entries a PR adds mention a breaking change, unless
# the PR has the "Approve breaking change" label.
#
# Upstream marks breaking changes with "BREAKING:" by convention only, so this
# misses the ones it doesn't mark.
#
# Usage: scripts/check_breaking_changes.sh <base-ref> <pr-number-or-branch>

set -euo pipefail

LABEL="Approve breaking change"
base="$1"
pr="$2"

found="$(git diff -U0 "$base...HEAD" -- '**/CHANGELOG.md' '**/.changelog/*' |
  awk '/^\+\+\+ b\// { file = substr($0, 7); next }
       /^\+/ && tolower($0) ~ /(^|[^a-z])breaking([^a-z]|$)/ { print file ": " substr($0, 2) }')"

if [ -z "$found" ]; then
  echo "No breaking changes in the changelog."
  exit 0
fi

echo "Changelog entries that mention a breaking change:"
echo "$found"
echo

if grep -qxF "$LABEL" < <(gh pr view "$pr" --json labels --jq '.labels[].name'); then
  echo "Approved with the \"$LABEL\" label."
  exit 0
fi

echo "Review these, plan how to warn our users before the next release, then add"
echo "the \"$LABEL\" label."
exit 1
