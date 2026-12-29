#!/bin/bash
# Step 0: obtain the Khronos CTS into $CTS_SRC.
#   1. Preferred: private Khronos GitLab, branch release/openvx-1.3.2  -> includes the requirement-tag (ReqTags) tests.
#   2. Fallback (no access):  public GitHub KhronosGroup/OpenVX-cts, branch openvx_1.3.2 -> NO ReqTags tests.
# Override with:  CTS_SOURCE=gitlab|github|auto (default auto)   CTS_GITLAB_URL=git@gitlab.khronos.org:openvx/cts.git (ssh)
set -uo pipefail
source "$(dirname "$0")/env.sh"

GITLAB_URL="${CTS_GITLAB_URL:-https://gitlab.khronos.org/openvx/cts.git}"; GITLAB_BRANCH="release/openvx-1.3.2"
GITHUB_URL="https://github.com/KhronosGroup/OpenVX-cts.git";              GITHUB_BRANCH="openvx_1.3.2"
CTS_SOURCE="${CTS_SOURCE:-auto}"

# Never block on a credential / host-key prompt: a user without access must fail fast and fall back.
export GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes -o ConnectTimeout=15}"

write_marker() {  # $1=source $2=url $3=branch
  local sha reqtags=no
  sha="$(git -C "$CTS_SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
  [ -f "$CTS_SRC/test_conformance/test_req_tags.c" ] && reqtags=yes
  printf 'source=%s\nurl=%s\nbranch=%s\ncommit=%s\nreq_tags=%s\n' "$1" "$2" "$3" "$sha" "$reqtags" > "$CTS_SRC/.cts_source"
}

clone_from() {  # $1=url $2=branch ; returns 0 on success
  rm -rf "$CTS_SRC"; mkdir -p "$(dirname "$CTS_SRC")"
  timeout 900 git clone --depth 1 -b "$2" "$1" "$CTS_SRC"
}

if [ -f "$CTS_SRC/CMakeLists.txt" ]; then
  echo "CTS already present at $CTS_SRC (delete it to re-fetch)"
  if [ ! -f "$CTS_SRC/.cts_source" ]; then   # e.g. a CTS cloned by hand: record what git knows about it
    url="$(git -C "$CTS_SRC" remote get-url origin 2>/dev/null || echo unknown)"
    branch="$(git -C "$CTS_SRC" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
    write_marker "pre-existing" "$url" "$branch"
  fi
  cat "$CTS_SRC/.cts_source"; exit 0
fi

got=""
if [ "$CTS_SOURCE" = auto ] || [ "$CTS_SOURCE" = gitlab ]; then
  echo "== Trying private GitLab: $GITLAB_URL ($GITLAB_BRANCH)"
  if clone_from "$GITLAB_URL" "$GITLAB_BRANCH"; then got=gitlab; write_marker gitlab "$GITLAB_URL" "$GITLAB_BRANCH"
  elif [ "$CTS_SOURCE" = gitlab ]; then echo "ERROR: GitLab clone failed and CTS_SOURCE=gitlab forbids falling back"; exit 1
  else echo "== GitLab clone failed (no access / network?). Falling back to the public GitHub CTS."; fi
fi
if [ -z "$got" ]; then
  echo "== Cloning public GitHub: $GITHUB_URL ($GITHUB_BRANCH)"
  clone_from "$GITHUB_URL" "$GITHUB_BRANCH" || { echo "ERROR: GitHub clone failed too"; exit 1; }
  got=github; write_marker github "$GITHUB_URL" "$GITHUB_BRANCH"
fi

# Test data in LFS? (not the case at the commits we tested, but guard against it changing)
if grep -qs "filter=lfs" "$CTS_SRC/.gitattributes"; then
  if git lfs version >/dev/null 2>&1; then (cd "$CTS_SRC" && git lfs pull)
  else echo "ERROR: CTS test_data is stored in Git LFS but git-lfs is not installed"; exit 1; fi
fi
if grep -rqsl "git-lfs.github.com/spec" "$CTS_SRC/test_data"; then
  echo "ERROR: test_data contains Git LFS pointer files, not real data - install git-lfs and run 'git lfs pull' in $CTS_SRC"; exit 1
fi

echo "== CTS ready at $CTS_SRC"; cat "$CTS_SRC/.cts_source"
if grep -q "req_tags=no" "$CTS_SRC/.cts_source"; then
  cat <<'MSG'

WARNING: this CTS has NO requirement-tag (ReqTags) tests - expected when using the public GitHub branch.
         Conformance and coverage numbers will NOT match the documented 82.31% baseline, which needs the
         private GitLab branch (release/openvx-1.3.2). Everything else in this skill works the same.
MSG
fi
