#!/usr/bin/env bash
# Checks that a bad -dir or -pool ends PRPLL with exit code 1 and one line that names the option and the folder.
#
# These options are checked before the device is set up, so this needs no GPU and no OpenCL driver.
#
#   test/bad_options.sh [prpll]      (default build-release/prpll)

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PRPLL=${1:-$ROOT/build-release/prpll}
LIMIT=60                    # seconds for a run.  macOS has no timeout command, so perl's alarm ends one that hangs.

if [[ ! -x "$PRPLL" ]]; then echo "::error::$PRPLL not found"; exit 1; fi
PRPLL=$(cd "$(dirname "$PRPLL")" && pwd)/$(basename "$PRPLL")
WORK=$(cd "$(mktemp -d)" && pwd -P)
trap 'cd / && rm -rf "$WORK"' EXIT
fails=0

# run <prpll arguments...>:  in a fresh directory, with the output in ./out and the exit code in rc
run() {
  find "$WORK" -name gpuowl-0.log -exec rm {} +       # of an earlier run
  cd "$(mktemp -d "$WORK/run.XXXXXX")" || exit 1
  rc=0
  perl -e 'alarm shift; exec @ARGV or die "exec: $!\n"' "$LIMIT" "$PRPLL" "$@" > out 2>&1 < /dev/null || rc=$?
}

# report <name> <why it failed, or empty>
report() {
  if [[ -z "$2" ]]; then
    echo "PASS  $1"
  else
    echo "::error::$1: $2"
    cat out
    fails=$((fails + 1))
  fi
}

# bad <name> <text the "Exiting because" line must have> <prpll arguments...>
bad() {
  local name=$1 want=$2 why=""
  shift 2
  run "$@"
  if [[ "$rc" -ne 1 ]]; then why="exit code $rc, expected 1"
  elif ! grep -a 'Exiting because' out | grep -qF -e "$want"; then why="no 'Exiting because' line with '$want'"
  # The log is opened just before the device is set up
  elif [[ -n "$(find "$WORK" -name gpuowl-0.log)" ]]; then why="found only after the log was opened"
  fi
  report "$name" "$why"
}

touch "$WORK/file"

bad "-dir with a missing folder" "cannot use -dir 'nope': No such file or directory" -dir nope
bad "-dir with a missing absolute path" "cannot use -dir '$WORK/nope': No such file or directory" -dir "$WORK/nope"
bad "-dir with a file" "cannot use -dir '$WORK/file': Not a directory" -dir "$WORK/file"
bad "-dir with no value" "-dir needs a directory" -dir
bad "-dir with no value before another option" "-dir needs a directory" -dir -prp 2800001

bad "-pool with a missing folder" "cannot use -pool '$WORK/nope': No such file or directory" -pool "$WORK/nope"
bad "-pool with a file" "cannot use -pool '$WORK/file': Not a directory" -pool "$WORK/file"
bad "-pool with a relative path" "-pool <path> requires an absolute path" -pool nope
mkdir "$WORK/config"
echo "-pool $WORK/nope" > "$WORK/config/config.txt"
bad "-pool with a missing folder in config.txt" "cannot use -pool '$WORK/nope': No such file or directory" -dir "$WORK/config"

# Folders that exist are accepted:  the log is opened in the -dir folder.  The run may still end on having no device or no work,
# which is not checked.
mkdir "$WORK/good" "$WORK/pool"
run -dir "$WORK/good" -pool "$WORK/pool"
why=""
if [[ ! -e "$WORK/good/gpuowl-0.log" ]]; then why="no gpuowl-0.log in the -dir folder"; fi
report "-dir and -pool with folders that exist" "$why"

echo "$fails failure(s)"
[[ "$fails" -eq 0 ]]
