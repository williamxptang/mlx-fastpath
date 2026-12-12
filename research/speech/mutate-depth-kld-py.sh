#!/bin/bash
# Plan 4 part D5: break depth_kld.py and kld_breakdown.py one way at a time and run their tests
# (tests/test_speech_depth_kld.py); every mutant must make a test fail (pytest exit 1). The unmutated tests must pass
# first; the files must equal the commit, and are put back on any exit. Runs on the Mac from the repo's root.
# -> research/speech/runs/mutate-depth-kld-py.result
set -u
PY=${PY:-$HOME/.venvs/mlx-env/bin/python}
D=research/speech
R=$D/runs/mutate-depth-kld-py.result
[ -e "$R" ] && { echo "$R exists: move it to the Trash first"; exit 1; }
git diff --quiet HEAD -- "$D/depth_kld.py" "$D/kld_breakdown.py" || { echo "the scripts have uncommitted changes"; exit 1; }
restore() { git checkout HEAD -- "$D/depth_kld.py" "$D/kld_breakdown.py"; }
trap restore EXIT
run() { PYTHONPATH=. "$PY" -m pytest -q -p no:cacheprovider tests/test_speech_depth_kld.py > /dev/null 2>&1; echo $?; }
log() { echo "$*" | tee -a "$R"; }
log "start $(date '+%F %T'), commit $(git rev-parse --short HEAD)"
rc0=$(run)
[ "$rc0" = 0 ] || { log "the unmutated tests fail (rc=$rc0): the mutants would mean nothing"; exit 1; }
log "unmutated: rc=0"
mut() {  # name, file, old, new
  restore
  "$PY" -I -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert s.count(o)==1,o;open(p,'w').write(s.replace(o,n))" \
    "$D/$2" "$3" "$4" || { log "$1: ANCHOR MISSING"; return; }
  local rc; rc=$(run)
  log "$1: rc=$rc $(case $rc in (1) echo caught;; (0) echo SURVIVED;; (*) echo "OTHER EXIT";; esac)"
}
mut "KL taken the other way" depth_kld.py 'kld = np.maximum((np.exp(lp) * (lp - lq)).sum(axis=1), 0.0)' \
  'kld = np.maximum((np.exp(lq) * (lq - lp)).sum(axis=1), 0.0)'
mut "noise never makes it unresolved" depth_kld.py 'if n["mean"] > limit:' 'if False:'
mut "99th percentile not checked" depth_kld.py '"p99": x["p99"] <= c["p99"]' '"p99": True'
mut "top token not checked" depth_kld.py '"same_top": x["same_top"] >= c["same_top"]' '"same_top": True'
mut "top token compared with itself" depth_kld.py 'same = ref.argmax(axis=1) == cand.argmax(axis=1)' \
  'same = ref.argmax(axis=1) == ref.argmax(axis=1)'
mut "an extra candidate frame accepted" depth_kld.py 'if next(cand_frames, None) is not None:' 'if False:'
mut "a tenth becomes a fifth" depth_kld.py 'MEAN_SHARE = 0.1' 'MEAN_SHARE = 0.2'
mut "breakdown: per-step sums, not means" kld_breakdown.py '"mean_kld_by_step": [float(x / frames) for x in by_step]' \
  '"mean_kld_by_step": [float(x) for x in by_step]'
mut "breakdown: a shorter candidate accepted" kld_breakdown.py 'if cand is None or cand.shape' 'if cand is not None and cand.shape'
restore
log "restored: rc=$(run); files equal the commit: $(git diff --quiet HEAD -- "$D/depth_kld.py" "$D/kld_breakdown.py" && echo yes || echo NO)"
trap - EXIT
