#!/bin/sh
# Run from the repository root on an M5 after make h3_gguf_int8_stream_check.
# One ComfyUI int8 FL2VA model, no H3AC. Only write to a new directory.
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: sh tests/check_comfy_dit_reuse.sh MODEL_ROOT OUTPUT_PARENT" >&2
    exit 2
fi
model=$1
parent=$2
checker=build/bin/h3_gguf_int8_stream_check
[ -x "$checker" ] || { echo "Build $checker first" >&2; exit 2; }
[ -d "$model/FL2VA/transformer" ] || { echo "Missing FL2VA/transformer" >&2; exit 2; }
[ -d "$parent" ] || { echo "Output parent must exist" >&2; exit 2; }
umask 077
parent=$(cd "$parent" && pwd -P)
out=$(mktemp -d "$parent/h3-comfy-dit.XXXXXXXX")
printf 'Output and logs: %s\n' "$out"
unset H3_COMFY_INT8_STREAM H3_GGUF_INT8_STREAM H3_ATTENTION_CACHE
unset H3_ATTENTION_CACHE_DIR H3_INT8_STREAM_MLP H3_COMFY_UNFUSED_ROTATION

fail() {
    printf 'FAIL: %s (logs in %s)\n' "$1" "$out" >&2
    exit 1
}

run_check() {
    log=$1
    shift
    "$checker" --model "$model" --out "$out" "$@" >"$out/$log.stdout" 2>"$out/$log.stderr" ||
        fail "$log: checker failed"
    cat "$out/$log.stdout"
}

# Cold references in independent processes. The two sources need not agree.
run_check base_s --run 'name=base_s;method=S;retain=0'
run_check base_c --run 'name=base_c;method=C;retain=0'
marker='h3: int8 blocks streamed as stored (inputs rotated)'
if grep -Fq "$marker" "$out/base_s.stderr"; then fail "S reference used C"; fi
grep -Fq "$marker" "$out/base_c.stderr" || fail "C reference was not prepared"

# One h3_ctx, same prompt, seed, shape and schedule across four calls.
run_check chain \
    --run 'name=S1;method=S;retain=1' \
    --run 'name=C2;method=C;retain=1' \
    --run 'name=C3;method=C;retain=1;same=C2' \
    --run 'name=S4;method=S;retain=1;same=S1'

# Check each run, not just the total number of hits. A cache hit skips setup.
awk -v marker="$marker" '
    BEGIN {
        split("S1 C2 C3 S4", names)
        split("S C C S", methods)
        split("miss miss hit miss", events)
    }
    /^== run / {
        n++
        if ($0 != "== run " names[n] " (method " methods[n] ", retain 1) ==") bad=1
    }
    index($0, "h3: prepared DiT cache hit") { hits[n]++ }
    index($0, "h3: prepared DiT cache miss; model retained") { misses[n]++ }
    index($0, marker) { direct[n]++ }
    END {
        if (n != 4) bad=1
        for (i=1; i<=4; i++) {
            if (hits[i]+0 != (events[i]=="hit") ||
                misses[i]+0 != (events[i]=="miss") ||
                direct[i]+0 != (i==2)) {
                printf "Unexpected log for %s: hit=%d miss=%d prepared_direct=%d\n",
                       names[i], hits[i], misses[i], direct[i]
                bad=1
            }
        }
        exit bad ? 1 : 0
    }
' "$out/chain.stderr" || fail "wrong prepared DiT reuse or setup"

for name in base_s base_c S1 C2 C3 S4; do
    [ -s "$out/$name.h3lt" ] || fail "missing or empty latent: $name"
done
for name in S1 S4; do
    cmp "$out/base_s.h3lt" "$out/$name.h3lt" || fail "$name differs from cold S"
done
for name in C2 C3; do
    cmp "$out/base_c.h3lt" "$out/$name.h3lt" || fail "$name differs from cold C"
done
echo "PASS: S C C S = miss miss hit miss, all four latents match their source"
