/* Same-process check of H3_GGUF_INT8_STREAM (docs/perf/GGUF_INT8_STREAM.ja.md):
 * one h3_ctx runs a list of latent-only generations, each with its own
 * weight source, and checks that
 *   - a run that should match an earlier one writes the same latent file,
 *     byte for byte (header, video and audio);
 *   - switching between GGUF int8, ComfyUI int8, the attention cache (H3AC),
 *     SSD streaming and the default in one process, with or without the
 *     prepared DiT retained, never reuses the other mode's DiT;
 *   - a cancel during denoising, and a GGUF that turns short while it is
 *     read, end the run with an error, and the next run still matches.
 *
 * A short read replaces the named file, which must be inside the output
 * directory (an APFS clone of the model is meant), with a clone of itself
 * cut to half its size, and puts the original back after the run. Nothing
 * outside the output directory is written.
 *
 * Build: make h3_gguf_int8_stream_check. Not part of `make test` (needs the
 * weights and, for the int8 paths, an M5 or TENSOR_OPS_ANY=1). */
#include "h3.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { MAX_RUNS = 64, MAX_RUN_LORAS = 4 };

typedef struct {
    char name[64];
    char method[16];         /* T, F, R, S (SSD BF16), C (ComfyUI) or default */
    char cache[PATH_MAX];    /* H3AC for R */
    char reference[PATH_MAX];
    char same[64];           /* the run whose latent this one must equal */
    char short_file[PATH_MAX];
    double short_after;      /* seconds after denoising starts */
    double cancel_after;     /* seconds after denoising starts; < 0 = none */
    int expect_fail;
    int width, height, frames, steps, core_reuse;
    uint64_t seed;
    unsigned targets;        /* h3_cache_set_targets */
    char lora_path[MAX_RUN_LORAS][PATH_MAX];
    float lora_strength[MAX_RUN_LORAS];
    int lora_count;
} run_spec;

typedef struct {
    run_spec spec;
    int ok;
    double seconds;
    char error[512];
    char latent[PATH_MAX];
} run_result;

static run_result results[MAX_RUNS];
static int run_count;
static char out_dir[PATH_MAX];

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void usage(void) {
    fprintf(stderr,
        "usage: h3_gguf_int8_stream_check --model ROOT --out DIR\n"
        "         [--prompt TEXT] [--run 'key=value;...'] ...\n"
        "  keys: name (required), method=T|F|R|S|C|default, cache=H3AC (R),\n"
        "  S restores BF16 from SSD, C streams ComfyUI int8 as stored.\n"
        "  ref=PNG|none, size=WxH, frames, steps, core_reuse, seed,\n"
        "  retain=0|1 (keep the prepared DiT), same=NAME (latent must equal),\n"
        "  cancel=SECONDS, short=FILE@SECONDS, expect=ok|fail,\n"
        "  lora=FILE[@STRENGTH] (up to 4, repeat the key).\n"
        "  Defaults: 448x256, 49 frames, 4 steps, core_reuse 1, seed 42,\n"
        "  method T, retain 1.\n");
    exit(2);
}

static int set_key(run_spec *spec, const char *key, const char *value) {
    if (!strcmp(key, "name")) snprintf(spec->name, sizeof(spec->name), "%s", value);
    else if (!strcmp(key, "method"))
        snprintf(spec->method, sizeof(spec->method), "%s", value);
    else if (!strcmp(key, "cache"))
        snprintf(spec->cache, sizeof(spec->cache), "%s", value);
    else if (!strcmp(key, "ref"))
        snprintf(spec->reference, sizeof(spec->reference), "%s",
                 strcmp(value, "none") ? value : "");
    else if (!strcmp(key, "same")) snprintf(spec->same, sizeof(spec->same), "%s", value);
    else if (!strcmp(key, "size")) {
        if (sscanf(value, "%dx%d", &spec->width, &spec->height) != 2) return 0;
    } else if (!strcmp(key, "frames")) spec->frames = atoi(value);
    else if (!strcmp(key, "steps")) spec->steps = atoi(value);
    else if (!strcmp(key, "core_reuse")) spec->core_reuse = atoi(value);
    else if (!strcmp(key, "seed")) spec->seed = strtoull(value, NULL, 10);
    else if (!strcmp(key, "retain"))
        spec->targets = atoi(value) ? H3_CACHE_DIT : 0;
    else if (!strcmp(key, "cancel")) spec->cancel_after = atof(value);
    else if (!strcmp(key, "short")) {
        const char *at = strrchr(value, '@');
        if (!at) return 0;
        snprintf(spec->short_file, sizeof(spec->short_file), "%.*s",
                 (int)(at - value), value);
        spec->short_after = atof(at + 1);
    } else if (!strcmp(key, "lora")) {
        if (spec->lora_count == MAX_RUN_LORAS) return 0;
        const char *at = strrchr(value, '@');
        int index = spec->lora_count++;
        snprintf(spec->lora_path[index], sizeof(spec->lora_path[index]),
                 "%.*s", at ? (int)(at - value) : (int)strlen(value), value);
        spec->lora_strength[index] = at ? (float)atof(at + 1) : 1.0f;
    } else if (!strcmp(key, "expect")) {
        if (strcmp(value, "ok") && strcmp(value, "fail")) return 0;
        spec->expect_fail = !strcmp(value, "fail");
    } else return 0;
    return 1;
}

static void parse_run(run_spec *spec, const char *text) {
    *spec = (run_spec){.method = "T", .width = 448, .height = 256,
                       .frames = 49, .steps = 4, .core_reuse = 1, .seed = 42,
                       .cancel_after = -1.0, .targets = H3_CACHE_DIT};
    char *copy = strdup(text);
    char *save = NULL;
    for (char *item = strtok_r(copy, ";", &save); item;
         item = strtok_r(NULL, ";", &save)) {
        char *equals = strchr(item, '=');
        if (!equals) usage();
        *equals = '\0';
        if (!set_key(spec, item, equals + 1)) {
            fprintf(stderr, "bad run key: %s\n", item);
            usage();
        }
    }
    free(copy);
    if (!spec->name[0]) usage();
}

/* The weight source, as the environment selects it; nothing left over from
 * the run before. */
static int select_method(const run_spec *spec, h3_params *params) {
    unsetenv("H3_ATTENTION_CACHE");
    unsetenv("H3_ATTENTION_CACHE_DIR");
    unsetenv("H3_INT8_STREAM_MLP");
    unsetenv("H3_GGUF_INT8_STREAM");
    unsetenv("H3_COMFY_INT8_STREAM");
    params->ssd_streaming = 0;
    if (!strcmp(spec->method, "T") || !strcmp(spec->method, "F")) {
        params->ssd_streaming = 1;
        setenv("H3_GGUF_INT8_STREAM",
               !strcmp(spec->method, "F") ? "fused" : "two_stage", 1);
    } else if (!strcmp(spec->method, "R")) {
        if (!spec->cache[0]) return 0;
        setenv("H3_ATTENTION_CACHE", spec->cache, 1);
        setenv("H3_INT8_STREAM_MLP", "1", 1);
    } else if (!strcmp(spec->method, "C")) {
        params->ssd_streaming = 1;
        if (setenv("H3_COMFY_INT8_STREAM", "1", 1) != 0) return 0;
    } else if (!strcmp(spec->method, "S")) {
        params->ssd_streaming = 1;
    } else if (strcmp(spec->method, "default")) {
        return 0;
    }
    return 1;
}

/* The fault a run asks for, from a helper thread: a cancel or a file that
 * turns short, so many seconds after denoising starts. */
static atomic_int cancel_flag;
static _Atomic double denoise_started;
static atomic_int run_finished;
static atomic_int short_done;
static char short_aside[PATH_MAX + 16];

static int on_progress(const char *phase, int completed, int total,
                       void *opaque) {
    (void)completed; (void)total; (void)opaque;
    if (!strncmp(phase, "denois", 6) && atomic_load(&denoise_started) == 0.0)
        atomic_store(&denoise_started, now());
    return 0;
}

static int inside_out_dir(const char *path) {
    char resolved[PATH_MAX];
    if (!realpath(path, resolved)) return 0;
    size_t length = strlen(out_dir);
    return !strncmp(resolved, out_dir, length) && resolved[length] == '/';
}

static int make_short(const char *path) {
    struct stat info;
    snprintf(short_aside, sizeof(short_aside), "%s.aside", path);
    if (stat(path, &info) != 0 || rename(path, short_aside) != 0) return 0;
    if (clonefile(short_aside, path, 0) != 0 ||
        truncate(path, info.st_size / 2) != 0) {
        unlink(path);
        rename(short_aside, path);
        return 0;
    }
    return 1;
}

static void restore_short(const char *path) {
    if (!atomic_load(&short_done)) return;
    if (unlink(path) != 0 || rename(short_aside, path) != 0)
        fprintf(stderr, "FAIL: cannot put %s back (it is %s)\n", path,
                short_aside);
}

static void *fault_thread(void *opaque) {
    const run_spec *spec = opaque;
    int cancel_pending = spec->cancel_after >= 0.0;
    int short_pending = spec->short_file[0] != '\0';
    while (!atomic_load(&run_finished) && (cancel_pending || short_pending)) {
        double started = atomic_load(&denoise_started);
        if (started > 0.0) {
            double elapsed = now() - started;
            if (cancel_pending && elapsed >= spec->cancel_after) {
                atomic_store(&cancel_flag, 1);
                fprintf(stderr, "check: cancel requested %.2f s into "
                        "denoising\n", elapsed);
                cancel_pending = 0;
            }
            if (short_pending && elapsed >= spec->short_after) {
                int done = make_short(spec->short_file);
                atomic_store(&short_done, done);
                fprintf(stderr, "check: %s %s cut to half %.2f s into "
                        "denoising\n", done ? "" : "FAILED:",
                        spec->short_file, elapsed);
                short_pending = 0;
            }
        }
        struct timespec pause = {0, 5000000};
        nanosleep(&pause, NULL);
    }
    return NULL;
}

static int same_bytes(const char *a, const char *b, char *why, size_t size) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int same = fa && fb;
    long offset = 0;
    while (same) {
        int ca = fgetc(fa), cb = fgetc(fb);
        if (ca != cb) {
            snprintf(why, size, "differ at byte %ld", offset);
            same = 0;
        }
        if (ca == EOF || cb == EOF) break;
        offset++;
    }
    if (!fa || !fb) snprintf(why, size, "cannot open a latent file");
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}

static int run_one(h3_ctx *ctx, run_result *result, const char *prompt) {
    const run_spec *spec = &result->spec;
    h3_params params = H3_PARAMS_DEFAULT;
    if (!select_method(spec, &params)) {
        snprintf(result->error, sizeof(result->error), "bad method");
        return 0;
    }
    if (spec->short_file[0] && !inside_out_dir(spec->short_file)) {
        snprintf(result->error, sizeof(result->error),
                 "short= takes a file inside --out only");
        return 0;
    }
    snprintf(result->latent, sizeof(result->latent), "%s/%s.h3lt", out_dir,
             spec->name);
    unlink(result->latent);
    h3_cache_set_targets(ctx, spec->targets);
    h3_reference reference = {.kind = H3_REFERENCE_IMAGE,
                              .path = spec->reference};
    params.width = spec->width;
    params.height = spec->height;
    params.frames = spec->frames;
    params.steps = spec->steps;
    params.seed = spec->seed;
    params.core_reuse = spec->core_reuse;
    params.denoise_reuse = 1;
    params.token_reduction = 0;
    params.latent_only = 1;
    params.save_latent_path = result->latent;
    params.on_progress = on_progress;
    params.cancel_requested = (const volatile int *)&cancel_flag;
    if (spec->reference[0]) {
        params.references = &reference;
        params.reference_count = 1;
    }
    h3_lora loras[MAX_RUN_LORAS];
    for (int index = 0; index < spec->lora_count; index++)
        loras[index] = (h3_lora){spec->lora_path[index],
                                 spec->lora_strength[index]};
    if (spec->lora_count) {
        params.loras = loras;
        params.lora_count = (size_t)spec->lora_count;
    }
    atomic_store(&cancel_flag, 0);
    atomic_store(&denoise_started, 0.0);
    atomic_store(&run_finished, 0);
    atomic_store(&short_done, 0);
    pthread_t thread;
    int threaded = pthread_create(&thread, NULL, fault_thread,
                                  (void *)spec) == 0;
    fprintf(stderr, "== run %s (method %s, retain %d) ==\n", spec->name,
            spec->method, spec->targets != 0);
    double started = now();
    h3_result *generated = h3_generate(ctx, prompt, &params);
    result->seconds = now() - started;
    atomic_store(&run_finished, 1);
    if (threaded) pthread_join(thread, NULL);
    if (spec->short_file[0]) restore_short(spec->short_file);
    if (generated) h3_result_free(generated);
    else snprintf(result->error, sizeof(result->error), "%s",
                  h3_last_error(ctx) ? h3_last_error(ctx) : "unknown");
    result->ok = generated != NULL;
    if ((spec->cancel_after >= 0.0 || spec->short_file[0]) &&
        result->ok) {
        snprintf(result->error, sizeof(result->error),
                 "the fault came too late (the run finished)");
    }
    return 1;
}

int main(int argc, char **argv) {
    const char *model = NULL;
    const char *prompt =
        "A red ball rolls across a wooden table. A soft tap is heard.";
    const char *out = NULL;
    for (int i = 1; i < argc; i++) {
        if (i + 1 >= argc) usage();
        const char *arg = argv[i], *value = argv[++i];
        if (!strcmp(arg, "--model")) model = value;
        else if (!strcmp(arg, "--out")) out = value;
        else if (!strcmp(arg, "--prompt")) prompt = value;
        else if (!strcmp(arg, "--run")) {
            if (run_count == MAX_RUNS) usage();
            parse_run(&results[run_count++].spec, value);
        } else usage();
    }
    if (!model || !out || !run_count) usage();
    if (!realpath(out, out_dir)) {
        fprintf(stderr, "FAIL: %s: %s\n", out, strerror(errno));
        return 1;
    }
    h3_ctx *ctx = h3_load_dir(model);
    if (!ctx) {
        fprintf(stderr, "FAIL: cannot load %s\n", model);
        return 1;
    }
    int failures = 0;
    for (int index = 0; index < run_count; index++) {
        run_result *result = &results[index];
        if (!run_one(ctx, result, prompt)) {
            printf("FAIL %-14s %s\n", result->spec.name, result->error);
            failures++;
            continue;
        }
        const char *verdict = "ok";
        char why[160] = "";
        int faulted = result->spec.cancel_after >= 0.0 ||
                      result->spec.short_file[0];
        if (result->ok == result->spec.expect_fail ||
            (faulted && result->ok)) {
            verdict = "FAIL";
            snprintf(why, sizeof(why), "expected %s",
                     result->spec.expect_fail ? "a failure" : "success");
        } else if (result->ok && result->spec.same[0]) {
            const run_result *other = NULL;
            for (int k = 0; k < index; k++)
                if (!strcmp(results[k].spec.name, result->spec.same))
                    other = &results[k];
            if (!other || !other->ok) {
                verdict = "FAIL";
                snprintf(why, sizeof(why), "no earlier run %s",
                         result->spec.same);
            } else if (!same_bytes(other->latent, result->latent, why,
                                   sizeof(why))) {
                verdict = "FAIL";
            } else {
                snprintf(why, sizeof(why), "= %s", result->spec.same);
            }
        }
        if (strcmp(verdict, "ok")) failures++;
        printf("%-4s %-14s %-7s %-6s %7.2fs %s%s%s\n", verdict,
               result->spec.name, result->spec.method,
               result->ok ? "done" : "failed", result->seconds, why,
               result->ok ? "" : " | ", result->ok ? "" : result->error);
        fflush(stdout);
    }
    h3_free(ctx);
    printf("%s: %d runs, %d failures\n", failures ? "FAIL" : "ok", run_count,
           failures);
    return failures != 0;
}
