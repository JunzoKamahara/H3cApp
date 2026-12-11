/* h3_llm_worker: the helper app's local LLM as a process of its own
 * (docs/plans/PROMPT_PLAN.ja.md 9.6, L2). It loads one stock Qwen3-VL (the
 * light text encoders' 4B or 2B, read only), answers requests one at a
 * time, and exits when asked or when its input closes, giving the memory
 * back to the system.
 *
 *   h3_llm_worker --model DIR [--capacity 4096] [--shaders PATH] [--gpu-lock PATH|none]
 *
 * The GPU is shared with H3cApp through a file lock (H6): before loading,
 * the worker takes ~/Library/Application Support/H3cApp/gpu.lock (or
 * --gpu-lock PATH) exclusively and keeps it until it exits; H3cApp holds
 * it shared while it uses the GPU. If it is held, the worker does not load
 * and answers {"event": "error", "code": "gpu_busy", ...}. The kernel lets
 * the lock go when the process ends, however it ends.
 *
 * One JSON object per line on stdin:
 *   {"type": "generate", "id": "a1", "system": "...", "user": "...",
 *    "max_new": 1536, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
 *    "seed": 1}                       (temperature 0 or absent: greedy)
 *   {"type": "cancel", "id": "a1"}    (stops it between two tokens)
 *   {"type": "exit"}                  (also: end of input)
 * One JSON object per line on stdout:
 *   {"event": "ready", ...}  {"event": "started", "id": ...}
 *   {"event": "progress", "id": ..., "tokens": n}   (every 32 tokens)
 *   {"event": "result", "id": ..., "text": ..., "stop": "end"|"length"|"cancel", ...}
 *   {"event": "error", "id": ..., "message": ...}   {"event": "bye"}
 * Logs go to stderr. Prompts and answers are never written to stderr. */
#include "h3_llm.h"
#include "h3_llm_text.h"
#include "h3_tokenizer.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- a flat JSON object: string, number, true/false/null values ---- */

typedef struct {
    char *type, *id, *system, *user;
    double max_new, temperature, top_p, top_k, seed;
} request;

static void request_free(request *r) {
    if (!r) return;
    free(r->type); free(r->id); free(r->system); free(r->user);
    free(r);
}

static const char *skip_space(const char *c) {
    while (*c == ' ' || *c == '\t' || *c == '\r' || *c == '\n') c++;
    return c;
}

static void put_utf8(char **out, unsigned code) {
    char *o = *out;
    if (code < 0x80) *o++ = (char)code;
    else if (code < 0x800) { *o++ = (char)(0xc0 | code >> 6); *o++ = (char)(0x80 | (code & 0x3f)); }
    else if (code < 0x10000) { *o++ = (char)(0xe0 | code >> 12); *o++ = (char)(0x80 | ((code >> 6) & 0x3f)); *o++ = (char)(0x80 | (code & 0x3f)); }
    else { *o++ = (char)(0xf0 | code >> 18); *o++ = (char)(0x80 | ((code >> 12) & 0x3f));
           *o++ = (char)(0x80 | ((code >> 6) & 0x3f)); *o++ = (char)(0x80 | (code & 0x3f)); }
    *out = o;
}

static int hex4(const char *c, unsigned *value) {
    *value = 0;
    for (int i = 0; i < 4; i++) {
        char h = c[i];
        unsigned digit = h >= '0' && h <= '9' ? (unsigned)(h - '0') :
                         h >= 'a' && h <= 'f' ? (unsigned)(h - 'a' + 10) :
                         h >= 'A' && h <= 'F' ? (unsigned)(h - 'A' + 10) : 16;
        if (digit > 15) return 0;
        *value = *value * 16 + digit;
    }
    return 1;
}

/* A JSON string at c (after its opening quote); *end after the closing one. */
static char *parse_string(const char *c, const char **end) {
    char *out = malloc(strlen(c) * 4 + 1), *o = out;
    if (!out) return NULL;
    while (*c && *c != '"') {
        if (*c != '\\') { *o++ = *c++; continue; }
        c++;
        switch (*c) {
        case 'n': *o++ = '\n'; c++; break;
        case 't': *o++ = '\t'; c++; break;
        case 'r': *o++ = '\r'; c++; break;
        case 'b': *o++ = '\b'; c++; break;
        case 'f': *o++ = '\f'; c++; break;
        case 'u': {
            unsigned code, low;
            if (!hex4(c + 1, &code)) { free(out); return NULL; }
            c += 5;
            if (code >= 0xd800 && code < 0xdc00 && c[0] == '\\' && c[1] == 'u' &&
                hex4(c + 2, &low) && low >= 0xdc00 && low < 0xe000) {
                code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                c += 6;
            }
            put_utf8(&o, code);
            break;
        }
        default:
            if (!*c) { free(out); return NULL; }
            *o++ = *c++;
        }
    }
    if (*c != '"') { free(out); return NULL; }
    *o = 0;
    *end = c + 1;
    return out;
}

static request *parse_request(const char *line) {
    request *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    r->max_new = 1536; r->top_p = 1.0; r->seed = 1;
    const char *c = skip_space(line);
    if (*c++ != '{') goto bad;
    for (;;) {
        c = skip_space(c);
        if (*c == '}') break;
        if (*c++ != '"') goto bad;
        char *name = parse_string(c, &c);
        if (!name) goto bad;
        c = skip_space(c);
        if (*c++ != ':') { free(name); goto bad; }
        c = skip_space(c);
        char **text = !strcmp(name, "type") ? &r->type : !strcmp(name, "id") ? &r->id :
                      !strcmp(name, "system") ? &r->system : !strcmp(name, "user") ? &r->user : NULL;
        double *number = !strcmp(name, "max_new") ? &r->max_new :
                         !strcmp(name, "temperature") ? &r->temperature :
                         !strcmp(name, "top_p") ? &r->top_p : !strcmp(name, "top_k") ? &r->top_k :
                         !strcmp(name, "seed") ? &r->seed : NULL;
        free(name);
        if (*c == '"') {
            char *value = parse_string(c + 1, &c);
            if (!value) goto bad;
            if (text) { free(*text); *text = value; } else free(value);
        } else if (!strncmp(c, "true", 4) || !strncmp(c, "null", 4)) {
            c += 4;
        } else if (!strncmp(c, "false", 5)) {
            c += 5;
        } else {
            char *after = NULL;
            double value = strtod(c, &after);
            if (after == c) goto bad;
            if (number) *number = value;
            c = after;
        }
        c = skip_space(c);
        if (*c == ',') { c++; continue; }
        if (*c == '}') break;
        goto bad;
    }
    return r;
bad:
    request_free(r);
    return NULL;
}

/* ---- the queue between the reader thread and the generator ---- */

#define QUEUE_MAX 64
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ready = PTHREAD_COND_INITIALIZER;
static request *queue[QUEUE_MAX];
static int queued;
static int closing;
static char current_id[256];
static atomic_int cancel_current;
static pthread_mutex_t out_lock = PTHREAD_MUTEX_INITIALIZER;

static void emit_error(const char *id, const char *message) {
    pthread_mutex_lock(&out_lock);
    printf("{\"event\": \"error\", \"id\": ");
    h3_llm_print_json_string(stdout, id ? id : "");
    printf(", \"message\": ");
    h3_llm_print_json_string(stdout, message);
    printf("}\n");
    fflush(stdout);
    pthread_mutex_unlock(&out_lock);
}

/* ---- the GPU lock shared with H3cApp (see the top) ---- */
static int gpu_lock_fd = -1;

/* 0 when taken (or turned off); otherwise writes why into `why`. */
static int take_gpu_lock(const char *path, char *why, size_t why_size) {
    char fallback[4096];
    if (path && !strcmp(path, "none")) return 0;
    if (!path) {
        const char *home = getenv("HOME");
        if (!home) return 0;
        snprintf(fallback, sizeof(fallback), "%s/Library/Application Support/H3cApp", home);
        mkdir(fallback, 0755);
        strncat(fallback, "/gpu.lock", sizeof(fallback) - strlen(fallback) - 1);
        path = fallback;
    }
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) return 0;                       /* no lock possible: do not refuse */
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        /* Who holds it: another worker writes itself in; H3cApp does not. */
        char holder[256] = {0};
        ssize_t got = pread(fd, holder, sizeof(holder) - 1, 0);
        int pid = 0;
        const char *at = got > 0 ? strstr(holder, "\"pid\": ") : NULL;
        if (at) pid = atoi(at + 7);
        if (pid > 0 && kill(pid, 0) == 0)
            snprintf(why, why_size, "the GPU is in use by another LLM worker (pid %d)", pid);
        else
            snprintf(why, why_size, "the GPU is in use by H3cApp");
        close(fd);
        return -1;
    }
    char line[160];
    int n = snprintf(line, sizeof(line), "{\"holder\": \"h3_llm_worker\", \"pid\": %d, \"since\": %ld}\n",
                     (int)getpid(), (long)time(NULL));
    if (ftruncate(fd, 0) == 0 && n > 0) { ssize_t put = pwrite(fd, line, (size_t)n, 0); (void)put; }
    gpu_lock_fd = fd;
    return 0;
}

static void release_gpu_lock(void) {
    if (gpu_lock_fd < 0) return;
    if (ftruncate(gpu_lock_fd, 0) != 0) { /* the lock goes anyway */ }
    flock(gpu_lock_fd, LOCK_UN);
    close(gpu_lock_fd);
    gpu_lock_fd = -1;
}

static void *reader(void *unused) {
    (void)unused;
    char *line = NULL;
    size_t size = 0;
    while (getline(&line, &size, stdin) > 0) {
        if (!*skip_space(line)) continue;
        request *r = parse_request(line);
        if (!r || !r->type) {
            emit_error(r ? r->id : NULL, "not a request: one JSON object with \"type\" per line");
            request_free(r);
            continue;
        }
        pthread_mutex_lock(&lock);
        if (!strcmp(r->type, "exit")) {
            closing = 1;
            atomic_store(&cancel_current, 1);
            pthread_cond_signal(&ready);
            pthread_mutex_unlock(&lock);
            request_free(r);
            break;
        } else if (!strcmp(r->type, "cancel")) {
            if (r->id && !strcmp(r->id, current_id)) atomic_store(&cancel_current, 1);
            for (int i = 0; i < queued; i++) {
                if (r->id && queue[i]->id && !strcmp(queue[i]->id, r->id)) {
                    request *dropped = queue[i];
                    memmove(queue + i, queue + i + 1, (size_t)(queued - i - 1) * sizeof(*queue));
                    queued--;
                    pthread_mutex_unlock(&lock);
                    emit_error(dropped->id, "cancelled before it started");
                    request_free(dropped);
                    pthread_mutex_lock(&lock);
                    break;
                }
            }
            pthread_mutex_unlock(&lock);
            request_free(r);
        } else if (!strcmp(r->type, "generate")) {
            if (queued == QUEUE_MAX || !r->user) {
                pthread_mutex_unlock(&lock);
                emit_error(r->id, !r->user ? "a generate request needs \"user\"" : "too many requests waiting");
                request_free(r);
                continue;
            }
            queue[queued++] = r;
            pthread_cond_signal(&ready);
            pthread_mutex_unlock(&lock);
        } else {
            pthread_mutex_unlock(&lock);
            emit_error(r->id, "unknown request type");
            request_free(r);
        }
    }
    free(line);
    pthread_mutex_lock(&lock);
    closing = 1;
    atomic_store(&cancel_current, 1);
    pthread_cond_signal(&ready);
    pthread_mutex_unlock(&lock);
    return NULL;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static unsigned long long footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS)
        return 0;
    return (unsigned long long)info.phys_footprint;
}

static void generate(h3_llm *llm, const h3_tokenizer *tokenizer,
                     h3_llm_sampler *sampler, float *logits, request *r) {
    const h3_llm_info *info = h3_llm_info_of(llm);
    char error[1024] = {0};
    size_t prompt_count = 0;
    uint32_t *prompt = h3_llm_chat_ids(tokenizer, r->system, r->user, &prompt_count,
                                       error, sizeof(error));
    if (!prompt) { emit_error(r->id, error[0] ? error : "cannot tokenize the request"); return; }
    size_t room = info->capacity > prompt_count ? info->capacity - prompt_count : 0;
    size_t max_new = r->max_new < 1 ? 1 : (size_t)r->max_new;
    if (max_new > room) max_new = room;
    if (!max_new) {
        free(prompt);
        snprintf(error, sizeof(error), "the prompt is %zu tokens, the context %u",
                 prompt_count, info->capacity);
        emit_error(r->id, error);
        return;
    }
    h3_llm_sampler_seed(sampler, (uint64_t)r->seed);
    pthread_mutex_lock(&out_lock);
    printf("{\"event\": \"started\", \"id\": ");
    h3_llm_print_json_string(stdout, r->id ? r->id : "");
    printf(", \"prompt_tokens\": %zu}\n", prompt_count);
    fflush(stdout);
    pthread_mutex_unlock(&out_lock);

    h3_llm_rewind(llm, 0);
    double began = now();
    int ok = h3_llm_append(llm, prompt, prompt_count, logits, error, sizeof(error));
    free(prompt);
    double prefill = now() - began;
    uint32_t *made = malloc((max_new + 1) * sizeof(*made));
    size_t count = 0;
    const char *stop = "length";
    began = now();
    while (ok && made && count < max_new) {
        if (atomic_load(&cancel_current)) { stop = "cancel"; break; }
        uint32_t next = h3_llm_sample(sampler, logits, r->temperature,
                                      (uint32_t)r->top_k, r->top_p);
        if (next == H3_LLM_IM_END || next == H3_LLM_END_OF_TEXT) { stop = "end"; break; }
        made[count++] = next;
        if (count % 32 == 0) {
            pthread_mutex_lock(&out_lock);
            printf("{\"event\": \"progress\", \"id\": ");
            h3_llm_print_json_string(stdout, r->id ? r->id : "");
            printf(", \"tokens\": %zu}\n", count);
            fflush(stdout);
            pthread_mutex_unlock(&out_lock);
        }
        if (count < max_new)
            ok = h3_llm_append(llm, &next, 1, logits, error, sizeof(error));
    }
    double decode = now() - began;
    if (!ok || !made) {
        emit_error(r->id, error[0] ? error : "out of memory");
        free(made);
        return;
    }
    char *text = h3_tokenizer_decode(tokenizer, made, count, error, sizeof(error));
    pthread_mutex_lock(&out_lock);
    printf("{\"event\": \"result\", \"id\": ");
    h3_llm_print_json_string(stdout, r->id ? r->id : "");
    printf(", \"stop\": \"%s\", \"text\": ", stop);
    h3_llm_print_json_string(stdout, text ? text : "");
    printf(", \"prompt_tokens\": %u, \"tokens\": %zu, \"prefill_seconds\": %.3f, "
           "\"decode_seconds\": %.3f, \"footprint_bytes\": %llu}\n",
           (unsigned)prompt_count, count, prefill, decode,
           footprint());
    fflush(stdout);
    pthread_mutex_unlock(&out_lock);
    free(text);
    free(made);
}

int main(int argc, char **argv) {
    const char *model = NULL, *shaders = "h3_shaders.metal", *gpu_lock = NULL;
    uint32_t capacity = 4096;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--shaders") && i + 1 < argc) shaders = argv[++i];
        else if (!strcmp(argv[i], "--capacity") && i + 1 < argc) capacity = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--gpu-lock") && i + 1 < argc) gpu_lock = argv[++i];
        else { fprintf(stderr, "usage: h3_llm_worker --model DIR [--capacity N] [--shaders PATH] [--gpu-lock PATH|none]\n"); return 2; }
    }
    if (!model) { fprintf(stderr, "h3_llm_worker: --model is required\n"); return 2; }
    char error[1024] = {0}, path[4096];
    if (take_gpu_lock(gpu_lock, error, sizeof(error)) != 0) {
        printf("{\"event\": \"error\", \"id\": \"\", \"code\": \"gpu_busy\", \"message\": ");
        h3_llm_print_json_string(stdout, error);
        printf("}\n");
        fflush(stdout);
        return 3;
    }
    snprintf(path, sizeof(path), "%s/tokenizer.json", model);
    h3_tokenizer *tokenizer = h3_tokenizer_load(path, error, sizeof(error));
    h3_llm *llm = tokenizer ? h3_llm_open(model, shaders, capacity, 0, error, sizeof(error)) : NULL;
    if (!llm) {
        emit_error(NULL, error[0] ? error : "cannot load the model");
        h3_tokenizer_free(tokenizer);
        release_gpu_lock();
        return 1;
    }
    const h3_llm_info *info = h3_llm_info_of(llm);
    float *logits = malloc((size_t)info->vocab * sizeof(*logits));
    h3_llm_sampler *sampler = h3_llm_sampler_new(info->vocab);
    if (!logits || !sampler) { emit_error(NULL, "out of memory"); return 1; }
    printf("{\"event\": \"ready\", \"layers\": %u, \"hidden\": %u, \"capacity\": %u, "
           "\"load_seconds\": %.2f, \"weight_bytes\": %zu, \"cache_bytes\": %zu, "
           "\"footprint_bytes\": %llu}\n", info->layers, info->hidden, info->capacity,
           info->load_seconds, info->weight_bytes, info->cache_bytes, footprint());
    fflush(stdout);

    pthread_t thread;
    pthread_create(&thread, NULL, reader, NULL);
    for (;;) {
        pthread_mutex_lock(&lock);
        while (!queued && !closing) pthread_cond_wait(&ready, &lock);
        if (closing) { pthread_mutex_unlock(&lock); break; }
        request *r = queue[0];
        memmove(queue, queue + 1, (size_t)(queued - 1) * sizeof(*queue));
        queued--;
        snprintf(current_id, sizeof(current_id), "%s", r->id ? r->id : "");
        atomic_store(&cancel_current, 0);
        pthread_mutex_unlock(&lock);
        generate(llm, tokenizer, sampler, logits, r);
        pthread_mutex_lock(&lock);
        current_id[0] = 0;
        pthread_mutex_unlock(&lock);
        request_free(r);
    }
    pthread_join(thread, NULL);
    for (int i = 0; i < queued; i++) {
        emit_error(queue[i]->id, "the worker is exiting");
        request_free(queue[i]);
    }
    free(logits);
    h3_llm_sampler_free(sampler);
    h3_llm_free(llm);
    h3_tokenizer_free(tokenizer);
    release_gpu_lock();
    printf("{\"event\": \"bye\"}\n");
    fflush(stdout);
    return 0;
}
