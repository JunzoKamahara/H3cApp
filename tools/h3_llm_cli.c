/* h3_llm: text generation with a stock Qwen3-VL (the light text encoders'
 * 4B or 2B) on the engine's own GPU code. L1 of docs/plans/PROMPT_PLAN.ja.md.
 *
 *   h3_llm --model DIR (--ids FILE | --system FILE --user FILE)
 *          [--max-new N] [--teacher FILE] [--logits-out FILE]
 *          [--temperature T --top-p P --top-k K --seed S]
 *          [--capacity N] [--batch N] [--shaders PATH] [--check-incremental]
 *
 * --ids: the prompt as token IDs (whitespace, comma or JSON array).
 * --system/--user: plain UTF-8 files, put in Qwen's chat form and tokenized
 *   with the model's tokenizer.json.
 * --teacher: token IDs fed after the prompt one at a time (teacher forcing):
 *   the logits of every step are reported against the next forced token, to
 *   compare the decode path with a reference without letting one early
 *   difference change the rest.
 * --logits-out: every step's full logits, F32, appended row after row.
 * --check-incremental: also run the prompt as (all but its last token) then
 *   (its last token) and report how far those last logits are from the ones
 *   of the whole prompt at once.
 * Greedy unless --temperature is above 0. One JSON object on stdout.
 * The model folder is only read. */
#include "h3_llm.h"
#include "h3_llm_text.h"
#include "h3_tokenizer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static char *read_file(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *data = size >= 0 ? malloc((size_t)size + 1) : NULL;
    if (data && fread(data, 1, (size_t)size, file) != (size_t)size) {
        free(data);
        data = NULL;
    }
    fclose(file);
    if (data) data[size] = 0;
    return data;
}

static uint32_t *read_ids(const char *path, size_t *count) {
    char *text = read_file(path);
    if (!text) return NULL;
    size_t capacity = 1024, used = 0;
    uint32_t *ids = malloc(capacity * sizeof(*ids));
    for (char *cursor = text; ids && *cursor;) {
        if (*cursor >= '0' && *cursor <= '9') {
            char *end = NULL;
            unsigned long value = strtoul(cursor, &end, 10);
            if (used == capacity) {
                capacity *= 2;
                uint32_t *grown = realloc(ids, capacity * sizeof(*ids));
                if (!grown) { free(ids); ids = NULL; break; }
                ids = grown;
            }
            ids[used++] = (uint32_t)value;
            cursor = end;
        } else {
            cursor++;
        }
    }
    free(text);
    *count = used;
    return ids;
}

static void print_top(FILE *out, const float *logits, uint32_t vocab) {
    uint32_t top[5] = {0};
    for (int rank = 0; rank < 5; rank++) {
        uint32_t best = UINT32_MAX;
        for (uint32_t index = 0; index < vocab; index++) {
            int taken = 0;
            for (int other = 0; other < rank; other++) taken |= top[other] == index;
            if (!taken && (best == UINT32_MAX || logits[index] > logits[best])) best = index;
        }
        top[rank] = best;
        fprintf(out, "%s[%u, %.4f]", rank ? ", " : "", best, logits[best]);
    }
}

int main(int argc, char **argv) {
    const char *model = NULL, *ids_path = NULL, *system_path = NULL,
               *user_path = NULL, *teacher_path = NULL, *logits_path = NULL,
               *shaders = "h3_shaders.metal";
    uint32_t capacity = 4096, batch = 0, max_new = 256, top_k = 0;
    double temperature = 0.0, top_p = 1.0;
    uint64_t seed = 20261201;
    int check_incremental = 0;
    for (int index = 1; index < argc; index++) {
        const char *flag = argv[index];
        const char *value = index + 1 < argc ? argv[index + 1] : NULL;
#define TAKE(name) (!strcmp(flag, name) && value && (index++, 1))
        if (TAKE("--model")) model = value;
        else if (TAKE("--ids")) ids_path = value;
        else if (TAKE("--system")) system_path = value;
        else if (TAKE("--user")) user_path = value;
        else if (TAKE("--teacher")) teacher_path = value;
        else if (TAKE("--logits-out")) logits_path = value;
        else if (TAKE("--shaders")) shaders = value;
        else if (TAKE("--capacity")) capacity = (uint32_t)strtoul(value, NULL, 10);
        else if (TAKE("--batch")) batch = (uint32_t)strtoul(value, NULL, 10);
        else if (TAKE("--max-new")) max_new = (uint32_t)strtoul(value, NULL, 10);
        else if (TAKE("--temperature")) temperature = strtod(value, NULL);
        else if (TAKE("--top-p")) top_p = strtod(value, NULL);
        else if (TAKE("--top-k")) top_k = (uint32_t)strtoul(value, NULL, 10);
        else if (TAKE("--seed")) seed = strtoull(value, NULL, 10);
        else if (!strcmp(flag, "--check-incremental")) check_incremental = 1;
        else {
            fprintf(stderr, "h3_llm: unknown or incomplete argument %s\n", flag);
            return 2;
        }
#undef TAKE
    }
    if (!model || (!ids_path && !user_path)) {
        fprintf(stderr, "usage: h3_llm --model DIR (--ids FILE | --system FILE --user FILE) ...\n");
        return 2;
    }
    char error[1024] = {0};
    char path[4096];
    snprintf(path, sizeof(path), "%s/tokenizer.json", model);
    h3_tokenizer *tokenizer = h3_tokenizer_load(path, error, sizeof(error));
    if (!tokenizer) { fprintf(stderr, "h3_llm: %s\n", error); return 1; }

    size_t prompt_count = 0;
    uint32_t *prompt = NULL;
    if (ids_path) {
        prompt = read_ids(ids_path, &prompt_count);
    } else {
        char *system = system_path ? read_file(system_path) : NULL;
        char *user = read_file(user_path);
        if (user && (!system_path || system))
            prompt = h3_llm_chat_ids(tokenizer, system, user, &prompt_count, error, sizeof(error));
        free(system);
        free(user);
    }
    if (!prompt || !prompt_count) {
        fprintf(stderr, "h3_llm: cannot read the prompt\n");
        return 1;
    }
    size_t teacher_count = 0;
    uint32_t *teacher = teacher_path ? read_ids(teacher_path, &teacher_count) : NULL;
    if (teacher_path && !teacher) {
        fprintf(stderr, "h3_llm: cannot read %s\n", teacher_path);
        return 1;
    }

    h3_llm *llm = h3_llm_open(model, shaders, capacity, batch, error, sizeof(error));
    if (!llm) { fprintf(stderr, "h3_llm: %s\n", error); return 1; }
    const h3_llm_info *info = h3_llm_info_of(llm);
    float *logits = malloc((size_t)info->vocab * sizeof(*logits));
    float *other = malloc((size_t)info->vocab * sizeof(*other));
    h3_llm_sampler *sampler = h3_llm_sampler_new(info->vocab);
    FILE *logits_file = logits_path ? fopen(logits_path, "wb") : NULL;
    if (!logits || !other || !sampler || (logits_path && !logits_file)) {
        fprintf(stderr, "h3_llm: out of memory or cannot write %s\n",
                logits_path ? logits_path : "");
        return 1;
    }
    h3_llm_sampler_seed(sampler, seed);

    FILE *out = stdout;
    fprintf(out, "{\"model\": ");
    h3_llm_print_json_string(out, model);
    fprintf(out, ", \"layers\": %u, \"hidden\": %u, \"tied\": %s, \"load_seconds\": %.2f, "
            "\"weight_bytes\": %zu, \"cache_bytes\": %zu, \"prompt_ids\": [",
            info->layers, info->hidden, info->tied ? "true" : "false",
            info->load_seconds, info->weight_bytes, info->cache_bytes);
    for (size_t index = 0; index < prompt_count; index++)
        fprintf(out, "%s%u", index ? ", " : "", prompt[index]);
    fprintf(out, "]");

    if (check_incremental && prompt_count > 1) {
        if (!h3_llm_append(llm, prompt, prompt_count, other, error, sizeof(error)) ||
            !h3_llm_rewind(llm, 0) ||
            !h3_llm_append(llm, prompt, prompt_count - 1, NULL, error, sizeof(error)) ||
            !h3_llm_append(llm, prompt + prompt_count - 1, 1, logits, error, sizeof(error))) {
            fprintf(stderr, "h3_llm: %s\n", error);
            return 1;
        }
        double largest = 0.0;
        for (uint32_t index = 0; index < info->vocab; index++) {
            double gap = fabs((double)logits[index] - (double)other[index]);
            if (gap > largest) largest = gap;
        }
        fprintf(out, ", \"incremental\": {\"max_abs_logit_gap\": %.6f, "
                "\"same_argmax\": %s}", largest,
                h3_llm_argmax(logits, info->vocab) == h3_llm_argmax(other, info->vocab) ? "true" : "false");
        h3_llm_rewind(llm, 0);
    }

    double began = now();
    if (!h3_llm_append(llm, prompt, prompt_count, logits, error, sizeof(error))) {
        fprintf(stderr, "h3_llm: %s\n", error);
        return 1;
    }
    double prefill = now() - began;
    h3_gpu_stats before;
    h3_llm_gpu_stats(llm, &before);
    size_t steps = teacher ? teacher_count : max_new;
    uint32_t *generated = malloc((steps + 1) * sizeof(*generated));
    size_t made = 0;
    int finished = 0;
    fprintf(out, ", \"steps\": [");
    began = now();
    for (size_t step = 0; step < steps; step++) {
        if (logits_file) fwrite(logits, sizeof(*logits), info->vocab, logits_file);
        uint32_t best = h3_llm_argmax(logits, info->vocab);
        uint32_t next = teacher ? teacher[step] :
            temperature > 0.0 ? h3_llm_sample(sampler, logits, temperature, top_k, top_p) : best;
        fprintf(out, "%s{\"argmax\": %u, \"top\": [", step ? ", " : "", best);
        print_top(out, logits, info->vocab);
        fprintf(out, "]}");
        generated[made++] = next;
        if (!teacher && (next == H3_LLM_IM_END || next == H3_LLM_END_OF_TEXT)) { finished = 1; break; }
        if (step + 1 == steps) break;
        if (!h3_llm_append(llm, &next, 1, logits, error, sizeof(error))) {
            fprintf(stderr, "h3_llm: %s\n", error);
            return 1;
        }
    }
    double decode = now() - began;
    h3_gpu_stats after;
    h3_llm_gpu_stats(llm, &after);
    fprintf(out, "], \"generated\": [");
    for (size_t index = 0; index < made; index++)
        fprintf(out, "%s%u", index ? ", " : "", generated[index]);
    size_t text_count = made && finished ? made - 1 : made;
    char *text = h3_tokenizer_decode(tokenizer, generated, text_count, error, sizeof(error));
    fprintf(out, "], \"finished\": %s, \"text\": ", finished ? "true" : "false");
    h3_llm_print_json_string(out, text ? text : "");
    fprintf(out, ", \"prompt_tokens\": %zu, \"prefill_seconds\": %.3f, "
            "\"decode_tokens\": %zu, \"decode_seconds\": %.3f, \"decode_tokens_per_second\": %.2f, "
            "\"decode_encode_seconds\": %.3f, \"decode_wait_seconds\": %.3f, \"decode_gpu_seconds\": %.3f, "
            "\"decode_dispatches\": %llu}\n",
            prompt_count, prefill, made, decode,
            made > 1 && decode > 0 ? (double)(made - 1) / decode : 0.0,
            after.command_encode_seconds - before.command_encode_seconds,
            after.command_wait_seconds - before.command_wait_seconds,
            after.gpu_seconds - before.gpu_seconds,
            (unsigned long long)(after.direct_dispatches + after.mps_linear_dispatches + after.blit_copies -
                                 before.direct_dispatches - before.mps_linear_dispatches - before.blit_copies));
    free(text);
    if (logits_file) fclose(logits_file);
    free(generated);
    free(logits);
    free(other);
    h3_llm_sampler_free(sampler);
    free(prompt);
    free(teacher);
    h3_llm_free(llm);
    h3_tokenizer_free(tokenizer);
    return 0;
}
