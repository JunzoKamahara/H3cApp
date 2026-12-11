/* Helper for fitting a small text encoder to H3's own (docs/plans/
 * QWEN35_ENCODER_PLAN.ja.md, A.9): the text rows H3's Qwen3-VL-32B gives
 * for many prompts, one after the other, with the token IDs they belong
 * to. Text only. Not in `make test`.
 *
 *   h3_text_rows_batch <tokenizer.json> <text_encoder folder> <prompt dir>
 *                      <out dir> [shaders.metal]
 *
 * Every <prompt dir>/<name>.txt is one prompt, read as it is. Writes
 * <out dir>/<name>.safetensors with "embedding" BF16 [tokens, 5120] and
 * "ids" I32 [tokens]; a prompt whose file is already there is skipped, so
 * a stopped run can be started again. */
#include "h3_text_encoder.h"
#include "h3_tokenizer.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static char *read_text(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    char *text = NULL;
    long size = 0;
    if (fseek(file, 0, SEEK_END) == 0 && (size = ftell(file)) >= 0 &&
        fseek(file, 0, SEEK_SET) == 0 && (text = malloc((size_t)size + 1)) &&
        fread(text, 1, (size_t)size, file) == (size_t)size)
        text[size] = 0;
    else {
        free(text);
        text = NULL;
    }
    fclose(file);
    return text;
}

static int write_rows(const char *path, const h3_text_embedding *text,
                      const uint32_t *ids, size_t count) {
    size_t embedding_bytes = count * H3_TEXT_HIDDEN_SIZE * sizeof(uint16_t);
    size_t id_bytes = count * sizeof(int32_t);
    char header[512];
    int length = snprintf(header, sizeof(header),
        "{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%u],"
        "\"data_offsets\":[0,%zu]},"
        "\"ids\":{\"dtype\":\"I32\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]}}",
        count, H3_TEXT_HIDDEN_SIZE, embedding_bytes,
        count, embedding_bytes, embedding_bytes + id_bytes);
    while (length % 8) header[length++] = ' ';
    char partial[2048];
    snprintf(partial, sizeof(partial), "%s.part", path);
    int32_t *id_values = malloc(id_bytes ? id_bytes : 1);
    FILE *out = fopen(partial, "wb");
    if (!id_values || !out) {
        free(id_values);
        if (out) fclose(out);
        return 0;
    }
    for (size_t index = 0; index < count; index++)
        id_values[index] = (int32_t)ids[index];
    uint64_t header_length = (uint64_t)length; /* little-endian host */
    int ok = fwrite(&header_length, 8, 1, out) == 1 &&
             fwrite(header, 1, (size_t)length, out) == (size_t)length &&
             fwrite(text->values, 1, embedding_bytes, out) == embedding_bytes &&
             fwrite(id_values, 1, id_bytes, out) == id_bytes;
    ok = fclose(out) == 0 && ok;
    free(id_values);
    return ok && rename(partial, path) == 0;
}

static int by_name(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <tokenizer.json> <text_encoder folder> "
                        "<prompt dir> <out dir> [shaders.metal]\n", argv[0]);
        return 2;
    }
    const char *shaders = argc > 5 ? argv[5] : "h3_shaders.metal";
    char error[512] = "";
    h3_tokenizer *tokenizer = h3_tokenizer_load(argv[1], error, sizeof(error));
    if (!tokenizer) {
        fprintf(stderr, "tokenizer: %s\n", error);
        return 1;
    }
    DIR *directory = opendir(argv[3]);
    if (!directory) {
        fprintf(stderr, "cannot read %s\n", argv[3]);
        return 1;
    }
    char **names = NULL;
    size_t name_count = 0, capacity = 0;
    for (struct dirent *entry; (entry = readdir(directory));) {
        size_t length = strlen(entry->d_name);
        if (length < 5 || strcmp(entry->d_name + length - 4, ".txt")) continue;
        if (name_count == capacity) {
            capacity = capacity ? capacity * 2 : 256;
            names = realloc(names, capacity * sizeof(*names));
            if (!names) return 1;
        }
        names[name_count] = strdup(entry->d_name);
        if (!names[name_count]) return 1;
        names[name_count++][length - 4] = 0;
    }
    closedir(directory);
    qsort(names, name_count, sizeof(*names), by_name);
    mkdir(argv[4], 0755);

    size_t done = 0, skipped = 0, rows = 0;
    time_t started = time(NULL);
    for (size_t index = 0; index < name_count; index++) {
        char source[2048], target[2048];
        snprintf(source, sizeof(source), "%s/%s.txt", argv[3], names[index]);
        snprintf(target, sizeof(target), "%s/%s.safetensors", argv[4],
                 names[index]);
        struct stat status;
        if (stat(target, &status) == 0) {
            skipped++;
            continue;
        }
        char *prompt = read_text(source);
        uint32_t *ids = NULL;
        size_t count = 0;
        if (!prompt || !h3_tokenizer_encode(tokenizer, prompt, 1, &ids, &count,
                                            error, sizeof(error)) || !count) {
            fprintf(stderr, "%s: %s\n", names[index],
                    prompt ? (error[0] ? error : "empty prompt") : "unreadable");
            return 1;
        }
        h3_text_embedding text = {0};
        if (!h3_text_encode_bf16(argv[2], shaders, ids, count, NULL, NULL,
                                 &text, error, sizeof(error))) {
            fprintf(stderr, "%s: text encoder: %s\n", names[index], error);
            return 1;
        }
        if (text.tokens != count || text.width != H3_TEXT_HIDDEN_SIZE ||
            !write_rows(target, &text, ids, count)) {
            fprintf(stderr, "%s: cannot write %s ([%zu,%zu] for %zu tokens)\n",
                    names[index], target, text.tokens, text.width, count);
            return 1;
        }
        rows += count;
        done++;
        h3_text_embedding_free(&text);
        h3_tokenizer_ids_free(ids);
        free(prompt);
        if (done % 10 == 0 || index + 1 == name_count) {
            printf("%zu of %zu done (%zu skipped), %zu rows, %ld s\n",
                   done + skipped, name_count, skipped, rows,
                   (long)(time(NULL) - started));
            fflush(stdout);
        }
    }
    printf("finished: %zu written, %zu skipped, %zu rows, %ld s\n", done,
           skipped, rows, (long)(time(NULL) - started));
    h3_tokenizer_free(tokenizer);
    return 0;
}
