/* The engine's text rows of one prompt from Qwen3.5, an optional LoRA and a
 * projection (h3_qwen35_encoder.h), written for comparison with the
 * reference computation (tools/qwen35_phase0/encode.py, rows_diff.py). Not
 * in `make test`.
 *
 *   h3_qwen35_embed <Qwen3.5 folder> <projection.safetensors>
 *                   <lora.safetensors | -> <strength>
 *                   <prompt | @file | dump folder> <out.safetensors>
 *                   [shaders.metal]
 *
 * A dump folder (H3_TEXT_INPUT_DUMP: prompt.txt, inputs.txt, image_<n>.f32
 * and image_<n>.txt) gives the prompt and the pictures. Writes "embedding"
 * BF16 [tokens, 5120], "ids" I32 [tokens] and "tags" U8 [tokens]. */
#include "h3_qwen35_encoder.h"

#include <stdio.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void progress(int completed, int total, void *opaque) {
    (void)opaque;
    if (completed == total || completed % 5 == 0)
        fprintf(stderr, "text encoder %d/%d\n", completed, total);
}

static char *read_text(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *text = size >= 0 ? malloc((size_t)size + 1) : NULL;
    if (text && fread(text, 1, (size_t)size, file) == (size_t)size)
        text[size] = '\0';
    else {
        free(text);
        text = NULL;
    }
    fclose(file);
    return text;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s <Qwen3.5 folder> <projection> <lora|-> "
                        "<strength> <prompt|@file> <out.safetensors> "
                        "[shaders.metal]\n", argv[0]);
        return 2;
    }
    const char *shaders = argc > 7 ? argv[7] : "h3_shaders.metal";
    const char *lora = strcmp(argv[3], "-") ? argv[3] : NULL;
    float strength = strtof(argv[4], NULL);
    char *prompt = NULL;
    h3_qwen35_picture pictures[16];
    size_t picture_count = 0;
    struct stat info;
    if (stat(argv[5], &info) == 0 && S_ISDIR(info.st_mode)) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/prompt.txt", argv[5]);
        prompt = read_text(path);
        for (int n = 1; n <= 16; n++) {
            snprintf(path, sizeof(path), "%s/image_%d.txt", argv[5], n);
            FILE *size = fopen(path, "r");
            if (!size) break;
            int height = 0, width = 0;
            int read = fscanf(size, "%d %d", &height, &width);
            fclose(size);
            snprintf(path, sizeof(path), "%s/image_%d.f32", argv[5], n);
            FILE *data = fopen(path, "rb");
            size_t values = (size_t)3 * (size_t)height * (size_t)width;
            float *pixels = read == 2 && data ? malloc(values * sizeof(float)) : NULL;
            if (!pixels || fread(pixels, sizeof(float), values, data) != values) {
                fprintf(stderr, "cannot read %s\n", path);
                return 1;
            }
            fclose(data);
            pictures[picture_count++] = (h3_qwen35_picture){pixels, height, width};
        }
    } else {
        prompt = argv[5][0] == '@' ? read_text(argv[5] + 1) : strdup(argv[5]);
    }
    if (!prompt) {
        fprintf(stderr, "cannot read the prompt\n");
        return 1;
    }
    char error[512] = "";
    h3_text_embedding text = {0};
    uint32_t *ids = NULL;
    size_t count = 0;
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    if (!h3_qwen35_encode_pictures_bf16(argv[1], argv[2], lora, strength,
                                        shaders, prompt, pictures,
                                        picture_count, NULL, progress, NULL,
                                        &text, &ids, &count, error,
                                        sizeof(error))) {
        fprintf(stderr, "text encoder: %s\n", error);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    printf("%zu tokens (%zu pictures) in %.2f s\n", count, picture_count,
           (double)(end.tv_sec - start.tv_sec) +
           (double)(end.tv_nsec - start.tv_nsec) * 1e-9);
    size_t embedding_bytes = count * text.width * sizeof(uint16_t);
    size_t id_bytes = count * sizeof(int32_t);
    char header[640];
    int length = snprintf(header, sizeof(header),
        "{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%zu],"
        "\"data_offsets\":[0,%zu]},"
        "\"ids\":{\"dtype\":\"I32\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]},"
        "\"tags\":{\"dtype\":\"U8\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]}}",
        count, text.width, embedding_bytes,
        count, embedding_bytes, embedding_bytes + id_bytes,
        count, embedding_bytes + id_bytes, embedding_bytes + id_bytes + count);
    while (length % 8) header[length++] = ' ';
    int32_t *id_values = malloc(id_bytes);
    FILE *out = fopen(argv[6], "wb");
    if (!id_values || !out) {
        fprintf(stderr, "cannot create %s\n", argv[6]);
        return 1;
    }
    for (size_t index = 0; index < count; index++)
        id_values[index] = (int32_t)ids[index];
    uint64_t header_length = (uint64_t)length; /* little-endian host */
    int ok = fwrite(&header_length, 8, 1, out) == 1 &&
             fwrite(header, 1, (size_t)length, out) == (size_t)length &&
             fwrite(text.values, 1, embedding_bytes, out) == embedding_bytes &&
             fwrite(id_values, 1, id_bytes, out) == id_bytes;
    for (size_t index = 0; ok && index < count; index++) {
        uint8_t tag = text.tags ? text.tags[index] : 1;
        ok = fwrite(&tag, 1, 1, out) == 1;
    }
    ok = fclose(out) == 0 && ok;
    free(id_values);
    free(ids);
    free(prompt);
    h3_text_embedding_free(&text);
    if (!ok) {
        fprintf(stderr, "cannot write %s\n", argv[6]);
        return 1;
    }
    printf("wrote %s\n", argv[6]);
    return 0;
}
