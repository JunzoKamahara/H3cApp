/* Final latents as safetensors (Issue #19 Phase 2): h3_av_latents_parse's
 * strict reading of the file H3cApp's API gives and takes, the H3LT file
 * reader, the writer and the digest. No GPU, no weights.
 *
 *   ./h3_av_latents_tests */
#include "h3.h"
#include "h3_private.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int checks;

static void check(int condition, const char *what) {
    checks++;
    if (condition) return;
    fprintf(stderr, "FAIL tests/test_av_latents.c: %s\n", what);
    exit(1);
}

/* 22 frames at 64x32: T 7, latent 2x4, A 37. */
enum { FRAMES = 22, WIDTH = 64, HEIGHT = 32, T = 7, LH = 2, LW = 4, A = 37 };
#define VIDEO_COUNT (24 * T * LH * LW)
#define AUDIO_COUNT (64 * A)

static float video_values[VIDEO_COUNT];
static float audio_values[AUDIO_COUNT];

static h3_av_latents sample(void) {
    h3_av_latents latents;
    memset(&latents, 0, sizeof(latents));
    latents.video = video_values;
    latents.audio = audio_values;
    latents.latent_t = T;
    latents.latent_h = LH;
    latents.latent_w = LW;
    latents.audio_t = A;
    latents.frames = FRAMES;
    latents.width = WIDTH;
    latents.height = HEIGHT;
    return latents;
}

typedef struct {
    unsigned char *data;
    size_t size;
} blob;

/* A file with this header text (padded with spaces) and data. */
static blob file_with(const char *header, const void *data, size_t data_size) {
    size_t length = strlen(header);
    size_t padded = (length + 7) & ~(size_t)7;
    blob out = {malloc(8 + padded + data_size), 8 + padded + data_size};
    for (int i = 0; i < 8; i++) out.data[i] = (unsigned char)((uint64_t)padded >> (8 * i));
    memcpy(out.data + 8, header, length);
    memset(out.data + 8 + length, ' ', padded - length);
    if (data_size) memcpy(out.data + 8 + padded, data, data_size);
    return out;
}

static unsigned char payload[(VIDEO_COUNT + AUDIO_COUNT) * 4 + 16];

#define VB (VIDEO_COUNT * 4)
#define AB (AUDIO_COUNT * 4)

static char header[4096];

static const char *make_header(const char *meta, const char *video, const char *audio) {
    snprintf(header, sizeof(header), "{\"__metadata__\":{%s},%s,%s}", meta, video, audio);
    return header;
}

#define META_OK "\"format_version\":\"1\",\"latent_space\":\"minimax-h3-av-normalized\"," \
    "\"model_family\":\"minimax-h3\",\"frames\":\"22\",\"fps\":\"24\",\"width\":\"64\",\"height\":\"32\""

static char video_entry[256], audio_entry[256];

static void entries(void) {
    snprintf(video_entry, sizeof(video_entry),
             "\"video_latent\":{\"dtype\":\"F32\",\"shape\":[24,%d,%d,%d],\"data_offsets\":[0,%d]}",
             T, LH, LW, VB);
    snprintf(audio_entry, sizeof(audio_entry),
             "\"audio_latent\":{\"dtype\":\"F32\",\"shape\":[32,2,%d],\"data_offsets\":[%d,%d]}",
             A, VB, VB + AB);
}

static void refused(const char *meta, const char *video, const char *audio,
                    size_t data_size, const char *what) {
    blob file = file_with(make_header(meta, video, audio), payload, data_size);
    h3_av_latents latents;
    char error[256] = "";
    check(!h3_av_latents_parse(file.data, file.size, &latents, error, sizeof(error)), what);
    check(error[0] != '\0', "a refusal gives a reason");
    check(latents.video == NULL && latents.audio == NULL, "a refusal leaves nothing");
    free(file.data);
}

int main(void) {
    for (int i = 0; i < VIDEO_COUNT; i++) video_values[i] = sinf((float)i * 0.37f) * 2.5f;
    for (int i = 0; i < AUDIO_COUNT; i++) audio_values[i] = cosf((float)i * 0.11f) * 1.5f;
    memcpy(payload, video_values, VB);
    memcpy(payload + VB, audio_values, AB);
    entries();
    char error[256];

    /* ---- the writer and the reader agree ---- */
    h3_av_latents original = sample();
    char digest[65];
    check(h3_av_latents_digest(&original, digest), "the digest of the sample");
    void *bytes = NULL;
    size_t size = 0;
    check(h3_av_latents_write(&original, &bytes, &size, error, sizeof(error)), "the sample is written");
    h3_av_latents back;
    check(h3_av_latents_parse(bytes, size, &back, error, sizeof(error)), "the written file is read");
    check(back.latent_t == T && back.latent_h == LH && back.latent_w == LW && back.audio_t == A &&
          back.frames == FRAMES && back.width == WIDTH && back.height == HEIGHT, "the shape comes back");
    check(!memcmp(back.video, video_values, VB) && !memcmp(back.audio, audio_values, AB),
          "the values come back");
    check(!strcmp(back.digest, digest), "the digest comes back");
    h3_av_latents_free(&back);
    check(back.video == NULL, "free empties");
    free(bytes);

    /* ---- the same latents, laid out otherwise ---- */
    {
        blob file = file_with(make_header(META_OK, video_entry, audio_entry), payload, VB + AB);
        check(h3_av_latents_parse(file.data, file.size, &back, error, sizeof(error)), "hand-made file");
        check(!strcmp(back.digest, digest), "same digest by hand");
        h3_av_latents_free(&back);
        free(file.data);
        /* Audio first, metadata last, other key order and spacing. */
        unsigned char swapped[VB + AB];
        memcpy(swapped, audio_values, AB);
        memcpy(swapped + AB, video_values, VB);
        char text[4096];
        snprintf(text, sizeof(text),
                 "{ \"audio_latent\" : {\"data_offsets\":[0,%d],\"shape\":[32,2,%d],\"dtype\":\"F32\"},\n"
                 "\"video_latent\":{\"shape\":[24,%d,%d,%d],\"dtype\":\"F32\",\"data_offsets\":[%d,%d]},"
                 "\"__metadata__\":{\"height\":\"32\",\"width\":\"64\",\"fps\":\"24\",\"frames\":\"22\","
                 "\"model_family\":\"minimax-h3\",\"latent_space\":\"minimax-h3-av-normalized\","
                 "\"format_version\":\"1\"} }", AB, A, T, LH, LW, AB, AB + VB);
        file = file_with(text, swapped, VB + AB);
        check(h3_av_latents_parse(file.data, file.size, &back, error, sizeof(error)), "reordered file");
        check(!strcmp(back.digest, digest) && !memcmp(back.video, video_values, VB), "reordered: same latents");
        h3_av_latents_free(&back);
        free(file.data);
    }

    /* ---- one value changed: another digest ---- */
    {
        float saved_video = video_values[5], saved_audio = audio_values[7];
        video_values[5] += 1.0f;
        char other[65];
        check(h3_av_latents_digest(&original, other) && strcmp(other, digest), "a changed video value");
        video_values[5] = saved_video;
        audio_values[7] += 1.0f;
        check(h3_av_latents_digest(&original, other) && strcmp(other, digest), "a changed audio value");
        audio_values[7] = saved_audio;
        check(h3_av_latents_digest(&original, other) && !strcmp(other, digest), "restored: same digest");
    }

    /* ---- refusals: the metadata ---- */
    refused("\"format_version\":\"2\",\"latent_space\":\"minimax-h3-av-normalized\",\"model_family\":\"minimax-h3\","
            "\"frames\":\"22\",\"fps\":\"24\",\"width\":\"64\",\"height\":\"32\"", video_entry, audio_entry, VB + AB,
            "format_version 2");
    refused("\"format_version\":\"1\",\"latent_space\":\"pixels\",\"model_family\":\"minimax-h3\","
            "\"frames\":\"22\",\"fps\":\"24\",\"width\":\"64\",\"height\":\"32\"", video_entry, audio_entry, VB + AB,
            "another latent_space");
    refused("\"format_version\":\"1\",\"latent_space\":\"minimax-h3-av-normalized\",\"model_family\":\"ltx\","
            "\"frames\":\"22\",\"fps\":\"24\",\"width\":\"64\",\"height\":\"32\"", video_entry, audio_entry, VB + AB,
            "another model_family");
    refused("\"format_version\":\"1\",\"latent_space\":\"minimax-h3-av-normalized\",\"model_family\":\"minimax-h3\","
            "\"frames\":\"22\",\"fps\":\"25\",\"width\":\"64\",\"height\":\"32\"", video_entry, audio_entry, VB + AB,
            "fps 25");
    refused("\"format_version\":\"1\",\"latent_space\":\"minimax-h3-av-normalized\",\"model_family\":\"minimax-h3\","
            "\"frames\":\"39\",\"fps\":\"24\",\"width\":\"64\",\"height\":\"32\"", video_entry, audio_entry, VB + AB,
            "frames that do not match T");
    refused("\"format_version\":\"1\",\"latent_space\":\"minimax-h3-av-normalized\",\"model_family\":\"minimax-h3\","
            "\"frames\":\"23\",\"fps\":\"24\",\"width\":\"64\",\"height\":\"32\"", video_entry, audio_entry, VB + AB,
            "frames off the 17k+5 grid");
    refused("\"format_version\":\"1\",\"latent_space\":\"minimax-h3-av-normalized\",\"model_family\":\"minimax-h3\","
            "\"frames\":\"22\",\"fps\":\"24\",\"width\":\"96\",\"height\":\"32\"", video_entry, audio_entry, VB + AB,
            "a width that does not match W");
    refused("\"format_version\":\"1\",\"latent_space\":\"minimax-h3-av-normalized\",\"model_family\":\"minimax-h3\","
            "\"frames\":\"022\",\"fps\":\"24\",\"width\":\"64\",\"height\":\"32\"", video_entry, audio_entry, VB + AB,
            "a leading zero");
    refused("\"format_version\":\"1\",\"latent_space\":\"minimax-h3-av-normalized\",\"model_family\":\"minimax-h3\","
            "\"frames\":\"22\",\"fps\":\"24\",\"width\":\"64\"", video_entry, audio_entry, VB + AB,
            "height left out");
    refused(META_OK ",\"source\":\"comfy\"", video_entry, audio_entry, VB + AB, "an unknown metadata key");
    refused(META_OK ",\"fps\":\"24\"", video_entry, audio_entry, VB + AB, "a metadata key twice");
    {
        blob file = file_with("{\"video_latent\":{\"dtype\":\"F32\",\"shape\":[24,7,2,4],\"data_offsets\":[0,1344]}}",
                              payload, VB);
        check(!h3_av_latents_parse(file.data, file.size, &back, error, sizeof(error)), "no metadata, no audio");
        free(file.data);
    }

    /* ---- refusals: the tensors ---- */
    char bad[256];
    snprintf(bad, sizeof(bad), "\"video_latent\":{\"dtype\":\"F16\",\"shape\":[24,%d,%d,%d],\"data_offsets\":[0,%d]}",
             T, LH, LW, VB);
    refused(META_OK, bad, audio_entry, VB + AB, "F16 video");
    snprintf(bad, sizeof(bad), "\"video_latent\":{\"dtype\":\"F32\",\"shape\":[1,24,%d,%d,%d],\"data_offsets\":[0,%d]}",
             T, LH, LW, VB);
    refused(META_OK, bad, audio_entry, VB + AB, "a batch dimension");
    snprintf(bad, sizeof(bad), "\"video_latent\":{\"dtype\":\"F32\",\"shape\":[16,%d,%d,%d],\"data_offsets\":[0,%d]}",
             T, LH, LW, VB);
    refused(META_OK, bad, audio_entry, VB + AB, "16 channels");
    snprintf(bad, sizeof(bad), "\"audio_latent\":{\"dtype\":\"F32\",\"shape\":[32,1,%d],\"data_offsets\":[%d,%d]}",
             A, VB, VB + AB);
    refused(META_OK, video_entry, bad, VB + AB, "mono audio");
    snprintf(bad, sizeof(bad), "\"audio_latent\":{\"dtype\":\"F32\",\"shape\":[32,2,%d],\"data_offsets\":[%d,%d]}",
             A + 1, VB, VB + AB + 256);
    refused(META_OK, video_entry, bad, VB + AB + 256, "audio of another length");
    snprintf(bad, sizeof(bad), "\"video_latent\":{\"dtype\":\"F32\",\"shape\":[24,%d,%d,%d],\"data_offsets\":[0,%d]}",
             T, LH, LW, VB - 4);
    refused(META_OK, bad, audio_entry, VB + AB, "offsets shorter than the shape");
    snprintf(bad, sizeof(bad), "\"audio_latent\":{\"dtype\":\"F32\",\"shape\":[32,2,%d],\"data_offsets\":[%d,%d]}",
             A, VB + 4, VB + AB + 4);
    refused(META_OK, video_entry, bad, VB + AB + 4, "a gap between the tensors");
    refused(META_OK, video_entry, audio_entry, VB + AB + 4, "a trailing byte");
    refused(META_OK, video_entry, audio_entry, VB + AB - 4, "data cut short");
    snprintf(bad, sizeof(bad), "\"video_latent\":{\"dtype\":\"F32\",\"shape\":[24,%d,%d,%d],\"data_offsets\":[0,%d]},"
             "\"extra\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}", T, LH, LW, VB);
    refused(META_OK, bad, audio_entry, VB + AB, "an extra tensor");
    snprintf(bad, sizeof(bad), "%s,%s", video_entry, video_entry);
    refused(META_OK, bad, audio_entry, VB + AB, "a tensor twice");
    snprintf(bad, sizeof(bad),
             "\"video_latent\":{\"dtype\":\"F32\",\"shape\":[24,18446744073709551615,2,4],\"data_offsets\":[0,%d]}", VB);
    refused(META_OK, bad, audio_entry, VB + AB, "a dimension that overflows");

    /* ---- refusals: the values ---- */
    {
        float nan_value = NAN, inf_value = INFINITY;
        memcpy(payload + 40, &nan_value, 4);
        refused(META_OK, video_entry, audio_entry, VB + AB, "NaN in the video");
        memcpy(payload + 40, &video_values[10], 4);
        memcpy(payload + VB + 8, &inf_value, 4);
        refused(META_OK, video_entry, audio_entry, VB + AB, "Inf in the audio");
        memcpy(payload + VB + 8, &audio_values[2], 4);
        blob file = file_with(make_header(META_OK, video_entry, audio_entry), payload, VB + AB);
        check(h3_av_latents_parse(file.data, file.size, &back, error, sizeof(error)), "restored payload reads");
        h3_av_latents_free(&back);
        free(file.data);
        float saved = video_values[3];
        video_values[3] = NAN;
        check(!h3_av_latents_write(&original, &bytes, &size, error, sizeof(error)) && bytes == NULL,
              "the writer refuses NaN");
        video_values[3] = saved;
    }

    /* ---- refusals: the framing ---- */
    {
        unsigned char tiny[4] = {0};
        check(!h3_av_latents_parse(tiny, sizeof(tiny), &back, error, sizeof(error)), "shorter than 8 bytes");
        unsigned char huge[16] = {0};
        huge[2] = 0x10; /* 1 MiB header */
        check(!h3_av_latents_parse(huge, sizeof(huge), &back, error, sizeof(error)), "header longer than allowed");
        blob file = file_with(make_header(META_OK, video_entry, audio_entry), payload, VB + AB);
        file.data[8 + strlen(header) - 1] = 'x';
        check(!h3_av_latents_parse(file.data, file.size, &back, error, sizeof(error)), "malformed JSON");
        free(file.data);
    }

    /* ---- the H3LT file save_latent_path writes ---- */
    {
        char path[] = "/tmp/h3_av_latents_testXXXXXX";
        int fd = mkstemp(path);
        check(fd >= 0, "a temporary file");
        close(fd);
        check(h3_latent_file_write(path, video_values, T, LH, LW, audio_values, A, FRAMES, error, sizeof(error)),
              "an H3LT file is written");
        check(h3_av_latents_read_file(path, &back, error, sizeof(error)), "the H3LT file is read");
        check(!strcmp(back.digest, digest) && back.width == WIDTH && back.height == HEIGHT && back.frames == FRAMES,
              "the H3LT file gives the same latents");
        h3_av_latents_free(&back);
        FILE *file = fopen(path, "ab");
        fputc(0, file);
        fclose(file);
        check(!h3_av_latents_read_file(path, &back, error, sizeof(error)), "an H3LT file with a byte too many");
        check(h3_latent_file_write(path, video_values, T, LH, LW, audio_values, A, 39, error, sizeof(error)),
              "an H3LT file with a wrong frame count is written");
        check(!h3_av_latents_read_file(path, &back, error, sizeof(error)), "its frame count is refused");
        /* P2-4: received latents written for initial_latent_path. */
        check(h3_av_latents_write_file(&original, path, error, sizeof(error)), "the latents are written as an H3LT file");
        check(h3_av_latents_read_file(path, &back, error, sizeof(error)) && !strcmp(back.digest, digest) &&
              back.frames == FRAMES && back.width == WIDTH, "the written H3LT file gives the same latents");
        h3_av_latents_free(&back);
        check(!h3_av_latents_write_file(&original, "/nonexistent-h3-folder/x.h3lt", error, sizeof(error)),
              "an unwritable path is refused");
        check(!h3_av_latents_write_file(NULL, path, error, sizeof(error)), "no latents are refused");
        remove(path);
        check(!h3_av_latents_read_file(path, &back, error, sizeof(error)), "a missing file");
    }

    /* ---- the largest size: 362 frames at 1344x768 ---- */
    {
        h3_temporal_shape temporal = h3_temporal(362);
        h3_av_latents large;
        memset(&large, 0, sizeof(large));
        large.latent_t = temporal.video_t;
        large.latent_h = 48;
        large.latent_w = 84;
        large.audio_t = temporal.audio_t;
        large.frames = 362;
        large.width = 1344;
        large.height = 768;
        size_t vc = (size_t)24 * large.latent_t * 48 * 84, ac = (size_t)64 * large.audio_t;
        large.video = calloc(vc, sizeof(float));
        large.audio = calloc(ac, sizeof(float));
        check(large.video && large.audio, "room for the largest latents");
        check(h3_av_latents_write(&large, &bytes, &size, error, sizeof(error)), "the largest latents are written");
        check(size < (size_t)48 << 20, "the largest file is under 48 MB");
        check(size <= h3_av_latents_max_file_size() &&
              h3_av_latents_max_file_size() - size <= H3_AV_LATENTS_MAX_HEADER + 8,
              "the largest file is within h3_av_latents_max_file_size");
        check(h3_av_latents_parse(bytes, size, &back, error, sizeof(error)), "and read");
        h3_av_latents_free(&back);
        free(bytes);
        large.width = 1376;
        large.latent_w = 86;
        check(!h3_av_latents_write(&large, &bytes, &size, error, sizeof(error)), "past the canvas limit");
        h3_av_latents_free(&large);
    }

    /* Encoding (P2-5): what is refused before any model file is read. */
    {
        static uint8_t frames[22 * 256 * 256 * 3];
        h3_av_latents out;
        const char *nowhere = "/nonexistent-h3-model";
        check(!h3_av_latents_encode(nowhere, frames, 23, 256, 256, NULL, 0, NULL, NULL, &out,
                                    error, sizeof(error)) && strstr(error, "17k + 5"),
              "encoding refuses 23 frames");
        check(!h3_av_latents_encode(nowhere, frames, 22, 250, 256, NULL, 0, NULL, NULL, &out,
                                    error, sizeof(error)), "encoding refuses a width off the grid");
        check(!h3_av_latents_encode(nowhere, frames, 22, 1376, 768, NULL, 0, NULL, NULL, &out,
                                    error, sizeof(error)), "encoding refuses a size past the canvas");
        check(!h3_av_latents_encode(nowhere, NULL, 22, 256, 256, NULL, 0, NULL, NULL, &out,
                                    error, sizeof(error)), "encoding refuses no frames");
        check(!h3_av_latents_encode(nowhere, frames, 22, 256, 256, (const float *)frames, -1, NULL,
                                    NULL, &out, error, sizeof(error)), "encoding refuses a negative sound length");
        check(out.video == NULL && out.audio == NULL, "a refusal leaves no latents");
        check(!h3_av_latents_encode(nowhere, frames, 22, 256, 256, NULL, 0, NULL, NULL, &out,
                                    error, sizeof(error)) && error[0], "a missing model is refused with a reason");
        int w = 0, h = 0, n = 0;
        check(!h3_media_probe("/nonexistent-h3-file.mp4", &w, &h, &n, error, sizeof(error)),
              "probing a missing file is refused");
        check(!h3_av_latents_from_media(nowhere, "/nonexistent-h3-file.mp4", 0, 256, 256, 22, 0, NULL, NULL,
                                        &out, error, sizeof(error)), "encoding a missing file is refused");
    }

    printf("ok: %d checks (final latents)\n", checks);
    return 0;
}
