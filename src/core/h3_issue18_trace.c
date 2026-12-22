/* Issue #18 C4 test capture (h3_issue18_trace.h). Only with -DH3_ISSUE18_TRACE. */
#include "h3_issue18_trace.h"

#if defined(H3_ISSUE18_TRACE)

#include "h3_options.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the trace writes arrays as they are in memory: little-endian only"
#endif

typedef struct {
    char *data;
    size_t length, capacity;
} text_buffer;

typedef struct {
    char name[96];
    char file[112];
    char dtype[8];
    char layout[16];
    size_t shape[8];
    size_t rank;
} trace_entry;

static struct {
    int active, failed, stopped;
    char error[512];
    char folder[PATH_MAX];
    int folder_fd;
    char kind[16];
    char latent_source[16];
    text_buffer settings, info, references;
    trace_entry *entries;
    size_t count, capacity;
} trace;

static unsigned run_counter;

static void fail(const char *format, ...) {
    if (trace.failed) return;
    trace.failed = 1;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(trace.error, sizeof(trace.error), format, arguments);
    va_end(arguments);
    fprintf(stderr, "h3: issue18 trace: %s\n", trace.error);
}

static void append_raw(text_buffer *buffer, const char *text, size_t length) {
    if (trace.failed) return;
    if (buffer->length + length + 1 > buffer->capacity) {
        size_t capacity = buffer->capacity ? buffer->capacity : 256;
        while (capacity < buffer->length + length + 1) {
            if (capacity > SIZE_MAX / 2) { fail("text too long"); return; }
            capacity *= 2;
        }
        char *grown = realloc(buffer->data, capacity);
        if (!grown) { fail("out of memory"); return; }
        buffer->data = grown;
        buffer->capacity = capacity;
    }
    memcpy(buffer->data + buffer->length, text, length);
    buffer->length += length;
    buffer->data[buffer->length] = '\0';
}

static void append(text_buffer *buffer, const char *text) {
    append_raw(buffer, text, strlen(text));
}

static void append_json_string(text_buffer *buffer, const char *text) {
    append(buffer, "\"");
    for (const unsigned char *p = (const unsigned char *)(text ? text : "");
         *p; p++) {
        char escaped[8];
        if (*p == '"' || *p == '\\') {
            escaped[0] = '\\';
            escaped[1] = (char)*p;
            append_raw(buffer, escaped, 2);
        } else if (*p < 0x20) {
            snprintf(escaped, sizeof(escaped), "\\u%04x", *p);
            append(buffer, escaped);
        } else {
            append_raw(buffer, (const char *)p, 1);
        }
    }
    append(buffer, "\"");
}

/* "key": with a comma before every key but the first; a key given twice
 * is an error (the settings are compared whole). */
static void append_key(text_buffer *buffer, const char *key) {
    if (buffer->length) {
        text_buffer probe = {0};
        append(&probe, "\n");
        append_json_string(&probe, key);
        append(&probe, ":");
        int twice = probe.data && strstr(buffer->data, probe.data) != NULL;
        free(probe.data);
        if (twice) { fail("the setting %s was given twice", key); return; }
        append(buffer, ",");
    }
    append(buffer, "\n");
    append_json_string(buffer, key);
    append(buffer, ":");
}

static void reset(void) {
    if (trace.folder_fd >= 0 && trace.active) close(trace.folder_fd);
    free(trace.settings.data);
    free(trace.info.data);
    free(trace.references.data);
    free(trace.entries);
    memset(&trace, 0, sizeof(trace));
    trace.folder_fd = -1;
}

void h3_trace_begin(const char *kind) {
    if (trace.active) {
        fprintf(stderr, "h3: issue18 trace: a run was left open; dropped\n");
    }
    reset();
    const char *root = h3_option("H3_ISSUE18_TRACE_DIR");
    if (!root || !*root) return;
    trace.active = 1;
    snprintf(trace.kind, sizeof(trace.kind), "%s", kind ? kind : "");
    int root_fd = open(root, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    struct stat status;
    if (root_fd < 0 || fstat(root_fd, &status) != 0) {
        if (root_fd >= 0) close(root_fd);
        fail("cannot open %s: %s", root, strerror(errno));
        return;
    }
    if (!S_ISDIR(status.st_mode) || status.st_uid != getuid() ||
        (status.st_mode & 077) != 0) {
        close(root_fd);
        fail("%s must be a folder of this user's with mode 0700", root);
        return;
    }
    char stamp[32];
    time_t now = time(NULL);
    struct tm local;
    localtime_r(&now, &local);
    strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &local);
    char name[96];
    snprintf(name, sizeof(name), "run-%s-%d-%03u", stamp, (int)getpid(),
             ++run_counter);
    if (mkdirat(root_fd, name, 0700) != 0) {
        close(root_fd);
        fail("cannot make %s/%s: %s", root, name, strerror(errno));
        return;
    }
    trace.folder_fd = openat(root_fd, name,
                             O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    close(root_fd);
    if (trace.folder_fd < 0) {
        fail("cannot open %s/%s: %s", root, name, strerror(errno));
        return;
    }
    snprintf(trace.folder, sizeof(trace.folder), "%s/%s", root, name);
    fprintf(stderr, "h3: issue18 trace: writing to %s\n", trace.folder);
}

int h3_trace_active(void) { return trace.active; }

const char *h3_trace_error(void) {
    return trace.active && trace.failed ? trace.error : NULL;
}

void h3_trace_setting_int(const char *key, long long value) {
    if (!trace.active) return;
    char number[32];
    snprintf(number, sizeof(number), "%lld", value);
    append_key(&trace.settings, key);
    append(&trace.settings, number);
}

void h3_trace_setting_float(const char *key, double value) {
    if (!trace.active) return;
    char number[48];
    /* Exact: the value's bits as hexadecimal floating point, as text. */
    snprintf(number, sizeof(number), "%a", value);
    append_key(&trace.settings, key);
    append_json_string(&trace.settings, number);
}

void h3_trace_setting_str(const char *key, const char *value) {
    if (!trace.active) return;
    append_key(&trace.settings, key);
    if (value) append_json_string(&trace.settings, value);
    else append(&trace.settings, "null");
}

void h3_trace_info_str(const char *key, const char *value) {
    if (!trace.active) return;
    append_key(&trace.info, key);
    if (value) append_json_string(&trace.info, value);
    else append(&trace.info, "null");
}

static int file_sha256(const char *path, char hex[65]) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    CC_SHA256_CTX sha;
    CC_SHA256_Init(&sha);
    unsigned char block[1 << 16];
    for (;;) {
        ssize_t got = read(fd, block, sizeof(block));
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) { close(fd); return 0; }
        if (got == 0) break;
        CC_SHA256_Update(&sha, block, (CC_LONG)got);
    }
    close(fd);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &sha);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++)
        snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    return 1;
}

void h3_trace_reference(long index, const char *role, const char *path) {
    if (!trace.active || trace.failed) return;
    char hex[65] = "";
    if (path && !file_sha256(path, hex)) {
        fail("cannot read reference %ld (%s) to hash it", index, path);
        return;
    }
    char number[32];
    snprintf(number, sizeof(number), "%ld", index);
    if (trace.references.length) append(&trace.references, ",");
    append(&trace.references, "\n {\"index\": ");
    append(&trace.references, number);
    append(&trace.references, ", \"role\": ");
    append_json_string(&trace.references, role);
    append(&trace.references, ", \"path\": ");
    append_json_string(&trace.references, path ? path : "");
    append(&trace.references, ", \"sha256\": ");
    append_json_string(&trace.references, hex);
    append(&trace.references, "}");
}

void h3_trace_latent_source(const char *source) {
    if (!trace.active) return;
    if (!trace.latent_source[0])
        snprintf(trace.latent_source, sizeof(trace.latent_source), "%s", source);
    else if (strcmp(trace.latent_source, source))
        snprintf(trace.latent_source, sizeof(trace.latent_source), "mixed");
}

static size_t dtype_size(const char *dtype) {
    if (!strcmp(dtype, "f32")) return 4;
    if (!strcmp(dtype, "f16") || !strcmp(dtype, "bf16")) return 2;
    if (!strcmp(dtype, "u8")) return 1;
    return 0;
}

void h3_trace_tensor(const char *stage, long ref, const char *dtype,
                     const char *layout, const size_t *shape, size_t rank,
                     const void *data) {
    if (!trace.active || trace.failed) return;
    trace_entry entry;
    memset(&entry, 0, sizeof(entry));
    if (ref >= 0) snprintf(entry.name, sizeof(entry.name), "%s.%ld", stage, ref);
    else snprintf(entry.name, sizeof(entry.name), "%s", stage);
    for (size_t i = 0; i < trace.count; i++)
        if (!strcmp(trace.entries[i].name, entry.name)) {
            fail("%s was written twice", entry.name);
            return;
        }
    size_t unit = dtype_size(dtype);
    if (!unit || !layout || strlen(layout) != rank || !rank ||
        rank > sizeof(entry.shape) / sizeof(entry.shape[0]) || !data) {
        fail("%s: bad dtype, layout or shape", entry.name);
        return;
    }
    size_t values = 1;
    for (size_t i = 0; i < rank; i++) {
        if (!shape[i] || values > SIZE_MAX / shape[i]) {
            fail("%s: shape is empty or overflows", entry.name);
            return;
        }
        values *= shape[i];
        entry.shape[i] = shape[i];
    }
    if (values > SIZE_MAX / unit) {
        fail("%s: byte count overflows", entry.name);
        return;
    }
    size_t bytes = values * unit;
    entry.rank = rank;
    snprintf(entry.dtype, sizeof(entry.dtype), "%s", dtype);
    snprintf(entry.layout, sizeof(entry.layout), "%s", layout);
    snprintf(entry.file, sizeof(entry.file), "%s.bin", entry.name);
    int fd = openat(trace.folder_fd, entry.file,
                    O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        fail("cannot create %s: %s", entry.file, strerror(errno));
        return;
    }
    const unsigned char *cursor = data;
    size_t left = bytes;
    while (left) {
        size_t chunk = left > (1u << 30) ? (1u << 30) : left;
        ssize_t wrote = write(fd, cursor, chunk);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0) {
            close(fd);
            fail("short write to %s: %s", entry.file, strerror(errno));
            return;
        }
        cursor += wrote;
        left -= (size_t)wrote;
    }
    if (close(fd) != 0) {
        fail("cannot close %s: %s", entry.file, strerror(errno));
        return;
    }
    if (trace.count == trace.capacity) {
        size_t capacity = trace.capacity ? trace.capacity * 2 : 32;
        trace_entry *grown = realloc(trace.entries, capacity * sizeof(*grown));
        if (!grown) { fail("out of memory"); return; }
        trace.entries = grown;
        trace.capacity = capacity;
    }
    trace.entries[trace.count++] = entry;
}

int h3_trace_stop_requested(void) {
    if (!trace.active) return 0;
    if (trace.failed) return 1;
    const char *stop = h3_option("H3_ISSUE18_TRACE_STOP");
    if (stop && !strcmp(stop, "references")) {
        trace.stopped = 1;
        fprintf(stderr, "h3: issue18 trace: stopping after the references\n");
        return 1;
    }
    return 0;
}

static void write_file(const char *name, const text_buffer *text) {
    char temporary[128];
    snprintf(temporary, sizeof(temporary), ".%s.tmp", name);
    int fd = openat(trace.folder_fd, temporary,
                    O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) { fail("cannot create %s", name); return; }
    size_t left = text->length;
    const char *cursor = text->data;
    while (left) {
        ssize_t wrote = write(fd, cursor, left);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0) { close(fd); fail("short write to %s", name); return; }
        cursor += wrote;
        left -= (size_t)wrote;
    }
    if (close(fd) != 0 || renameat(trace.folder_fd, temporary,
                                   trace.folder_fd, name) != 0)
        fail("cannot finish %s", name);
}

void h3_trace_end(int completed) {
    if (!trace.active) return;
    const char *ended = completed ? "completed" :
        trace.stopped && !trace.failed ? "stopped_after_references" : "failed";
    if (trace.folder_fd >= 0 && !trace.failed && strcmp(ended, "failed")) {
        text_buffer manifest = {0};
        append(&manifest, "{\n\"kind\": ");
        append_json_string(&manifest, trace.kind);
        append(&manifest, ",\n\"ended\": ");
        append_json_string(&manifest, ended);
        append(&manifest, ",\n\"latent_source\": ");
        append_json_string(&manifest, trace.latent_source[0] ?
                                          trace.latent_source : "none");
        append(&manifest, ",\n\"settings\": {");
        if (trace.settings.data) append(&manifest, trace.settings.data);
        append(&manifest, "\n},\n\"info\": {\"references\": [");
        if (trace.references.data) append(&manifest, trace.references.data);
        append(&manifest, "]");
        if (trace.info.data) {
            append(&manifest, ",");
            append(&manifest, trace.info.data);
        }
        append(&manifest, "\n},\n\"tensors\": {");
        for (size_t i = 0; i < trace.count; i++) {
            const trace_entry *entry = &trace.entries[i];
            append(&manifest, i ? ",\n" : "\n");
            append_json_string(&manifest, entry->name);
            append(&manifest, ": {\"file\": ");
            append_json_string(&manifest, entry->file);
            append(&manifest, ", \"dtype\": ");
            append_json_string(&manifest, entry->dtype);
            append(&manifest, ", \"layout\": ");
            append_json_string(&manifest, entry->layout);
            append(&manifest, ", \"shape\": [");
            for (size_t d = 0; d < entry->rank; d++) {
                char number[32];
                snprintf(number, sizeof(number), "%s%zu", d ? ", " : "",
                         entry->shape[d]);
                append(&manifest, number);
            }
            append(&manifest, "]}");
        }
        append(&manifest, "\n}\n}\n");
        if (!trace.failed) write_file("manifest.json", &manifest);
        free(manifest.data);
    }
    if (trace.folder_fd >= 0 && (trace.failed || !strcmp(ended, "failed"))) {
        text_buffer note = {0};
        int failed = trace.failed;
        trace.failed = 0;  /* to let the note through append() */
        append(&note, failed ? trace.error : "the generation failed");
        append(&note, "\n");
        write_file("error.txt", &note);
        free(note.data);
    }
    fprintf(stderr, "h3: issue18 trace: run %s (%s, %zu arrays)\n",
            trace.folder, ended, trace.count);
    reset();
}

#else
typedef int h3_issue18_trace_unused;
#endif
