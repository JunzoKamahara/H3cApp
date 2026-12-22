#ifndef H3_ISSUE18_TRACE_H
#define H3_ISSUE18_TRACE_H

/* Issue #18 C4, test builds only: the arrays a reference turns into, written
 * out to compare the window's path with the API's bit for bit
 * (docs/plans/ISSUE18_UPLOADS.ja.md). Compiled only with -DH3_ISSUE18_TRACE
 * (make ISSUE18_TRACE=1); a released app has none of it - package_app.sh
 * refuses to sign one that has.
 *
 * It writes only when H3_ISSUE18_TRACE_DIR names an existing folder of this
 * user's with mode 0700: one run-* folder per generation, each array its own
 * file of little-endian values, and manifest.json last, only when every
 * write succeeded. Nothing the API receives chooses where. A stage written
 * twice for the same reference is an error. With H3_ISSUE18_TRACE_STOP=
 * references the generation stops with an error once the reference stages
 * are written (h3_trace_stop_requested), so it is never recorded as made. */

#if defined(H3_ISSUE18_TRACE)

#include <stddef.h>

/* A generation starts and ends; kind is "video" or "image". */
void h3_trace_begin(const char *kind);
void h3_trace_end(int completed);
int h3_trace_active(void);

/* The effective settings every compared run must share (no paths), and
 * notes that may differ (the files the references were read from). */
void h3_trace_setting_int(const char *key, long long value);
void h3_trace_setting_float(const char *key, double value);
void h3_trace_setting_str(const char *key, const char *value);
void h3_trace_info_str(const char *key, const char *value);
/* A reference as the engine opens it: its role and the SHA-256 of the file. */
void h3_trace_reference(long index, const char *role, const char *path);
/* "vae" or "saved"; both in one generation make it "mixed". */
void h3_trace_latent_source(const char *source);

/* One array: stage name, reference number (-1 for none), dtype ("f32",
 * "f16", "bf16" or "u8"), axis names, and its shape. */
void h3_trace_tensor(const char *stage, long ref, const char *dtype,
                     const char *layout, const size_t *shape, size_t rank,
                     const void *data);

/* Whether to stop here ("references"); a write failure stops too. */
int h3_trace_stop_requested(void);
/* The first failure, or NULL. */
const char *h3_trace_error(void);

#endif
#endif
