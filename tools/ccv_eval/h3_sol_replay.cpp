// Replays one captured Sol Direct call (H3_DUMP_ATTENTION_QKV with
// H3_DUMP_ATTENTION_RAW: <prefix>.{q,k,v}.bf16 as the engine held them and
// <prefix>.q.json) through ccv's normal Sol route and the experimental one
// (ccv-sol-see-experiment.patch, docs/plans/SEE_SOL_ATTENTION_PLAN.ja.md
// P1), on identical inputs:
//   - bit equality: normal route at tau 0.5 / 1.0 against the experimental
//     route with every head at that tau (U05/I05, U10/I10), and the
//     position bias with lambda 0, c 0 (must be U05);
//   - isolation: one head at 1.0 among 0.5 leaves the other 55 heads'
//     output bit for bit as U05 and gives that head U10's output; a forced
//     head is all exact and leaves the others alone;
//   - r of the position bias on the GPU against h3_see_tile_hits on the CPU;
//   - route counts per head and by head group, errors against ccv's dense
//     int8 Direct attention (D) on the video rows, and, for sampled query
//     rows, against FP32 dense attention and the share of its softmax mass
//     left to summaries;
//   - GPU time per call (median of reps).
//
// Build (CCV = the patched ccv checkout, APP = this repository):
//   clang -O2 -c -I$APP/src/core $APP/src/model/h3_see.c -o h3_see.o
//   clang++ -std=c++17 -O3 -fblocks -I$CCV -I$CCV/lib -I$APP/src/model \
//     -I$APP/src/core -D HAVE_CBLAS -D HAVE_PTHREAD \
//     -D HAVE_ACCELERATE_FRAMEWORK -D USE_DISPATCH -D HAVE_MPS \
//     $APP/tools/ccv_eval/h3_sol_replay.cpp h3_see.o -o h3_sol_replay \
//     $CCV/lib/libccv.a -lm -lblas -lpthread -lc++ -framework Accelerate \
//     -framework Foundation -framework CoreML -framework IOSurface \
//     -framework Metal -framework QuartzCore -framework CoreVideo \
//     -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph
// Usage: h3_sol_replay in=<prefix> [groups=<groups.u8>|synthetic]
//          [reps=7] [csv=<per-head csv>] [samples=64]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "nnc/mfa/ccv_nnc_mfa.hpp"
extern "C" {
#include "h3_see.h"
}

static float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static float fp16_round(float x) { __fp16 h = (__fp16)x; return (float)h; }

static std::string slurp(const std::string &path) {
  std::ifstream f(path);
  std::stringstream s; s << f.rdbuf();
  return s.str();
}
static double json_number(const std::string &json, const char *key, double fallback) {
  std::string k = std::string("\"") + key + "\":";
  size_t at = json.find(k);
  if (at == std::string::npos) return fallback;
  return atof(json.c_str() + at + k.size());
}
static std::string json_string(const std::string &json, const char *key) {
  std::string k = std::string("\"") + key + "\": \"";
  size_t at = json.find(k);
  if (at == std::string::npos) return "";
  size_t end = json.find('"', at + k.size());
  return json.substr(at + k.size(), end - at - k.size());
}

struct Replay {
  MTL::Device *device;
  MTL::CommandQueue *queue;
  ccv_nnc_mfa_context_t *context;
  MTL::Buffer *q, *k, *v, *o;
  uint32_t T, H, P, J, QJ, words;
  ccv_nnc_mfa_sol_attention_params_t params;
};

// One call in its own command buffer; returns GPU milliseconds (<0: error).
static double run_sol(Replay &r, float tau, const ccv_nnc_mfa_sol_attention_experiment_t *x) {
  auto cb = r.queue->commandBuffer();
  auto batch = ccv_nnc_start_command_batch_from_command_buffer(cb, 0);
  MTL::Buffer *tensors[10] = { r.q, r.k, r.v, r.o };
  size_t offsets[10] = {};
  ccv_nnc_mfa_sol_attention_params_t p = r.params;
  p.tau = tau;
  if (x) ccv_nnc_mfa_encode_sol_attention_experiment(r.context, p, x, batch, tensors, offsets);
  else ccv_nnc_mfa_encode_sol_attention(r.context, p, batch, tensors, offsets);
  ccv_nnc_finish_command_batch(batch);
  cb->commit(); cb->waitUntilCompleted();
  if (cb->status() == MTL::CommandBufferStatusError) {
    fprintf(stderr, "%s\n", cb->error()->localizedDescription()->utf8String());
    return -1;
  }
  return (cb->GPUEndTime() - cb->GPUStartTime()) * 1e3;
}

static std::vector<uint16_t> take(Replay &r) {
  std::vector<uint16_t> out((size_t)r.H * r.T * 128);
  memcpy(out.data(), r.o->contents(), out.size() * 2);
  return out;
}

// Heads whose output differs from `a` (bitwise).
static std::vector<uint32_t> differing_heads(const Replay &r, const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
  std::vector<uint32_t> heads;
  size_t per = (size_t)r.T * 128;
  for (uint32_t h = 0; h < r.H; ++h)
    if (memcmp(a.data() + h * per, b.data() + h * per, per * 2)) heads.push_back(h);
  return heads;
}
static bool head_equal(const Replay &r, const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, uint32_t h) {
  size_t per = (size_t)r.T * 128;
  return !memcmp(a.data() + h * per, b.data() + h * per, per * 2);
}

struct Err { double err = 0, ref = 0; };
// Relative L2 per head over the video rows [P, T).
static std::vector<double> head_rel(const Replay &r, const std::vector<uint16_t> &x, const std::vector<uint16_t> &ref) {
  std::vector<double> out(r.H);
  // Blocks copy captured C++ objects: capture plain pointers only.
  const uint16_t *xp = x.data(), *rp = ref.data();
  double *op = out.data();
  const size_t T = r.T, P = r.P;
  dispatch_apply(r.H, dispatch_get_global_queue(0, 0), ^(size_t h) {
    double e = 0, n = 0;
    for (size_t i = (h * T + P) * 128; i < (h + 1) * T * 128; ++i) {
      double a = bf16_to_f32(xp[i]), b = bf16_to_f32(rp[i]);
      e += (a - b) * (a - b); n += b * b;
    }
    op[h] = n > 0 ? sqrt(e / n) : 0;
  });
  return out;
}
static double total_rel(const Replay &r, const std::vector<uint16_t> &x, const std::vector<uint16_t> &ref) {
  double e = 0, n = 0;
  for (uint32_t h = 0; h < r.H; ++h)
    for (size_t i = ((size_t)h * r.T + r.P) * 128; i < ((size_t)h + 1) * r.T * 128; ++i) {
      double a = bf16_to_f32(x[i]), b = bf16_to_f32(ref[i]);
      e += (a - b) * (a - b); n += b * b;
    }
  return n > 0 ? sqrt(e / n) : 0;
}
static double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}
static double quantile(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(q * (v.size() - 1) + 0.5))];
}

int main(int argc, char **argv) {
  std::map<std::string, std::string> arg;
  for (int i = 1; i < argc; ++i) {
    const char *eq = strchr(argv[i], '=');
    if (!eq) { fprintf(stderr, "argument %s is not key=value\n", argv[i]); return 2; }
    arg[std::string(argv[i], eq - argv[i])] = eq + 1;
  }
  if (!arg.count("in")) {
    fprintf(stderr, "usage: %s in=<prefix> [groups=<file>|synthetic] [reps=7] [csv=<file>] [samples=64]\n", argv[0]);
    return 2;
  }
  const std::string prefix = arg["in"];
  const std::string meta = slurp(prefix + ".q.json");
  if (meta.empty()) { fprintf(stderr, "cannot read %s.q.json\n", prefix.c_str()); return 2; }
  const uint32_t T = (uint32_t)json_number(meta, "rows", 0), H = (uint32_t)json_number(meta, "heads", 0);
  const uint32_t P = (uint32_t)json_number(meta, "video_target_start", 0);
  const uint32_t F = (uint32_t)json_number(meta, "latent_t", 0), TH = (uint32_t)json_number(meta, "token_h", 0),
                 TW = (uint32_t)json_number(meta, "token_w", 0);
  const unsigned layer = (unsigned)json_number(meta, "block", 0);
  const int step = (int)json_number(meta, "step", 0);
  const float scale = (float)json_number(meta, "scale", 1.0 / sqrt(128.0));
  const bool head_major = json_string(meta, "layout") == "head_major";
  const bool rne = json_string(meta, "sol_rounding") == "rne";
  const int reps = arg.count("reps") ? atoi(arg["reps"].c_str()) : 7;
  const uint32_t samples = arg.count("samples") ? (uint32_t)atoi(arg["samples"].c_str()) : 64;
  if (!T || H != 56 || json_number(meta, "head_dim", 0) != 128 || P > T) {
    fprintf(stderr, "unexpected shape in %s.q.json\n", prefix.c_str()); return 2;
  }
  const size_t count = (size_t)T * H * 128, bytes = count * 2;

  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  auto context = ccv_nnc_init_mfa_context(device.get());
  if (!ccv_nnc_mfa_context_supported(context) || !ccv_nnc_mfa_has_neural_accelerators(context)) {
    fprintf(stderr, "needs neural matrix accelerators\n"); return 2;
  }
  auto queue = NS::TransferPtr(device->newCommandQueue());
  Replay r = {};
  r.device = device.get(); r.queue = queue.get(); r.context = context;
  r.T = T; r.H = H; r.P = P; r.J = (T + 63) / 64; r.QJ = r.J; r.words = (r.J + 31) / 32;
  MTL::Buffer *in[3];
  const char *names[3] = { "q", "k", "v" };
  for (int i = 0; i < 3; ++i) {
    in[i] = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    std::ifstream file(prefix + "." + names[i] + ".bf16", std::ios::binary);
    std::vector<uint16_t> raw(count);
    file.read((char *)raw.data(), bytes);
    if ((size_t)file.gcount() != bytes) { fprintf(stderr, "size mismatch: %s\n", names[i]); return 2; }
    uint16_t *dst = (uint16_t *)in[i]->contents();
    if (head_major) memcpy(dst, raw.data(), bytes);
    else
      for (uint32_t t = 0; t < T; ++t)
        for (uint32_t h = 0; h < H; ++h)
          memcpy(dst + ((size_t)h * T + t) * 128, raw.data() + ((size_t)t * H + h) * 128, 256);
  }
  r.q = in[0]; r.k = in[1]; r.v = in[2];
  r.o = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
  ccv_nnc_mfa_sol_attention_params_t &p = r.params;
  p.N = H; p.H = 1; p.T = T; p.block_size = 64; p.query_block_size = 64;
  p.approximation_start = P; p.approximation_end = T; p.scale = scale;
  p.local_block_radius = 1; p.use_neural_accelerators = 1; p.bf16_io = rne ? 1 : 2;

  // Head groups of this layer: 1 temporal, 0 spatial.
  std::vector<uint8_t> temporal(H, 0);
  std::string groups_name = arg.count("groups") ? arg["groups"] : "synthetic";
  if (groups_name == "synthetic") {
    // Not SEE-Attn's labels: a fixed 30/26 split that moves with the layer,
    // for the plumbing only (the real file needs the publisher's terms).
    for (uint32_t h = 0; h < H; ++h) temporal[h] = ((h * 37 + layer * 11) % 56) < 30;
  } else {
    std::ifstream file(groups_name, std::ios::binary);
    std::vector<uint8_t> all(50 * 56);
    file.read((char *)all.data(), all.size());
    if ((size_t)file.gcount() != all.size() || layer >= 50) { fprintf(stderr, "bad groups file\n"); return 2; }
    for (uint32_t h = 0; h < H; ++h) temporal[h] = all[layer * 56 + h];
  }
  uint32_t n_temporal = 0;
  for (uint8_t t : temporal) n_temporal += t;

  // Tiles for the position bias (shift on), this layer's shape.
  std::vector<h3_see_tile> tiles(r.J);
  char error[256];
  int cells = 0;
  bool have_tiles = h3_see_build_tiles(tiles.data(), r.J, 64, T, P, F, TH, TW, layer, 1, &cells, error, sizeof(error));
  if (!have_tiles) fprintf(stderr, "no position tiles: %s\n", error);
  MTL::Buffer *tile_buffer = have_tiles ? device->newBuffer(tiles.data(), r.J * sizeof(h3_see_tile), MTL::ResourceStorageModeShared) : nullptr;
  MTL::Buffer *counters = device->newBuffer(H * 16, MTL::ResourceStorageModeShared);
  MTL::Buffer *bits = device->newBuffer((size_t)H * r.QJ * r.words * 4, MTL::ResourceStorageModeShared);
  MTL::Buffer *r_out = device->newBuffer((size_t)r.QJ * r.J * 4, MTL::ResourceStorageModeShared);

  printf("in=%s T=%u P=%u F=%u H=%u W=%u layer=%u step=%d layout=%s rounding=%s groups=%s (%u temporal)\n",
         prefix.c_str(), T, P, F, TH, TW, layer, step, head_major ? "head_major" : "row_major",
         rne ? "rne" : "legacy", groups_name.c_str(), n_temporal);

  // D: ccv dense int8 Direct, BF16 head-major as in the app.
  {
    ccv_nnc_mfa_attention_params_t d = {};
    d.R = T; d.C = T; d.D = 128; d.output_rows = T; d.K_trans = 1; d.alpha = scale;
    d.use_neural_accelerators = 1; d.use_quantized_attention = 1;
    d.data_type = MTL::DataTypeBFloat; d.Hq = 1; d.Hk = 1; d.batched = 1; d.batch_dims_q[0] = H;
    auto cb = queue->commandBuffer();
    auto batch = ccv_nnc_start_command_batch_from_command_buffer(cb, 0);
    MTL::Buffer *tensors[10] = { r.q, r.k, r.v, r.o };
    size_t offsets[10] = {};
    ccv_nnc_mfa_encode_attention(context, d, batch, tensors, offsets);
    ccv_nnc_finish_command_batch(batch);
    cb->commit(); cb->waitUntilCompleted();
    if (cb->status() == MTL::CommandBufferStatusError) { fprintf(stderr, "dense failed\n"); return 1; }
  }
  const std::vector<uint16_t> D = take(r);

  auto experiment = [&](std::vector<float> &tau) {
    ccv_nnc_mfa_sol_attention_experiment_t x = {};
    x.head_tau = tau.data(); x.force_exact_head = -1; x.debug_head = -1;
    x.tau_min = 0.1f; x.tau_max = 1.5f;
    return x;
  };
  auto read_counts = [&](std::vector<uint32_t> &out) {
    out.assign((uint32_t *)counters->contents(), (uint32_t *)counters->contents() + H * 4);
  };
  auto zero_counts = [&]() { memset(counters->contents(), 0, H * 16); };
  int failures = 0;
  auto check = [&](bool ok, const char *what) {
    printf("  %-58s %s\n", what, ok ? "ok" : "FAILED");
    failures += !ok;
  };

  // --- Bit equality -------------------------------------------------------
  printf("identity and isolation:\n");
  std::vector<float> t05(H, 0.5f), t10(H, 1.0f), t075(H, 0.75f);
  if (run_sol(r, 0.5f, nullptr) < 0) return 1;
  const std::vector<uint16_t> U05 = take(r);
  if (run_sol(r, 1.0f, nullptr) < 0) return 1;
  const std::vector<uint16_t> U10 = take(r);
  if (run_sol(r, 0.75f, nullptr) < 0) return 1;
  const std::vector<uint16_t> U075 = take(r);
  auto x = experiment(t05);
  x.counters = counters; zero_counts();
  x.route_bits_out = bits;
  if (run_sol(r, 0.5f, &x) < 0) return 1;
  const std::vector<uint16_t> I05 = take(r);
  std::vector<uint32_t> c05; read_counts(c05);
  std::vector<uint32_t> bits05((uint32_t *)bits->contents(), (uint32_t *)bits->contents() + (size_t)H * r.QJ * r.words);
  check(I05 == U05, "I05 output == U05 (all heads, bitwise)");
  x = experiment(t10); x.counters = counters; zero_counts();
  if (run_sol(r, 1.0f, &x) < 0) return 1;
  const std::vector<uint16_t> I10 = take(r);
  std::vector<uint32_t> c10; read_counts(c10);
  check(I10 == U10, "I10 output == U10 (all heads, bitwise)");
  check(U05 != U10, "U05 differs from U10 (the test can fail)");
  for (uint32_t head : { 0u, 27u, 55u }) {
    std::vector<float> one = t05; one[head] = 1.0f;
    x = experiment(one);
    if (run_sol(r, 0.5f, &x) < 0) return 1;
    std::vector<uint16_t> out = take(r);
    std::vector<uint32_t> changed = differing_heads(r, U05, out);
    bool others = changed.empty() || (changed.size() == 1 && changed[0] == head);
    char what[96];
    snprintf(what, sizeof(what), "head %u at 1.0: other 55 heads == U05", head);
    check(others, what);
    snprintf(what, sizeof(what), "head %u at 1.0: that head == U10's head %u", head, head);
    check(head_equal(r, out, U10, head), what);
  }
  {
    x = experiment(t05); x.force_exact_head = 27; x.counters = counters; zero_counts();
    if (run_sol(r, 0.5f, &x) < 0) return 1;
    std::vector<uint16_t> out = take(r);
    std::vector<uint32_t> cf; read_counts(cf);
    std::vector<uint32_t> changed = differing_heads(r, U05, out);
    check(changed.size() == 1 && changed[0] == 27, "forced head 27: only head 27 changes");
    check(cf[27 * 4 + 2] == cf[27 * 4 + 0] - cf[27 * 4 + 1], "forced head 27: every unprotected pair exact");
    check(cf[26 * 4 + 2] == c05[26 * 4 + 2], "forced head 27: head 26's count as I05");
  }
  std::vector<uint8_t> group_ts(H);
  for (uint32_t h = 0; h < H; ++h) group_ts[h] = temporal[h] ? 1 : 2;
  if (have_tiles && cells) {
    x = experiment(t05); x.head_group = group_ts.data(); x.position_tiles = tile_buffer;
    if (run_sol(r, 0.5f, &x) < 0) return 1;
    check(take(r) == U05, "position TS, lambda 0, c 0: output == U05");
    // r on the GPU against the CPU, for one temporal and one spatial head.
    for (int want_temporal = 1; want_temporal >= 0; --want_temporal) {
      uint32_t head = 0;
      while (head < H && temporal[head] != want_temporal) ++head;
      if (head == H) continue;
      x = experiment(t05); x.head_group = group_ts.data(); x.position_tiles = tile_buffer;
      x.lambda = 1.0f; x.debug_head = (int)head; x.r_out = r_out;
      for (size_t i = 0; i < (size_t)r.QJ * r.J; ++i) ((float *)r_out->contents())[i] = -2;
      if (run_sol(r, 0.5f, &x) < 0) return 1;
      const float *gpu = (const float *)r_out->contents();
      double worst = 0; size_t compared = 0, missing = 0;
      for (uint32_t qb = 0; qb < r.QJ; ++qb)
        for (uint32_t j = 0; j < r.J; ++j) {
          bool candidate = qb * 64 >= P && j * 64 >= P && (qb > j ? qb - j : j - qb) > 1;
          float g = gpu[(size_t)qb * r.J + j];
          if (!candidate) { missing += g != -1.0f; continue; }
          double pairs = (double)tiles[qb].count * tiles[j].count;
          double cpu = pairs ? h3_see_tile_hits(&tiles[qb], &tiles[j], want_temporal) / pairs : 0;
          worst = std::max(worst, fabs(cpu - g)); ++compared;
        }
      char what[96];
      snprintf(what, sizeof(what), "r on GPU == CPU, %s head %u (%zu pairs, max diff %.2g)",
               want_temporal ? "temporal" : "spatial", head, compared, worst);
      check(worst < 1e-6 && missing == 0, what);
    }
  }

  // --- Routes by group ----------------------------------------------------
  auto summarize = [&](const char *name, const std::vector<uint32_t> &c) {
    double pairs[2] = {}, prot[2] = {}, exact[2] = {};
    for (uint32_t h = 0; h < H; ++h) {
      int g = temporal[h];
      pairs[g] += c[h * 4]; prot[g] += c[h * 4 + 1]; exact[g] += c[h * 4 + 2];
    }
    double all = pairs[0] + pairs[1], unprot = all - prot[0] - prot[1];
    printf("  %-8s protected %.2f%% of pairs; exact among the rest: all %.2f%%, temporal %.2f%%, spatial %.2f%%; exact of all pairs %.2f%%\n",
           name, 100 * (prot[0] + prot[1]) / all, 100 * (exact[0] + exact[1]) / unprot,
           100 * exact[1] / (pairs[1] - prot[1]), 100 * exact[0] / (pairs[0] - prot[0]),
           100 * (prot[0] + prot[1] + exact[0] + exact[1]) / all);
  };
  printf("routes (%u query groups x %u key blocks per head):\n", r.QJ, r.J);
  summarize("U05", c05);
  summarize("U10", c10);

  // --- Candidates: errors and routes --------------------------------------
  struct Candidate { std::string name; std::vector<float> tau; int position; float lambda; std::vector<uint32_t> counts; std::vector<uint16_t> out; };
  std::vector<Candidate> cands;
  auto add = [&](const std::string &name, std::vector<float> tau, int position, float lambda) {
    cands.push_back({ name, tau, position, lambda, {}, {} });
  };
  std::vector<float> at(H), as(H);
  for (uint32_t h = 0; h < H; ++h) { at[h] = temporal[h] ? 0.5f : 1.0f; as[h] = temporal[h] ? 1.0f : 0.5f; }
  add("U05", t05, 0, 0); add("U075", t075, 0, 0); add("U10", t10, 0, 0);
  add("AT", at, 0, 0); add("AS", as, 0, 0);
  if (have_tiles && cells) {
    for (float lambda : { 0.5f, 1.0f }) {
      char name[32];
      snprintf(name, sizeof(name), "B2T-l%.1f", lambda); add(name, t05, 1, lambda);
      snprintf(name, sizeof(name), "B2S-l%.1f", lambda); add(name, t05, 2, lambda);
      snprintf(name, sizeof(name), "B2TS-l%.1f", lambda); add(name, t05, 3, lambda);
    }
  }
  std::vector<uint8_t> groups(H);
  for (auto &c : cands) {
    for (uint32_t h = 0; h < H; ++h)
      groups[h] = (temporal[h] && (c.position & 1)) ? 1 : (!temporal[h] && (c.position & 2)) ? 2 : 0;
    x = experiment(c.tau); x.counters = counters; zero_counts();
    if (c.position) { x.head_group = groups.data(); x.position_tiles = tile_buffer; x.lambda = c.lambda; }
    x.route_bits_out = bits;
    if (run_sol(r, c.tau[0], &x) < 0) return 1;
    c.out = take(r);
    read_counts(c.counts);
  }

  // Sampled query rows: FP32 dense reference and missed softmax mass.
  std::vector<uint32_t> rows;
  if (T > P + 64 && samples) {
    uint32_t tiles_video = (T - P) / 64;
    for (uint32_t s = 0; s < samples; ++s) {
      uint32_t tile = (uint32_t)((uint64_t)(s / 8) * tiles_video / std::max(1u, samples / 8));
      rows.push_back(P + tile * 64 + (s % 8) * 8 + 3);
    }
    rows.erase(std::remove_if(rows.begin(), rows.end(), [&](uint32_t x) { return x >= T; }), rows.end());
  }
  const uint16_t *Q = (const uint16_t *)r.q->contents(), *K = (const uint16_t *)r.k->contents(), *V = (const uint16_t *)r.v->contents();
  // exact[h][s][d] and the probabilities per key block [h][s][J].
  std::vector<float> ref_out((size_t)H * rows.size() * 128), block_mass((size_t)H * rows.size() * r.J);
  const uint32_t *rows_p = rows.data();
  const size_t nrows = rows.size(), J = r.J;
  float *ref_p = ref_out.data(), *mass_p = block_mass.data();
  dispatch_apply(H * nrows, dispatch_get_global_queue(0, 0), ^(size_t job) {
    size_t h = job / nrows, s = job % nrows;
    uint32_t row = rows_p[s];
    float q[128];
    for (int d = 0; d < 128; ++d) q[d] = bf16_to_f32(Q[((size_t)h * T + row) * 128 + d]);
    std::vector<float> score(T);
    float m = -INFINITY;
    for (uint32_t j = 0; j < T; ++j) {
      const uint16_t *kj = K + ((size_t)h * T + j) * 128;
      float dot = 0;
      for (int d = 0; d < 128; ++d) dot += q[d] * bf16_to_f32(kj[d]);
      score[j] = dot * scale; m = std::max(m, score[j]);
    }
    double sum = 0, acc[128] = {};
    for (uint32_t j = 0; j < T; ++j) { double e = exp((double)score[j] - m); score[j] = (float)e; sum += e; }
    float *mass = mass_p + (h * nrows + s) * J;
    for (uint32_t j = 0; j < T; ++j) {
      mass[j / 64] += (float)(score[j] / sum);
      const uint16_t *vj = V + ((size_t)h * T + j) * 128;
      for (int d = 0; d < 128; ++d) acc[d] += score[j] * bf16_to_f32(vj[d]);
    }
    for (int d = 0; d < 128; ++d) ref_p[(h * nrows + s) * 128 + d] = (float)(acc[d] / sum);
  });
  (void)fp16_round;

  printf("candidates (video rows; D = ccv dense int8 Direct; F32 = dense FP32 on %zu sampled rows):\n", rows.size());
  printf("  %-10s %7s %7s %7s | %9s %9s %9s %9s | %9s %9s\n", "name", "exact%", "T ex%", "S ex%",
         "relD all", "relD med", "relD p95", "relD max", "relF32", "missed");
  FILE *csv = arg.count("csv") ? fopen(arg["csv"].c_str(), "w") : nullptr;
  if (csv) fprintf(csv, "candidate,layer,step,head,group,tau,pairs,protected,exact,rel_dense,rel_f32,missed_mass\n");
  // U05's and each candidate's routes are re-run with route bits for the missed mass.
  for (auto &c : cands) {
    for (uint32_t h = 0; h < H; ++h)
      groups[h] = (temporal[h] && (c.position & 1)) ? 1 : (!temporal[h] && (c.position & 2)) ? 2 : 0;
    x = experiment(c.tau); x.route_bits_out = bits;
    if (c.position) { x.head_group = groups.data(); x.position_tiles = tile_buffer; x.lambda = c.lambda; }
    if (run_sol(r, c.tau[0], &x) < 0) return 1;
    const uint32_t *rb = (const uint32_t *)bits->contents();
    std::vector<double> rel = head_rel(r, c.out, D);
    std::vector<double> relf(H, 0), missed(H, 0);
    for (uint32_t h = 0; h < H; ++h) {
      double e = 0, n = 0, miss = 0;
      for (size_t s = 0; s < rows.size(); ++s) {
        uint32_t qb = rows[s] / 64;
        const uint32_t *word = rb + ((size_t)h * r.QJ + qb) * r.words;
        const float *mass = &block_mass[(h * rows.size() + s) * r.J];
        for (uint32_t j = 0; j < r.J; ++j)
          if (!((word[j / 32] >> (j % 32)) & 1)) miss += mass[j];
        for (int d = 0; d < 128; ++d) {
          double a = bf16_to_f32(c.out[((size_t)h * T + rows[s]) * 128 + d]), b = ref_out[(h * rows.size() + s) * 128 + d];
          e += (a - b) * (a - b); n += b * b;
        }
      }
      relf[h] = n > 0 ? sqrt(e / n) : 0;
      missed[h] = rows.empty() ? 0 : miss / rows.size();
    }
    double pairs[2] = {}, prot[2] = {}, exact[2] = {};
    for (uint32_t h = 0; h < H; ++h) {
      int g = temporal[h];
      pairs[g] += c.counts[h * 4]; prot[g] += c.counts[h * 4 + 1]; exact[g] += c.counts[h * 4 + 2];
      if (csv) fprintf(csv, "%s,%u,%d,%u,%c,%.3f,%u,%u,%u,%.6f,%.6f,%.6f\n", c.name.c_str(), layer, step, h,
                       temporal[h] ? 'T' : 'S', c.tau[h], c.counts[h * 4], c.counts[h * 4 + 1], c.counts[h * 4 + 2],
                       rel[h], relf[h], missed[h]);
    }
    double unprot = pairs[0] + pairs[1] - prot[0] - prot[1];
    printf("  %-10s %7.2f %7.2f %7.2f | %9.5f %9.5f %9.5f %9.5f | %9.5f %9.5f\n", c.name.c_str(),
           100 * (exact[0] + exact[1]) / unprot, 100 * exact[1] / std::max(1.0, pairs[1] - prot[1]),
           100 * exact[0] / std::max(1.0, pairs[0] - prot[0]), total_rel(r, c.out, D), median(rel),
           quantile(rel, 0.95), *std::max_element(rel.begin(), rel.end()), median(relf), median(missed));
  }
  if (csv) fclose(csv);

  // --- GPU time -----------------------------------------------------------
  printf("GPU time per call, median of %d (ms):\n", reps);
  struct Timed { const char *name; float tau; const ccv_nnc_mfa_sol_attention_experiment_t *x; };
  auto e05 = experiment(t05);
  auto e05c = experiment(t05); e05c.counters = counters;
  auto e10 = experiment(t10);
  auto eb2 = experiment(t05); eb2.head_group = group_ts.data(); eb2.position_tiles = tile_buffer; eb2.lambda = 1.0f;
  std::vector<Timed> timed = { { "U05 normal route", 0.5f, nullptr }, { "I05 experimental route", 0.5f, &e05 },
                               { "I05 + counters", 0.5f, &e05c }, { "U10 normal route", 1.0f, nullptr },
                               { "I10 experimental route", 1.0f, &e10 } };
  if (have_tiles && cells) timed.push_back({ "B2TS lambda 1 (tiles)", 0.5f, &eb2 });
  for (int warm = 0; warm < 2; ++warm)
    for (auto &t : timed) run_sol(r, t.tau, t.x);
  std::vector<std::vector<double>> times(timed.size());
  for (int rep = 0; rep < reps; ++rep)
    for (size_t i = 0; i < timed.size(); ++i) times[i].push_back(run_sol(r, timed[i].tau, timed[i].x));
  for (size_t i = 0; i < timed.size(); ++i) {
    auto &v = times[i];
    printf("  %-26s %8.3f (min %.3f, max %.3f)\n", timed[i].name, median(v),
           *std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end()));
  }
  printf("experiment buffers: tiles %zu B, counters %u B, route bits %zu B (diagnostic), r %zu B (diagnostic)\n",
         have_tiles ? r.J * sizeof(h3_see_tile) : 0, H * 16, (size_t)H * r.QJ * r.words * 4, (size_t)r.QJ * r.J * 4);
  printf("%s\n", failures ? "SOME CHECKS FAILED" : "all checks passed");
  ccv_nnc_deinit_mfa_context(context);
  return failures ? 1 : 0;
}
