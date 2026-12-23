// Bitwise checks for the Muse-Glimmer QPN sibling pairs.
//
// The test runs the same two-product graph with LLAMA_QPN_GROUP=0 and =1 in
// child processes. Both weight tensors are repacked through the CUDA backend
// registry, so a passing case proves that the fused launch is used and that
// its outputs are identical to the two separate launches.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct weight {
    ggml_type            type;
    int64_t              K, R;
    std::vector<uint8_t> q;
};

static weight make_weight(ggml_type type, int64_t K, int64_t R, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> f((size_t) K*R);
    for (auto & v : f) {
        v = nd(rng);
    }
    weight w { type, K, R, std::vector<uint8_t>(ggml_row_size(type, K)*R) };
    ggml_quantize_chunk(type, f.data(), w.q.data(), 0, R, K, nullptr);
    return w;
}

static std::vector<float> make_x(int64_t K, int64_t C, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) K*C);
    for (auto & v : x) {
        v = nd(rng);
    }
    return x;
}

static int run_child(const char * output, ggml_type type, int64_t tokens, int kind) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CUDA0");
    if (!dev) {
        fprintf(stderr, "no CUDA0 device\n");
        return 2;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) {
        fprintf(stderr, "cannot initialize CUDA0\n");
        return 2;
    }

    const int64_t K = kind == 0 ? 6656 : 6656;
    const int64_t R = kind == 0 ? 19968 : 4096;
    ggml_init_params ip = {
        256*ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false),
        nullptr,
        true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        ggml_backend_free(be);
        return 2;
    }

    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, tokens);
    ggml_set_input(xt);
    ggml_tensor * w0 = ggml_new_tensor_2d(ctx, type, K, R);
    ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type, K, R);
    ggml_tensor * y0 = ggml_mul_mat(ctx, w0, xt);
    ggml_tensor * y1 = ggml_mul_mat(ctx, w1, xt);
    ggml_set_output(y0);
    ggml_set_output(y1);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y0);
    ggml_build_forward_expand(gf, y1);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        fprintf(stderr, "cannot allocate tensors\n");
        ggml_free(ctx);
        ggml_backend_free(be);
        return 2;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    weight a = make_weight(type, K, R, 11);
    weight b = make_weight(type, K, R, 12);
    std::vector<float> x = make_x(K, tokens, 13);
    ggml_backend_tensor_set(w0, a.q.data(), 0, a.q.size());
    ggml_backend_tensor_set(w1, b.q.data(), 0, b.q.size());
    ggml_backend_tensor_set(xt, x.data(), 0, x.size()*sizeof(float));

    using repack_fn = bool (*)(ggml_tensor *);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    repack_fn repack = (repack_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_qpn_repack");
    if (!repack || !repack(w0) || !repack(w1)) {
        fprintf(stderr, "QPN repack failed for type %d, kind %d\n", (int) type, kind);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(be);
        return 2;
    }

    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(be);
        return 2;
    }

    FILE * f = fopen(output, "wb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", output);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(be);
        return 2;
    }
    for (ggml_tensor * y : { y0, y1 }) {
        std::vector<float> out(ggml_nelements(y));
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        fwrite(out.data(), sizeof(float), out.size(), f);
    }
    fclose(f);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return 0;
}

static bool read_file(const std::string & path, std::vector<float> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size < 0 || size % (long) sizeof(float) != 0) {
        fclose(f);
        return false;
    }
    out.resize((size_t) size/sizeof(float));
    const bool ok = out.empty() || fread(out.data(), sizeof(float), out.size(), f) == out.size();
    fclose(f);
    return ok;
}

static bool run_case(ggml_type type, int64_t tokens, int kind, const char * executable) {
    const std::string base = std::string("/tmp/qpn-muse-") + std::to_string((int) type) + "-" +
                             std::to_string(tokens) + "-" + std::to_string(kind);
    const std::string off = base + "-off.bin";
    const std::string on = base + "-on.bin";
    const std::string log = base + ".log";
    char command[2048];
    snprintf(command, sizeof(command),
        "LLAMA_QPN_GROUP=0 '%s' --child '%s' %d %lld %d > /dev/null 2>&1",
        executable, off.c_str(), (int) type, (long long) tokens, kind);
    if (system(command) != 0) {
        fprintf(stderr, "separate launch failed for type %d, tokens %lld, kind %d\n",
            (int) type, (long long) tokens, kind);
        return false;
    }
    snprintf(command, sizeof(command),
        "LLAMA_QPN_GROUP=1 LLAMA_QPN_LOG=1 '%s' --child '%s' %d %lld %d > '%s' 2>&1",
        executable, on.c_str(), (int) type, (long long) tokens, kind, log.c_str());
    if (system(command) != 0) {
        fprintf(stderr, "fused launch failed for type %d, tokens %lld, kind %d\n",
            (int) type, (long long) tokens, kind);
        return false;
    }

    std::vector<float> a, b;
    if (!read_file(off, a) || !read_file(on, b)) {
        fprintf(stderr, "cannot read outputs for type %d, tokens %lld, kind %d\n",
            (int) type, (long long) tokens, kind);
        return false;
    }
    if (a.size() != b.size()) {
        fprintf(stderr, "output size mismatch\n");
        return false;
    }
    size_t different = 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            ++different;
            max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
        }
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            fprintf(stderr, "non-finite output at %zu\n", i);
            return false;
        }
    }
    if (different != 0) {
        fprintf(stderr, "%zu outputs differ, max |diff| %g\n", different, max_diff);
        return false;
    }

    FILE * f = fopen(log.c_str(), "rb");
    std::string text;
    if (f) {
        char buffer[4096];
        size_t n;
        while ((n = fread(buffer, 1, sizeof(buffer), f)) != 0) {
            text.append(buffer, n);
        }
        fclose(f);
    }
    if (text.find("mul2") == std::string::npos) {
        fprintf(stderr, "the fused launch was not used for type %d, tokens %lld, kind %d\n",
            (int) type, (long long) tokens, kind);
        return false;
    }

    remove(off.c_str());
    remove(on.c_str());
    remove(log.c_str());
    printf("ok: type %d, tokens %lld, kind %d\n", (int) type, (long long) tokens, kind);
    return true;
}

int main(int argc, char ** argv) {
    if (argc == 6 && strcmp(argv[1], "--child") == 0) {
        return run_child(argv[2], (ggml_type) atoi(argv[3]), atoll(argv[4]), atoi(argv[5]));
    }

    ggml_backend_load_all();
    if (!ggml_backend_dev_by_name("CUDA0")) {
        printf("no CUDA0 device, skipping\n");
        return 0;
    }

    int failures = 0;
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K }) {
        for (int kind : { 0, 1 }) {
            for (int64_t tokens : { 1, 2, 3, 8, 9, 16 }) {
                if (!run_case(type, tokens, kind, argv[0])) {
                    ++failures;
                }
            }
        }
    }
    // Q6_K is used by the Q5_K_XL checkpoint on the same shapes.
    for (int kind : { 0, 1 }) {
        for (int64_t tokens : { 1, 2, 8, 9, 16 }) {
            if (!run_case(GGML_TYPE_Q6_K, tokens, kind, argv[0])) {
                ++failures;
            }
        }
    }
    return failures == 0 ? 0 : 1;
}
