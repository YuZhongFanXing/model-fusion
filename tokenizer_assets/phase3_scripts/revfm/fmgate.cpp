// fmgate: count/histogram-only FM-index over the REVERSED corpus.
// Stores exactly two things: a Huffman-shaped wavelet tree of the BWT and the 256-entry C array.
// No suffix-array/ISA samples, no locate.  For a left context c, search() consumes c oldest byte
// first (pattern rev(c) in the reversed text); the BWT symbols of the resulting interval are the
// bytes that FOLLOW c in the original corpus -> complete next-byte histogram via interval_symbols.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sdsl/wavelet_trees.hpp>
#include <sdsl/construct.hpp>
#include <fstream>
#include <chrono>
namespace py = pybind11;
using namespace sdsl;

template <class BV>
struct Index {
    typedef wt_huff<BV> wt_t;
    wt_t wt;
    uint64_t C[257];

    void init_C() {
        uint64_t cnt[256] = {0};
        for (int c = 0; c < 256; ++c) cnt[c] = wt.rank(wt.size(), (unsigned char)c);
        C[0] = 0; for (int c = 0; c < 256; ++c) C[c + 1] = C[c] + cnt[c];
    }
    static std::string build(const std::string& corpus_path, const std::string& index_path, const std::string& tmp_dir) {
        // 1. reversed text (NUL -> 0x01: 0 is the sentinel)
        std::ifstream in(corpus_path, std::ios::binary);
        std::string T((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        for (auto& ch : T) if (ch == 0) ch = 1;
        std::reverse(T.begin(), T.end());
        cache_config cfg(false, tmp_dir, "fmgate");
        { int_vector<8> text(T.size() + 1, 0); for (size_t i = 0; i < T.size(); ++i) text[i] = (unsigned char)T[i];
          store_to_cache(text, conf::KEY_TEXT, cfg); }
        T.clear(); T.shrink_to_fit();
        // 2. SA -> BWT (sdsl construction pipeline), then wavelet tree over BWT
        auto t0 = std::chrono::steady_clock::now();
        construct_sa<8>(cfg); construct_bwt<8>(cfg);
        Index ix;
        construct(ix.wt, cache_file_name(conf::KEY_BWT, cfg), 0);   // 0 = serialized int_vector
        auto t1 = std::chrono::steady_clock::now();
        store_to_file(ix.wt, index_path);
        util::delete_all_files(cfg.file_map);            // SA/BWT/text temporaries
        ix.init_C();
        char buf[200]; snprintf(buf, sizeof buf, "n=%lu index_bytes=%lu secs=%.1f", (unsigned long)ix.wt.size(),
                                (unsigned long)size_in_bytes(ix.wt), std::chrono::duration<double>(t1 - t0).count());
        return buf;
    }
    void load(const std::string& path) { if (!load_from_file(wt, path)) throw std::runtime_error("load failed: " + path); init_C(); }

    size_t size() const { return wt.size(); }
    size_t index_bytes() const { return size_in_bytes(wt); }

    // one backward step: [l,r] (inclusive) for pattern P -> interval for P + ch (ch = newer byte)
    inline uint64_t step(uint64_t& l, uint64_t& r, unsigned char ch) const {
        if (ch == 0) ch = 1;
        uint64_t nl = C[ch] + wt.rank(l, ch), nr = C[ch] + wt.rank(r + 1, ch);
        if (nl >= nr) return 0;
        l = nl; r = nr - 1; return r - l + 1;
    }
    // internal: backward search of ctx[from:] (oldest byte first), no Python objects involved
    inline std::tuple<uint64_t, uint64_t, int> search_str(const std::string& ctx, size_t from = 0) const {
        uint64_t l = 0, r = wt.size() - 1; int d = 0;
        for (size_t i = from; i < ctx.size(); ++i) { uint64_t ll = l, rr = r; if (!step(ll, rr, (unsigned char)ctx[i])) break; l = ll; r = rr; ++d; }
        return {l, r, d};
    }
    std::tuple<uint64_t, uint64_t, int> search(py::bytes ctx_b) const { std::string ctx = ctx_b; return search_str(ctx); }
    // longest suffix of ctx with >= min_count hits, scanning downward from depth D; returns (l, r, used)
    // hit count is monotone non-increasing in suffix length -> binary search over d in [1, D]
    inline std::tuple<uint64_t, uint64_t, int> best_suffix(const std::string& ctx, int D, uint64_t min_count) const {
        uint64_t bl = 0, br = wt.size() - 1; int best = 0;
        auto ok = [&](int d, uint64_t& l, uint64_t& r) { auto [ll, rr, m] = search_str(ctx, ctx.size() - d); l = ll; r = rr; return m == d && rr - ll + 1 >= min_count; };
        uint64_t l, r;
        if (D >= 1 && ok(D, l, r)) return {l, r, D};            // the hint is usually right: one search
        int lo = 1, hi = D - 1;
        if (hi < lo || !ok(1, l, r)) return {0, wt.size() - 1, 0};
        bl = l; br = r; best = 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) / 2;
            if (ok(mid, l, r)) { lo = mid; bl = l; br = r; best = mid; } else hi = mid - 1;
        }
        return {bl, br, best};
    }
    std::tuple<uint64_t, uint64_t, uint64_t> extend(uint64_t l, uint64_t r, int ch) const {
        uint64_t c = step(l, r, (unsigned char)ch); return {l, r, c};
    }
    std::map<int, uint64_t> hist(uint64_t l, uint64_t r) const {
        std::map<int, uint64_t> h; if (r < l) return h;
        size_t k; std::vector<unsigned char> cs(256); std::vector<uint64_t> rl(256), rr(256);
        interval_symbols(wt, l, r + 1, k, cs, rl, rr);
        for (size_t i = 0; i < k; ++i) h[cs[i]] = rr[i] - rl[i];
        return h;
    }
    // longest suffix of ctx with >= min_count occurrences (hit count is monotone in suffix length).
    // start_depth > 0: begin the downward scan there instead of at max_depth (caller's hint: when the
    // context grew by one byte since the last call, the new best depth is <= previous depth + 1).
    std::tuple<int, uint64_t, std::map<int, uint64_t>> next_byte(py::bytes ctx_b, uint64_t min_count, int max_depth, int start_depth) const {
        std::string ctx = ctx_b; int D = std::min<int>(max_depth, ctx.size());
        if (start_depth > 0 && start_depth < D) D = start_depth;
        auto [l, r, used] = best_suffix(ctx, D, min_count);
        return {used, r - l + 1, hist(l, r)};
    }
    // sampling variant of next_byte: same suffix rule, but instead of the histogram return ONE byte drawn
    // with probability count/n, by reading the BWT symbol at a uniformly random position of the interval.
    // u in [0,1) is supplied by the caller (so the result is a deterministic function of (ctx, u)).
    std::tuple<int, uint64_t, int> sample_byte(py::bytes ctx_b, uint64_t min_count, int max_depth, int start_depth, double u) const {
        std::string ctx = ctx_b; int D = std::min<int>(max_depth, ctx.size());
        if (start_depth > 0 && start_depth < D) D = start_depth;
        auto [l, r, used] = best_suffix(ctx, D, min_count);
        uint64_t n = r - l + 1;
        uint64_t pos = l + std::min<uint64_t>(n - 1, (uint64_t)(u * n));
        return {used, n, (int)wt[pos]};
    }
    // rollout segment: sample bytes one after another (each via the longest-suffix rule and a BWT position
    // drawn from hash(seed, step)), appending to ctx, until a committer CHECK POINT is reached:
    //   a multi-byte UTF-8 character just completed, an ASCII non-alphanumeric byte, `check_every` bytes
    //   since the last check, or end-of-document (0xFF / sentinel). Returns (appended_bytes, last_d, eod, steps).
    // The caller runs the committer at each check point; u_t = hash(seed, step0 + t) keeps the rollout a
    // deterministic function of (ctx, seed) regardless of how it is split into segments.
    static inline uint64_t mix(uint64_t x) { x += 0x9E3779B97F4A7C15ULL; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL; x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL; return x ^ (x >> 31); }
    std::tuple<py::bytes, int, bool, int> rollout_segment(py::bytes ctx_b, uint64_t min_count, int max_depth, int start_depth,
                                                         uint64_t seed, int step0, int max_bytes, int check_every) const {
        std::string ctx = ctx_b, out; int hint = start_depth, last_d = 0, need = 0, since = 0; bool eod = false; int t = 0;
        for (; t < max_bytes; ++t) {
            int D = std::min<int>(max_depth, ctx.size()); if (hint > 0 && hint < D) D = hint;
            auto [l, r, used] = best_suffix(ctx, D, min_count);
            uint64_t n = r - l + 1;
            double u = (mix(seed * 0x100000001B3ULL + (uint64_t)(step0 + t)) >> 11) * (1.0 / 9007199254740992.0);
            unsigned char b = wt[l + std::min<uint64_t>(n - 1, (uint64_t)(u * n))];
            last_d = used; hint = used + 1;
            if (b == 0xFF || b == 1) { eod = true; ++t; break; }
            ctx.push_back((char)b); out.push_back((char)b); ++since;
            if (need > 0) { if (--need == 0) { ++t; break; } continue; }     // continuation byte; char completes -> check
            if (b >= 0xC0) { need = (b < 0xE0) ? 1 : (b < 0xF0) ? 2 : 3; continue; }
            if (b >= 0x80) { ++t; break; }                                    // stray continuation byte: let the caller look
            bool alnum = (b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z');
            if (!alnum || since >= check_every) { ++t; break; }
        }
        return {py::bytes(out), last_d, eod, t};
    }
    std::vector<std::tuple<int, uint64_t, std::map<int, uint64_t>>> ladder(py::bytes ctx_b, int max_depth) const {
        std::string ctx = ctx_b; std::vector<std::tuple<int, uint64_t, std::map<int, uint64_t>>> out;
        int D = std::min<int>(max_depth, ctx.size());
        for (int d = 1; d <= D; ++d) {
            auto [l, r, m] = search(py::bytes(ctx.substr(ctx.size() - d)));
            if (m < d) break;
            out.emplace_back(d, r - l + 1, hist(l, r));
        }
        return out;
    }
};

template <class BV> void bind(py::module_& m, const char* name) {
    typedef Index<BV> I;
    py::class_<I>(m, name)
        .def(py::init([](const std::string& p) { auto ix = std::make_unique<I>(); ix->load(p); return ix; }))
        .def_static("build", &I::build, py::arg("corpus_path"), py::arg("index_path"), py::arg("tmp_dir"))
        .def("size", &I::size).def("index_bytes", &I::index_bytes)
        .def("search", &I::search).def("extend", &I::extend).def("hist", &I::hist)
        .def("ladder", &I::ladder, py::arg("ctx"), py::arg("max_depth") = 64)
        .def("next_byte", &I::next_byte, py::arg("ctx"), py::arg("min_count") = 1, py::arg("max_depth") = 64, py::arg("start_depth") = 0)
        .def("sample_byte", &I::sample_byte, py::arg("ctx"), py::arg("min_count") = 1, py::arg("max_depth") = 64, py::arg("start_depth") = 0, py::arg("u") = 0.0)
        .def("rollout_segment", &I::rollout_segment, py::arg("ctx"), py::arg("min_count"), py::arg("max_depth"), py::arg("start_depth"),
             py::arg("seed"), py::arg("step0"), py::arg("max_bytes"), py::arg("check_every"));
}

PYBIND11_MODULE(fmgate, m) {
    m.doc() = "count/histogram-only FM-index over the reversed corpus (wavelet tree of BWT + C array)";
    bind<bit_vector>(m, "Plain");          // ~1.07x corpus, fastest
    bind<rrr_vector<15>>(m, "Rrr15");      // ~0.41x, table-decoded
    bind<rrr_vector<63>>(m, "Rrr63");      // ~0.28x
    bind<rrr_vector<127>>(m, "Rrr127");    // ~0.27x, infini-gram-mini's choice
    m.def("open", [](py::module_ mod, const std::string& path) -> py::object {
        std::string s = path;
        for (auto&& kv : {std::pair<const char*, const char*>{"_rrr15.", "Rrr15"}, {"_rrr63.", "Rrr63"}, {"_rrr.", "Rrr127"}, {"_rrr127.", "Rrr127"}})
            if (s.find(kv.first) != std::string::npos) return mod.attr(kv.second)(path);
        return mod.attr("Plain")(path);
    }, py::arg("module"), py::arg("path"));
}
