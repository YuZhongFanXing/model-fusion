// Persistent llama.cpp model worker. stdout is reserved for JSON frames.
#include "llama.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <bitset>
#include <cmath>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;
using Tokens = std::vector<llama_token>;
struct State { llama_seq_id seq; Tokens computed; std::vector<float> logits; };
struct Branch { llama_seq_id seq; Tokens path; };

class Engine {
    struct TreeEntry { int32_t token; float logit; float norm; };
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    int vocab = 0;
    std::set<int> available;
    std::map<std::string, State> states;
    std::map<std::string, std::vector<Branch>> branches;
    std::map<std::string, std::map<Tokens, std::vector<float>>> branch_logits;
    int forwards = 0, rows = 0, reused = 0;
    std::vector<float> binary_logits;
    std::vector<uint8_t> binary_tree;
    std::vector<int> ids_scratch;
    bool fast_norm = true;

    bool fast_norm_enabled() const { return fast_norm; }

    int alloc() {
        if (available.empty()) throw std::runtime_error("sequence capacity exhausted");
        int seq = *available.begin(); available.erase(seq); return seq;
    }
    void release(int seq) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx), seq, -1, -1))
            throw std::runtime_error("failed to remove sequence");
        available.insert(seq);
    }
    void retire(const std::string & id) {
        for (auto & b : branches[id]) release(b.seq);
        branches.erase(id);
        branch_logits.erase(id);
    }
    void decode(llama_batch & batch) {
        int code = llama_decode(ctx, batch);
        if (code != 0) throw std::runtime_error("llama_decode failed: " + std::to_string(code));
        forwards++; rows += batch.n_tokens;
    }
    bool capture_state_device(llama_seq_id src, llama_state_seq_flags flags, std::vector<uint8_t> & state) {
        const size_t size = llama_state_seq_get_size_ext(ctx, src, flags);
        if (size == 0) return false;
        state.resize(size);
        const size_t saved = llama_state_seq_get_data_ext(ctx, state.data(), state.size(), src, flags);
        return saved == state.size();
    }
    bool restore_state_device(const std::vector<uint8_t> & state, llama_seq_id dst,
                              llama_state_seq_flags flags) {
        const size_t restored = llama_state_seq_set_data_ext(ctx, state.data(), state.size(), dst, flags);
        return restored == state.size();
    }
    State & ensure(const std::string & id, const Tokens & prefix) {
        if (prefix.empty()) throw std::runtime_error("empty token prefix");
        if (prefix.size() > llama_n_ctx(ctx)) throw std::runtime_error("prefix exceeds context capacity");
        if (!states.count(id)) states.emplace(id, State{alloc(), {}, {}});
        auto & s = states.at(id);
        if (prefix.size() < s.computed.size() ||
            !std::equal(s.computed.begin(), s.computed.end(), prefix.begin())) {
            release(s.seq); s = State{alloc(), {}, {}};
        }
        if (s.computed == prefix && !s.logits.empty()) return s;
        size_t start = s.computed.size();
        if (start == prefix.size()) {
            // A copied KV row has no cached logits. Recompute its boundary.
            if (!llama_memory_seq_rm(llama_get_memory(ctx), s.seq, start - 1, -1))
                throw std::runtime_error("backend cannot rewind boundary");
            start--;
        }
        while (start < prefix.size()) {
            int n = std::min<size_t>(512, prefix.size() - start);
            auto batch = llama_batch_init(n, 0, 1);
            batch.n_tokens = n;
            for (int i = 0; i < n; ++i) {
                batch.token[i] = prefix[start+i]; batch.pos[i] = start+i;
                batch.n_seq_id[i] = 1; batch.seq_id[i][0] = s.seq;
                batch.logits[i] = i == n-1;
            }
            try { decode(batch); } catch (...) { llama_batch_free(batch); throw; }
            const float * logits = llama_get_logits_ith(ctx, n-1);
            s.logits.assign(logits, logits+vocab);
            llama_batch_free(batch); start += n;
        }
        s.computed = prefix;
        return s;
    }
    json distribution(const std::vector<float> & logits, int k) {
        if (k < 1) throw std::runtime_error("top_k must be positive");
        float peak = *std::max_element(logits.begin(), logits.end());
        double norm;
        if (fast_norm_enabled()) {
            float mass = 0.0f;
            for (float x : logits) mass += std::exp(x - peak);
            norm = peak + std::log(mass);
        } else {
            double mass = 0;
            for (float x : logits) mass += std::exp(double(x)-peak);
            norm = peak + std::log(mass);
        }
        ids_scratch.resize(vocab);
        k = std::min(k, vocab);
        std::partial_sort(ids_scratch.begin(), ids_scratch.begin()+k, ids_scratch.end(), [&](int a, int b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        json out = {{"token_ids", json::array()}, {"logits", json::array()}, {"log_normalizer", norm}};
        for (int i = 0; i < k; ++i) {
            out["token_ids"].push_back(ids_scratch[i]);
            out["logits"].push_back(logits[ids_scratch[i]]);
        }
        return out;
    }
    void distribution_binary(const std::vector<float> & logits, int k, uint8_t *dst) {
        if (k < 1) throw std::runtime_error("top_k must be positive");
        float peak = *std::max_element(logits.begin(), logits.end());
        float norm;
        if (fast_norm_enabled()) {
            float mass = 0.0f;
            for (float x : logits) mass += std::exp(x - peak);
            norm = peak + std::log(mass);
        } else {
            double mass = 0;
            for (float x : logits) mass += std::exp(double(x)-peak);
            norm = static_cast<float>(peak + std::log(mass));
        }
        ids_scratch.resize(vocab);
        k = std::min(k, vocab);
        std::partial_sort(ids_scratch.begin(), ids_scratch.begin()+k, ids_scratch.end(),
                          [&](int a, int b) { return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; });
        for (int i = 0; i < k; ++i) {
            TreeEntry entry{ids_scratch[i], logits[ids_scratch[i]], norm};
            std::memcpy(dst + i * sizeof(entry), &entry, sizeof(entry));
        }
    }
public:
    void write_binary(std::ostream & out) {
        if (!binary_logits.empty())
            out.write(reinterpret_cast<const char *>(binary_logits.data()), binary_logits.size()*sizeof(float));
        else if (!binary_tree.empty())
            out.write(reinterpret_cast<const char *>(binary_tree.data()), binary_tree.size());
        out.flush(); binary_logits.clear();
        binary_tree.clear();
    }
    Engine(const std::string & path, int context, int seqs) {
        const char *fast_norm_env = std::getenv("MM_INFER_LLAMA_FAST_NORM");
        fast_norm = fast_norm_env == nullptr || std::strcmp(fast_norm_env, "0") != 0;
        ggml_backend_load_all(); llama_backend_init();
        if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU))
            throw std::runtime_error("CUDA GPU backend required; CPU fallback is disabled");
        auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        model = llama_model_load_from_file(path.c_str(), mp);
        if (!model) throw std::runtime_error("model load failed");
        auto cp = llama_context_default_params();
        // Disjoint sequence grouping makes ubatch=4 pass the cross-shape gate on
        // this pinned Q4 CUDA build. Larger values remain explicit experiments.
        cp.n_ctx = context; cp.n_seq_max = seqs; cp.n_batch = 512; cp.n_ubatch = 4;
        // llama.cpp can reserve recurrent rollback planes, but this is only
        // an explicit canary: rollback planes are not the same as vLLM's
        // per-tree parent-state slots and remain disabled by default.
        if (const char * value = std::getenv("MM_INFER_LLAMA_RS_SEQ")) {
            int snapshots = std::stoi(value);
            if (snapshots < 0 || snapshots > 32)
                throw std::runtime_error("rs_seq must be between 0 and 32");
            cp.n_rs_seq = static_cast<uint32_t>(snapshots);
            // llama.cpp keeps the last (n_rs_seq + 1) tokens in one ubatch.
            // Reject an impossible canary configuration instead of allowing
            // the library assertion in split_equal() to terminate the worker.
            if (cp.n_rs_seq > 0 && cp.n_ubatch <= cp.n_rs_seq + 1)
                cp.n_ubatch = cp.n_rs_seq + 2;
            if (cp.n_ubatch > cp.n_batch)
                throw std::runtime_error("rs_seq requires ubatch larger than n_batch");
        }
        if (const char * value = std::getenv("MM_INFER_LLAMA_UBATCH")) {
            int size = std::stoi(value);
            if (size < 1 || size > 512) throw std::runtime_error("ubatch must be between 1 and 512");
            cp.n_ubatch = size;
        }
        // Qwen3.5 hybrid sequence-copy currently requires one physical row
        // per decode graph.  With ubatch>1 the recurrent and attention state
        // gather path produces different logits even for a one-token branch.
        // Keep the canary correct by forcing the conservative shape.
        if (const char * value = std::getenv("MM_INFER_LLAMA_HYBRID_SEQ_CP")) {
            if (std::string(value) == "1") cp.n_ubatch = 1;
        }
        int threads = 16;
        if (const char * value = std::getenv("MM_INFER_LLAMA_THREADS")) {
            threads = std::stoi(value);
            if (threads < 1 || threads > 64) throw std::runtime_error("threads must be between 1 and 64");
        }
        int batch_threads = threads;
        if (const char * value = std::getenv("MM_INFER_LLAMA_THREADS_BATCH")) {
            batch_threads = std::stoi(value);
            if (batch_threads < 1 || batch_threads > 64)
                throw std::runtime_error("batch threads must be between 1 and 64");
        }
        cp.n_threads = threads; cp.n_threads_batch = batch_threads;
        // Unified KV is the production default.  A non-unified canary helps
        // isolate whether hybrid sequence-copy differences come from shared
        // attention cells rather than the recurrent state itself.
        cp.kv_unified = !(std::getenv("MM_INFER_LLAMA_KV_UNIFIED") != nullptr &&
                          std::string(std::getenv("MM_INFER_LLAMA_KV_UNIFIED")) == "0");
        // Flash attention is opt-in until each model/shape passes the exact
        // tree validator. The default remains the conservative kernel.
        cp.flash_attn_type = std::getenv("MM_INFER_LLAMA_FLASH_ATTN") == nullptr
            ? LLAMA_FLASH_ATTN_TYPE_DISABLED
            : (std::getenv("MM_INFER_LLAMA_FLASH_ATTN")[0] == '1'
                ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED);
        ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("context creation failed");
        vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        ids_scratch.resize(vocab);
        std::iota(ids_scratch.begin(), ids_scratch.end(), 0);
        for (int i=0; i<seqs; ++i) available.insert(i);
    }
    ~Engine() { if (ctx) llama_free(ctx); if (model) llama_model_free(model); }
    json call(const json & q) {
        std::string op = q.at("op"), id = q.value("request_id", std::string("default"));
        if (op == "health") return {{"status", "ok"}, {"vocab_size", vocab},
                                  {"gpu_required", true}, {"ubatch", llama_n_ubatch(ctx)}};
        if (op == "stats") return {{"forwards", forwards}, {"rows", rows}, {"reused_rows", reused}, {"requests", states.size()}};
        if (op == "abort") {
            retire(id);
            if (states.count(id)) { release(states.at(id).seq); states.erase(id); }
            return {{"status", "ok"}};
        }
        if (op == "logits_batch") {
            std::vector<std::string> pending;
            std::set<std::string> seen;
            if (q.at("entries").size() > 512) throw std::runtime_error("Main batch capacity exceeded");
            for (const auto & entry : q.at("entries")) {
                std::string key = entry.at("request_id");
                if (!seen.insert(key).second) throw std::runtime_error("duplicate request in Main batch");
                Tokens prefix = entry.at("prefix").get<Tokens>();
                if (prefix.empty()) throw std::runtime_error("empty token prefix");
                for (int token : prefix) if (token < 0 || token >= vocab)
                    throw std::runtime_error("token outside vocabulary");
                auto it = states.find(key);
                if (it != states.end() && it->second.computed.size()+1 == prefix.size() &&
                    std::equal(it->second.computed.begin(), it->second.computed.end(), prefix.begin())) {
                    pending.push_back(key);
                } else {
                    ensure(key, prefix);
                }
            }
            if (pending.size() > 512) throw std::runtime_error("Main batch capacity exceeded");
            if (!pending.empty()) {
                auto batch = llama_batch_init(pending.size(), 0, 1);
                batch.n_tokens = pending.size();
                int i = 0;
                for (const auto & entry : q.at("entries")) {
                    std::string key = entry.at("request_id");
                    if (std::find(pending.begin(), pending.end(), key) == pending.end()) continue;
                    Tokens prefix = entry.at("prefix").get<Tokens>();
                    auto & s = states.at(key);
                    batch.token[i] = prefix.back(); batch.pos[i] = prefix.size()-1;
                    batch.n_seq_id[i] = 1; batch.seq_id[i][0] = s.seq;
                    batch.logits[i] = true; ++i;
                }
                try { decode(batch); } catch (...) { llama_batch_free(batch); throw; }
                i = 0;
                for (const auto & entry : q.at("entries")) {
                    std::string key = entry.at("request_id");
                    if (std::find(pending.begin(), pending.end(), key) == pending.end()) continue;
                    auto & s = states.at(key);
                    const float * logits = llama_get_logits_ith(ctx, i++);
                    s.logits.assign(logits, logits+vocab);
                    s.computed = entry.at("prefix").get<Tokens>();
                }
                llama_batch_free(batch);
            }
            json result = json::array();
            if (q.value("binary", false)) {
                binary_logits.clear();
                for (const auto & entry : q.at("entries")) {
                    std::string key = entry.at("request_id");
                    const auto & logits = states.at(key).logits;
                    binary_logits.insert(binary_logits.end(), logits.begin(), logits.end());
                }
                return {{"binary_logits", {{"rows", q.at("entries").size()}, {"cols", vocab},
                        {"bytes", binary_logits.size()*sizeof(float)}, {"format", "f32le"}}}};
            }
            for (const auto & entry : q.at("entries")) {
                std::string key = entry.at("request_id");
                result.push_back(states.at(key).logits);
            }
            return {{"logits", result}};
        }
        if (op == "commit") {
            auto & s = states.at(id);
            Tokens accepted = q.at("tokens").get<Tokens>();
            const Branch * best = nullptr; size_t n = 0;
            for (const auto & b : branches[id]) {
                size_t common = 0;
                while (common < accepted.size() && common < b.path.size() && accepted[common] == b.path[common]) ++common;
                if (common > n) { n = common; best = &b; }
            }
            if (best && n) {
                llama_memory_seq_cp(llama_get_memory(ctx), best->seq, s.seq, s.computed.size(), s.computed.size()+n);
                s.computed.insert(s.computed.end(), accepted.begin(), accepted.begin()+n);
                Tokens path(accepted.begin(), accepted.begin()+n);
                s.logits = branch_logits[id].at(path); reused += n;
            }
            retire(id);
            return {{"reused_rows", n}};
        }
        Tokens prefix = q.at("prefix").get<Tokens>();
        for (int token : prefix) if (token < 0 || token >= vocab) throw std::runtime_error("token outside vocabulary");
        auto & s = ensure(id, prefix);
        if (op == "logits") return {{"logits", s.logits}};
        if (op == "generate") {
            if (q.value("max_tokens", 1) == 0) return {{"completion_probabilities", json::array()}};
            auto logits = s.logits;
            for (const auto & bias : q.value("logit_bias", json::array())) logits.at(bias.at(0).get<int>()) += bias.at(1).get<float>();
            int token = std::max_element(logits.begin(), logits.end())-logits.begin();
            auto dist = distribution(logits, q.value("top_k", 64));
            json probs = json::array();
            for (size_t i=0; i<dist["token_ids"].size(); ++i) probs.push_back({{"id", dist["token_ids"][i]}, {"logprob", dist["logits"][i].get<double>()-dist["log_normalizer"].get<double>()}});
            return {{"completion_probabilities", {{{"id", token}, {"top_logprobs", probs}}}}};
        }
        if (op != "tree") throw std::runtime_error("unknown operation");
        auto paths = q.at("paths").get<std::vector<Tokens>>();
        // Hybrid Qwen3.5/GDN models cannot copy a recurrent state into sibling
        // sequences safely yet. Keep the canonical request state intact and
        // score each branch from the full prefix in a temporary sequence. This
        // is slower than native branch KV reuse, but preserves sibling
        // isolation and feeds the same tree result format into Phase3 fusion.
        const bool hybrid_model = llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
        // llama.cpp's recurrent-state test suite validates seq_cp for hybrid
        // models. Keep the conservative replay fallback as the default, but
        // allow an explicit canary to use the same sequence-fork path as the
        // normal tree implementation. The caller must run token and sibling
        // isolation checks before enabling this flag in production.
        const bool hybrid_seq_cp = std::getenv("MM_INFER_LLAMA_HYBRID_SEQ_CP") != nullptr &&
                                   std::string(std::getenv("MM_INFER_LLAMA_HYBRID_SEQ_CP")) == "1";
        const bool hybrid_state_cp = std::getenv("MM_INFER_LLAMA_HYBRID_STATE_CP") != nullptr &&
                                     std::string(std::getenv("MM_INFER_LLAMA_HYBRID_STATE_CP")) == "1";
        const bool hybrid_partial_state_cp = std::getenv("MM_INFER_LLAMA_HYBRID_PARTIAL_STATE_CP") != nullptr &&
                                             std::string(std::getenv("MM_INFER_LLAMA_HYBRID_PARTIAL_STATE_CP")) == "1";
        if (hybrid_model && (hybrid_state_cp || hybrid_partial_state_cp)) {
            // llama_memory_seq_cp shares unified-cache cells and was observed
            // to perturb Qwen3.5 recurrent siblings. The public state API's
            // on-device snapshot copies recurrent state into a private
            // sequence. These modes remain explicit rejected canaries: the
            // conservative replay path below is the production default until
            // a full-shape candidate identity gate passes.
            std::vector<std::vector<float>> state_logits(paths.size());
            const llama_state_seq_flags state_flags = hybrid_partial_state_cp
                ? static_cast<llama_state_seq_flags>(LLAMA_STATE_SEQ_FLAGS_ON_DEVICE | LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
                : LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
            std::vector<uint8_t> canonical_state;
            if (!capture_state_device(s.seq, state_flags, canonical_state))
                throw std::runtime_error("hybrid on-device state snapshot failed");
            for (size_t i = 0; i < paths.size(); ++i) {
                const auto & path = paths[i];
                if (path.empty()) {
                    state_logits[i] = s.logits;
                    continue;
                }
                if (prefix.size() + path.size() > llama_n_ctx(ctx))
                    throw std::runtime_error("tree exceeds context capacity");
                for (int token : path) if (token < 0 || token >= vocab)
                    throw std::runtime_error("tree token outside vocabulary");
                int seq = alloc();
                try {
                    if (hybrid_partial_state_cp)
                        llama_memory_seq_cp(llama_get_memory(ctx), s.seq, seq, 0, -1);
                    if (!restore_state_device(canonical_state, seq, state_flags))
                        throw std::runtime_error("hybrid on-device state snapshot failed");
                    auto batch = llama_batch_init(path.size(), 0, 1);
                    batch.n_tokens = path.size();
                    for (size_t j = 0; j < path.size(); ++j) {
                        batch.token[j] = path[j];
                        batch.pos[j] = prefix.size() + j;
                        batch.n_seq_id[j] = 1;
                        batch.seq_id[j][0] = seq;
                        batch.logits[j] = j + 1 == path.size();
                    }
                    try {
                        decode(batch);
                        const float * logits = llama_get_logits_ith(ctx, path.size() - 1);
                        state_logits[i].assign(logits, logits + vocab);
                    } catch (...) {
                        llama_batch_free(batch);
                        throw;
                    }
                    llama_batch_free(batch);
                } catch (...) {
                    release(seq);
                    throw;
                }
                release(seq);
            }
            int top_k = q.value("top_k", 64);
            bool binary = q.value("binary", false);
            if (binary) {
                binary_tree.resize(paths.size() * (sizeof(int32_t) + 2*sizeof(float)) * top_k);
                static_assert(sizeof(TreeEntry) == 12, "binary tree entry must be 12 bytes");
                size_t offset = 0;
                for (const auto & logits : state_logits) {
                    distribution_binary(logits, top_k, binary_tree.data() + offset);
                    offset += static_cast<size_t>(top_k) * sizeof(TreeEntry);
                }
                return {{"binary_tree", {{"rows", paths.size()}, {"top_k", top_k},
                        {"bytes", binary_tree.size()}, {"format", "i32f32f32"}}},
                        {"unique_tree_rows", paths.size()}, {"fallback_recurrent", true}};
            }
            json result = json::array();
            for (const auto & logits : state_logits)
                result.push_back(distribution(logits, top_k));
            return {{"rows", result}, {"unique_tree_rows", paths.size()},
                    {"fallback_recurrent", true}};
        }
        if (hybrid_model && !hybrid_seq_cp) {
            const bool hybrid_trie_replay = std::getenv("MM_INFER_LLAMA_HYBRID_TRIE_REPLAY") != nullptr &&
                                            std::string(std::getenv("MM_INFER_LLAMA_HYBRID_TRIE_REPLAY")) == "1";
            std::vector<std::vector<float>> fallback_logits;
            fallback_logits.reserve(paths.size());
            if (hybrid_trie_replay) {
                std::set<Tokens> unique_nodes;
                for (const auto & path : paths) {
                    if (prefix.size() + path.size() > llama_n_ctx(ctx))
                        throw std::runtime_error("tree exceeds context capacity");
                    for (int token : path) if (token < 0 || token >= vocab)
                        throw std::runtime_error("tree token outside vocabulary");
                    for (size_t depth = 1; depth <= path.size(); ++depth)
                        unique_nodes.emplace(path.begin(), path.begin() + depth);
                }
                std::map<Tokens, std::vector<float>> node_logits;
                node_logits.emplace(Tokens{}, s.logits);
                size_t node_index = 0;
                for (const auto & node : unique_nodes) {
                    Tokens full = prefix;
                    full.insert(full.end(), node.begin(), node.end());
                    std::string temporary_id = id + "#trie#" + std::to_string(node_index++);
                    auto & temporary = ensure(temporary_id, full);
                    node_logits.emplace(node, temporary.logits);
                    release(temporary.seq);
                    states.erase(temporary_id);
                }
                for (const auto & path : paths)
                    fallback_logits.push_back(node_logits.at(path));
                int top_k = q.value("top_k", 64);
                bool binary = q.value("binary", false);
                if (binary) {
                    binary_tree.resize(paths.size() * (sizeof(int32_t) + 2*sizeof(float)) * top_k);
                    static_assert(sizeof(TreeEntry) == 12, "binary tree entry must be 12 bytes");
                    size_t offset = 0;
                    for (const auto & logits : fallback_logits) {
                        distribution_binary(logits, top_k, binary_tree.data() + offset);
                        offset += static_cast<size_t>(top_k) * sizeof(TreeEntry);
                    }
                    return {{"binary_tree", {{"rows", paths.size()}, {"top_k", top_k},
                            {"bytes", binary_tree.size()}, {"format", "i32f32f32"}}},
                            {"unique_tree_rows", unique_nodes.size()}, {"fallback_recurrent", true},
                            {"trie_replay", true}};
                }
                json result = json::array();
                for (const auto & logits : fallback_logits)
                    result.push_back(distribution(logits, top_k));
                return {{"rows", result}, {"unique_tree_rows", unique_nodes.size()},
                        {"fallback_recurrent", true}, {"trie_replay", true}};
            }
            for (size_t index = 0; index < paths.size(); ++index) {
                const auto & path = paths[index];
                if (prefix.size() + path.size() > llama_n_ctx(ctx))
                    throw std::runtime_error("tree exceeds context capacity");
                for (int token : path) if (token < 0 || token >= vocab)
                    throw std::runtime_error("tree token outside vocabulary");
                if (path.empty()) {
                    fallback_logits.push_back(s.logits);
                    continue;
                }
                Tokens full = prefix;
                full.insert(full.end(), path.begin(), path.end());
                std::string temporary_id = id + "#fallback#" + std::to_string(index);
                auto & temporary = ensure(temporary_id, full);
                fallback_logits.push_back(temporary.logits);
                release(temporary.seq);
                states.erase(temporary_id);
            }
            int top_k = q.value("top_k", 64);
            bool binary = q.value("binary", false);
            if (binary) {
                binary_tree.resize(paths.size() * (sizeof(int32_t) + 2*sizeof(float)) * top_k);
                static_assert(sizeof(TreeEntry) == 12, "binary tree entry must be 12 bytes");
                size_t offset = 0;
                for (const auto & logits : fallback_logits) {
                    distribution_binary(logits, top_k, binary_tree.data() + offset);
                    offset += static_cast<size_t>(top_k) * sizeof(TreeEntry);
                }
                return {{"binary_tree", {{"rows", paths.size()}, {"top_k", top_k},
                        {"bytes", binary_tree.size()}, {"format", "i32f32f32"}}},
                        {"unique_tree_rows", paths.size()}, {"fallback_recurrent", true}};
            }
            json result = json::array();
            for (const auto & logits : fallback_logits)
                result.push_back(distribution(logits, top_k));
            return {{"rows", result}, {"unique_tree_rows", paths.size()},
                    {"fallback_recurrent", true}};
        }
        retire(id);
        size_t nonempty = 0;
        std::set<Tokens> all_nodes;
        for (const auto & path : paths) {
            if (prefix.size()+path.size() > llama_n_ctx(ctx))
                throw std::runtime_error("tree exceeds context capacity");
            nonempty += !path.empty();
            for (int token : path) if (token < 0 || token >= vocab)
                throw std::runtime_error("tree token outside vocabulary");
            for (size_t depth=1; depth<=path.size(); ++depth)
                all_nodes.insert(Tokens(path.begin(), path.begin()+depth));
        }
        const bool hybrid_seq_cp_chunk = hybrid_seq_cp &&
            std::getenv("MM_INFER_LLAMA_HYBRID_SEQ_CP_CHUNK") != nullptr &&
            std::string(std::getenv("MM_INFER_LLAMA_HYBRID_SEQ_CP_CHUNK")) == "1";
        if (hybrid_seq_cp_chunk && nonempty > available.size()) {
            // Keep the recurrent cache bounded: process at most the number of
            // currently free sequence slots, then release that chunk before
            // creating the next one. Every chunk starts from a fresh canonical
            // prefix, so no speculative state leaks across chunks.
            // Leave a few sequence slots free for llama.cpp's source/zero
            // rows while it materializes recurrent copies.  The current
            // hybrid graph is exact for at most 12 nonempty branches with
            // the default 16 sequence slots; larger chunks can contaminate
            // the first sibling even with ubatch=1.
            const size_t chunk_size = available.size() > 3 ? available.size() - 3 : 1;
            json merged_rows = json::array();
            size_t unique_rows = 0;
            size_t chunk_index = 0;
            for (size_t begin = 0; begin < paths.size(); begin += chunk_size) {
                const size_t end = std::min(paths.size(), begin + chunk_size);
                std::vector<Tokens> chunk(paths.begin() + begin, paths.begin() + end);
                json sub = q;
                const std::string sub_id = id + "#chunk#" + std::to_string(chunk_index++);
                sub["request_id"] = sub_id;
                sub["paths"] = chunk;
                sub["binary"] = false;
                json part = call(sub);
                for (const auto & row : part.at("rows")) merged_rows.push_back(row);
                unique_rows += part.value("unique_tree_rows", chunk.size());
                retire(sub_id);
            }
            return {{"rows", merged_rows}, {"unique_tree_rows", unique_rows},
                    {"chunked_seq_cp", true}, {"fallback_recurrent", false}};
        }
        if (nonempty > available.size()) throw std::runtime_error("tree exceeds sequence capacity");
        if (all_nodes.size() > 512) throw std::runtime_error("tree exceeds native batch capacity");
        // Each trie row belongs to all descendant sequences; siblings never attend to one another.
        std::map<Tokens, std::vector<int>> nodes;
        std::map<Tokens, std::vector<float>> outputs;
        outputs[{}] = s.logits;
        for (const auto & path : paths) {
            if (path.empty()) continue;
            int seq = alloc(); branches[id].push_back({seq, path});
            llama_memory_seq_cp(llama_get_memory(ctx), s.seq, seq, 0, -1);
            for (size_t depth=1; depth<=path.size(); ++depth)
                nodes[Tokens(path.begin(),path.begin()+depth)].push_back(seq);
        }
        if (nodes.size() > 512) throw std::runtime_error("tree exceeds native batch capacity");
        // A llama.cpp batch must not mix rows whose sequence memberships
        // overlap: on the pinned CUDA build that can perturb logits for a
        // shared-prefix row. Pack only disjoint rows together, retaining
        // batch parallelism for independent leaves.
        struct RowGroup {
            std::vector<std::pair<Tokens, std::vector<int>>> rows;
            std::bitset<512> occupied;
        };
        std::vector<RowGroup> groups;
        // At most one group is needed per disjoint row; reserve the upper
        // bound once so wide trees do not repeatedly grow this hot-path
        // container while packing sequence-disjoint batches.
        groups.reserve((nodes.size() + static_cast<size_t>(llama_n_ubatch(ctx)) - 1)
                       / static_cast<size_t>(llama_n_ubatch(ctx)));
        for (const auto & item : nodes) {
            bool placed = false;
            for (auto & group : groups) {
                bool overlap = std::any_of(item.second.begin(), item.second.end(),
                                           [&](int seq) { return group.occupied.test(static_cast<size_t>(seq)); });
                if (!overlap && group.rows.size() < static_cast<size_t>(llama_n_ubatch(ctx))) {
                    group.rows.push_back(item);
                    for (int seq : item.second) group.occupied.set(static_cast<size_t>(seq));
                    placed = true; break;
                }
            }
            if (!placed) {
                RowGroup group;
                group.rows.push_back(item);
                for (int seq : item.second) group.occupied.set(static_cast<size_t>(seq));
                groups.push_back(std::move(group));
            }
        }
        // Reuse one batch allocation across disjoint groups.  The rows are
        // independent, but allocating/freeing all token and seq-id buffers
        // for every group adds measurable CPU overhead to tree decoding.
        auto batch = llama_batch_init(llama_n_ubatch(ctx), 0, available.size()+paths.size()+1);
        try {
        for (const auto & group : groups) {
            batch.n_tokens = group.rows.size(); int row = 0;
            for (const auto & [path, seqs] : group.rows) {
                batch.token[row] = path.back(); batch.pos[row] = prefix.size()+path.size()-1;
                batch.n_seq_id[row] = seqs.size();
                std::copy(seqs.begin(), seqs.end(), batch.seq_id[row]);
                batch.logits[row] = true; row++;
            }
            decode(batch);
            row = 0;
            for (const auto & [path, seqs] : group.rows) {
                const float * logits = llama_get_logits_ith(ctx, row++);
                outputs[path] = std::vector<float>(logits, logits+vocab);
            }
        }
        } catch (...) { llama_batch_free(batch); throw; }
        llama_batch_free(batch);
        int top_k = q.value("top_k", 64);
        bool binary = q.value("binary", false);
        json result = json::array();
        if (!binary)
            for (const auto & path : paths) result.push_back(distribution(outputs.at(path), top_k));
        branch_logits[id] = std::move(outputs);
        if (binary) {
            binary_tree.resize(paths.size() * (sizeof(int32_t) + 2*sizeof(float)) * top_k);
            static_assert(sizeof(TreeEntry) == 12, "binary tree entry must be 12 bytes");
            size_t offset = 0;
            for (const auto & path : paths) {
                distribution_binary(branch_logits[id].at(path), top_k,
                                    binary_tree.data() + offset);
                offset += static_cast<size_t>(top_k) * sizeof(TreeEntry);
            }
            return {{"binary_tree", {{"rows", paths.size()}, {"top_k", top_k},
                    {"bytes", binary_tree.size()}, {"format", "i32f32f32"}}},
                    {"unique_tree_rows", nodes.size()}};
        }
        return {{"rows", result}, {"unique_tree_rows", nodes.size()}};
    }
};

int main(int argc, char ** argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: native-worker MODEL CONTEXT SEQUENCES");
        Engine engine(argv[1], std::stoi(argv[2]), std::stoi(argv[3]));
        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                auto started = std::chrono::steady_clock::now();
                auto result = engine.call(json::parse(line));
                result["_native_seconds"] = std::chrono::duration<double>(
                    std::chrono::steady_clock::now()-started).count();
                std::cout << json{{"result", result}}.dump() << std::endl;
                if (result.contains("binary_logits") || result.contains("binary_tree")) engine.write_binary(std::cout);
            }
            catch (const std::exception & e) { std::cout << json{{"error", e.what()}}.dump() << std::endl; }
        }
    } catch (const std::exception & e) { std::cerr << e.what() << std::endl; return 1; }
}
