// fastcommit: C++ core for committer.py (spanning check + merge simulation on token ids).
// Python keeps the tokenizer-faithful parts (pretokenize, canonical encode) and calls:
//   core.spanning_ok(pending_bytes, c)            -> bool
//   core.possible_first(byte_ids, byte_id)       -> token id (>=0) if the reachable first-piece set is a
//                                                     singleton, -1 if not
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
namespace py = pybind11;

struct Core {
    std::vector<std::string> tok;                       // id -> bytes
    std::vector<std::pair<std::string,int>> sorted_;    // (bytes, id) sorted by bytes
    std::unordered_set<std::string> tokset;
    size_t LMAX = 0;
    std::unordered_map<uint64_t, std::pair<int,int>> rank;   // (a<<32|b) -> (rank, result)
    std::vector<std::vector<std::pair<int,int>>> left;        // a -> [(b, result)]
    std::vector<int> tok_len;                                 // id -> byte length
    std::unordered_map<int, char> selfd_cache;
    std::unordered_map<std::string, int> id_of;               // bytes -> id
    std::vector<std::vector<int>> partners;                   // a -> partner ids b, sorted by tok[b]

    Core(const std::vector<std::string>& toks, const std::vector<std::tuple<int,int,int>>& merges) : tok(toks) {
        left.resize(tok.size()); tok_len.resize(tok.size());
        for (size_t i = 0; i < tok.size(); ++i) {
            tok_len[i] = tok[i].size();
            if (!tok[i].empty()) { sorted_.push_back({tok[i], (int)i}); tokset.insert(tok[i]); LMAX = std::max(LMAX, tok[i].size()); }
        }
        std::sort(sorted_.begin(), sorted_.end());
        int r = 0;
        for (auto& [a, b, res] : merges) { rank[((uint64_t)a << 32) | (uint32_t)b] = {r++, res}; left[a].push_back({b, res}); }
        for (size_t i = 0; i < tok.size(); ++i) if (!tok[i].empty()) id_of[tok[i]] = i;
        partners.resize(tok.size());
        for (size_t a = 0; a < left.size(); ++a) {
            for (auto& [b, res] : left[a]) partners[a].push_back(b);
            std::sort(partners[a].begin(), partners[a].end(), [&](int x, int y) { return tok[x] < tok[y]; });
        }
    }
    // does any merge partner of L extend (or equal) w's bytes?  (sound over-approximation of
    // "w, or something w can grow into, can merge leftward with L")
    bool partner_extends(int L, const std::string& w) const {
        auto& v = partners[L];
        auto it = std::lower_bound(v.begin(), v.end(), w, [&](int x, const std::string& s) { return tok[x] < s; });
        return it != v.end() && tok[*it].compare(0, w.size(), w) == 0;
    }
    // frontier piece w is inert if no token that could ever be its left neighbour (any vocab token that is a
    // suffix of the known bytes before the frontier) has a partner extending w.
    std::vector<int> suffix_tokens(const std::string& known, size_t frontier_start) const {
        std::vector<int> out;
        for (size_t l = 1; l <= std::min(LMAX, frontier_start); ++l) {
            auto it = id_of.find(known.substr(frontier_start - l, l));
            if (it != id_of.end()) out.push_back(it->second);
        }
        return out;
    }
    bool inert(const std::vector<int>& left_cands, const std::string& w) const {
        for (int L : left_cands) if (partner_extends(L, w)) return false;
        return true;
    }
    static uint64_t key(int a, int b) { return ((uint64_t)a << 32) | (uint32_t)b; }

    bool spanning_ok(const std::string& p, int c) const {
        int k = p.size();
        for (int a = std::max(0, c - (int)LMAX + 1); a < c; ++a) {
            for (int b = c + 1; b <= std::min(k, a + (int)LMAX); ++b)
                if (tokset.count(p.substr(a, b - a))) return false;
            std::string q = p.substr(a, k - a);
            if ((int)q.size() < (int)LMAX) {
                auto it = std::lower_bound(sorted_.begin(), sorted_.end(), std::make_pair(q, -1));
                for (; it != sorted_.end() && it->first.compare(0, q.size(), q) == 0; ++it)
                    if ((int)it->first.size() > std::max((int)q.size(), c - a)) return false;
            }
        }
        return true;
    }

    void det_bpe(std::vector<int>& ps) const {
        while (true) {
            int best = -1, bi = -1, res = -1;
            for (size_t i = 0; i + 1 < ps.size(); ++i) {
                auto it = rank.find(key(ps[i], ps[i+1]));
                if (it != rank.end() && (best < 0 || it->second.first < best)) { best = it->second.first; bi = i; res = it->second.second; }
            }
            if (best < 0) return;
            ps[bi] = res; ps.erase(ps.begin() + bi + 1);      // merge the leftmost occurrence of the min-rank pair only
        }
    }
    // token derivable from its own bytes alone (needed for a crossing partner to be realizable)
    bool selfd(int t, const std::vector<int>& byte_id) {
        auto it = selfd_cache.find(t); if (it != selfd_cache.end()) return it->second;
        std::vector<int> ps; for (unsigned char ch : tok[t]) ps.push_back(byte_id[ch]);
        det_bpe(ps);
        bool ok = ps.size() == 1 && ps[0] == t;
        selfd_cache[t] = ok; return ok;
    }

    int possible_first(const std::vector<int>& start, const std::vector<int>& byte_id) {
        std::string known; for (int b : start) known += tok[b];
        std::unordered_map<size_t, std::vector<int>> suffix_cache;
        std::unordered_set<std::string> seen;
        auto ser = [](const std::vector<int>& v) { return std::string((const char*)v.data(), v.size() * sizeof(int)); };
        std::vector<std::vector<int>> stack{start};
        seen.insert(ser(start));
        int first = -1;
        while (!stack.empty()) {
            std::vector<int> st = std::move(stack.back()); stack.pop_back();
            { std::vector<int> f = st; det_bpe(f); if (first < 0) first = f[0]; else if (f[0] != first) return -1; }
            // next deterministic merge among known pieces
            int best = -1, bi = -1, res = -1;
            for (size_t i = 0; i + 1 < st.size(); ++i) {
                auto it = rank.find(key(st[i], st[i+1]));
                if (it != rank.end() && (best < 0 || it->second.first < best)) { best = it->second.first; bi = i; res = it->second.second; }
            }
            if (best >= 0) {
                std::vector<int> out = st; out[bi] = res; out.erase(out.begin() + bi + 1);
                if (seen.insert(ser(out)).second) stack.push_back(std::move(out));
            }
            // frontier piece merges rightward with an unknown continuation
            int pn = st.back();
            size_t frontier_start = 0; for (size_t i = 0; i + 1 < st.size(); ++i) frontier_start += tok_len[st[i]];
            auto sc = suffix_cache.find(frontier_start);
            if (sc == suffix_cache.end()) sc = suffix_cache.emplace(frontier_start, suffix_tokens(known, frontier_start)).first;
            const std::vector<int>& left_cands = sc->second;
            bool any_inert = false;
            for (auto& [r, w] : left[pn]) {
                if (selfd(r, byte_id)) {
                    if (st.size() > 1 && inert(left_cands, tok[w])) { any_inert = true; continue; }
                    std::vector<int> nx = st; nx.back() = w;
                    if (seen.insert(ser(nx)).second) stack.push_back(std::move(nx));
                }
            }
            if (any_inert) {   // dead frontier: the rest evolves deterministically -> exactly one outcome
                std::vector<int> rest(st.begin(), st.end() - 1); det_bpe(rest);
                if (first < 0) first = rest[0]; else if (rest[0] != first) return -1;
            }
        }
        return first;
    }
};

PYBIND11_MODULE(fastcommit, m) {
    py::class_<Core>(m, "Core")
        .def(py::init<const std::vector<std::string>&, const std::vector<std::tuple<int,int,int>>&>())
        .def("spanning_ok", [](const Core& c, py::bytes p, int cc) { return c.spanning_ok(std::string(p), cc); })
        .def("possible_first", &Core::possible_first);
}
