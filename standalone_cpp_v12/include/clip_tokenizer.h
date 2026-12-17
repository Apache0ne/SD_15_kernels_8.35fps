#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sd15 {

class ClipTokenizer {
    std::unordered_map<std::string, int32_t> encoder_;
    std::unordered_map<std::string, int32_t> bpe_ranks_;
    std::string byte_enc_[256];
    static constexpr int32_t kBosId = 49406;
    static constexpr int32_t kEosId = 49407;
    static constexpr size_t  kMaxLen = 77;

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(char(cp));
        } else if (cp < 0x800) {
            out.push_back(char(0xC0 | (cp >> 6)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(char(0xE0 | (cp >> 12)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        }
    }

    void init_byte_encoder() {
        bool direct[256]{};
        for (int b = 33;  b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? uint32_t(b) : extra++;
            byte_enc_[b].clear();
            append_utf8(byte_enc_[b], cp);
        }
    }

    static uint32_t hex4(const char* p) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = p[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
        }
        return v;
    }

    void load_vocab(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open vocab.json: " + path);
        std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const char* p = txt.data();
        const char* end = p + txt.size();
        auto skip_ws = [&]() { while (p < end && (unsigned char)(*p) <= 32) ++p; };
        auto parse_str = [&]() -> std::string {
            skip_ws();
            if (p >= end || *p != '"') throw std::runtime_error("vocab.json parse error");
            ++p;
            std::string s;
            while (p < end && *p != '"') {
                if (*p == '\\') {
                    ++p;
                    if (p >= end) break;
                    char c = *p++;
                    if (c == '"' || c == '\\' || c == '/') s.push_back(c);
                    else if (c == 'n') s.push_back('\n');
                    else if (c == 'r') s.push_back('\r');
                    else if (c == 't') s.push_back('\t');
                    else if (c == 'b') s.push_back('\b');
                    else if (c == 'f') s.push_back('\f');
                    else if (c == 'u' && p + 4 <= end) {
                        uint32_t cp = hex4(p);
                        p += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                            uint32_t lo = hex4(p + 2);
                            p += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        append_utf8(s, cp);
                    }
                } else {
                    s.push_back(*p++);
                }
            }
            if (p < end && *p == '"') ++p;
            return s;
        };
        skip_ws();
        if (p < end && *p == '{') ++p;
        while (p < end) {
            skip_ws();
            if (p >= end || *p == '}') break;
            std::string tok = parse_str();
            skip_ws();
            if (p < end && *p == ':') ++p;
            skip_ws();
            int32_t id = 0;
            while (p < end && *p >= '0' && *p <= '9') id = id * 10 + (*p++ - '0');
            encoder_.emplace(std::move(tok), id);
            skip_ws();
            if (p < end && *p == ',') ++p;
        }
    }

    void load_merges(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open merges.txt: " + path);
        std::string line;
        std::getline(f, line); // header line
        int32_t rank = 0;
        // OpenAI CLIP uses 48,894 merges (49408 - 256*2 - 2)
        while (std::getline(f, line) && rank < 48894) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto sp = line.find(' ');
            if (sp == std::string::npos) continue;
            std::string key = line.substr(0, sp) + "\x01" + line.substr(sp + 1);
            bpe_ranks_.emplace(std::move(key), rank++);
        }
    }

    static std::string clean_and_lower(const std::string& in) {
        std::string out;
        out.reserve(in.size());
        bool prev_sp = true;
        for (unsigned char c : in) {
            if (c <= 32) {
                if (!prev_sp) { out.push_back(' '); prev_sp = true; }
            } else {
                out.push_back(char(c >= 'A' && c <= 'Z' ? (c + 32) : c));
                prev_sp = false;
            }
        }
        while (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    }

    // Matches CLIP regex: <|startoftext|>|<|endoftext>|'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\s a-z0-9]+
    static std::vector<std::string> split_words(const std::string& text) {
        std::vector<std::string> words;
        const size_t n = text.size();
        size_t i = 0;
        auto is_alpha = [](unsigned char c) { return (c >= 'a' && c <= 'z') || c >= 0x80; };
        auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
        while (i < n) {
            if (text[i] == ' ') { ++i; continue; }
            if (text.compare(i, 15, "<|startoftext|>") == 0) { words.push_back("<|startoftext|>"); i += 15; continue; }
            if (text.compare(i, 13, "<|endoftext|>") == 0) { words.push_back("<|endoftext|>"); i += 13; continue; }
            if (text[i] == '\'' && i + 1 < n) {
                if (i + 2 < n && (text.compare(i, 3, "'re") == 0 || text.compare(i, 3, "'ve") == 0 || text.compare(i, 3, "'ll") == 0)) {
                    words.push_back(text.substr(i, 3)); i += 3; continue;
                }
                char c1 = text[i + 1];
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    words.push_back(text.substr(i, 2)); i += 2; continue;
                }
            }
            if (is_alpha((unsigned char)text[i])) {
                size_t j = i;
                while (j < n && is_alpha((unsigned char)text[j])) ++j;
                words.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_digit((unsigned char)text[i])) {
                words.push_back(text.substr(i, 1));
                ++i;
            } else {
                size_t j = i;
                while (j < n && text[j] != ' ' && !is_alpha((unsigned char)text[j]) && !is_digit((unsigned char)text[j])) {
                    if (j > i && text[j] == '\'') break;
                    ++j;
                }
                words.push_back(text.substr(i, j - i));
                i = j;
            }
        }
        return words;
    }

    std::vector<std::string> bpe(const std::string& token) const {
        std::vector<std::string> syms;
        for (unsigned char b : token) syms.push_back(byte_enc_[b]);
        if (syms.empty()) return syms;
        syms.back() += "</w>";
        while (syms.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = bpe_ranks_.find(syms[i] + "\x01" + syms[i + 1]);
                if (it != bpe_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            std::string first = syms[best_idx], second = syms[best_idx + 1];
            std::vector<std::string> next;
            next.reserve(syms.size());
            for (size_t i = 0; i < syms.size(); ) {
                if (i + 1 < syms.size() && syms[i] == first && syms[i + 1] == second) {
                    next.push_back(first + second);
                    i += 2;
                } else {
                    next.push_back(std::move(syms[i]));
                    ++i;
                }
            }
            syms = std::move(next);
        }
        return syms;
    }

public:
    void load(const std::string& tokenizer_dir) {
        init_byte_encoder();
        load_vocab(tokenizer_dir + "/vocab.json");
        load_merges(tokenizer_dir + "/merges.txt");
    }

    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> ids;
        ids.reserve(kMaxLen);
        ids.push_back(kBosId);
        std::string norm = clean_and_lower(text);
        for (const auto& w : split_words(norm)) {
            if (w == "<|startoftext|>") { ids.push_back(kBosId); continue; }
            if (w == "<|endoftext|>")   { ids.push_back(kEosId); continue; }
            for (const auto& piece : bpe(w)) {
                auto it = encoder_.find(piece);
                ids.push_back(it != encoder_.end() ? it->second : kEosId);
                if (ids.size() == kMaxLen - 1) break;
            }
            if (ids.size() == kMaxLen - 1) break;
        }
        ids.push_back(kEosId);
        while (ids.size() < kMaxLen) ids.push_back(kEosId);
        return ids;
    }
};

} // namespace sd15