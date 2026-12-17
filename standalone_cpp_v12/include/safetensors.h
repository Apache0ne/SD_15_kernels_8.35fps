#pragma once
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd15 {

enum class DType { F32, F16, BF16, U8, I32, I64, UNKNOWN };

struct TensorView {
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    size_t numel() const {
        size_t n = 1;
        for (auto d : shape) n *= size_t(d);
        return n;
    }
};

class SafeTensorsFile {
    HANDLE hFile_ = INVALID_HANDLE_VALUE;
    HANDLE hMap_  = nullptr;
    const uint8_t* base_ = nullptr;
    size_t file_size_ = 0;
    std::unordered_map<std::string, TensorView> tensors_;

    static DType parse_dtype(const std::string& s) {
        if (s == "F32")  return DType::F32;
        if (s == "F16")  return DType::F16;
        if (s == "BF16") return DType::BF16;
        if (s == "U8")   return DType::U8;
        if (s == "I32")  return DType::I32;
        if (s == "I64")  return DType::I64;
        return DType::UNKNOWN;
    }

    struct Parser {
        const char* p;
        const char* end;
        void skip_ws() {
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
        }
        void expect(char c) {
            skip_ws();
            if (p >= end || *p != c) throw std::runtime_error("Safetensors JSON syntax error");
            ++p;
        }
        std::string parse_string() {
            expect('"');
            std::string out;
            while (p < end && *p != '"') {
                if (*p == '\\') {
                    ++p;
                    if (p >= end) throw std::runtime_error("Truncated escape");
                    char c = *p++;
                    if (c == '"' || c == '\\' || c == '/') out.push_back(c);
                    else if (c == 'n') out.push_back('\n');
                    else if (c == 'r') out.push_back('\r');
                    else if (c == 't') out.push_back('\t');
                    else if (c == 'u' && p + 4 <= end) { p += 4; out.push_back('?'); }
                } else {
                    out.push_back(*p++);
                }
            }
            expect('"');
            return out;
        }
        int64_t parse_int() {
            skip_ws();
            bool neg = false;
            if (p < end && *p == '-') { neg = true; ++p; }
            int64_t v = 0;
            while (p < end && *p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
            return neg ? -v : v;
        }
        void skip_value() {
            skip_ws();
            if (p >= end) return;
            if (*p == '"') { parse_string(); }
            else if (*p == '{') {
                ++p;
                skip_ws();
                if (p < end && *p == '}') { ++p; return; }
                while (p < end) {
                    parse_string();
                    expect(':');
                    skip_value();
                    skip_ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    expect('}');
                    break;
                }
            } else if (*p == '[') {
                ++p;
                skip_ws();
                if (p < end && *p == ']') { ++p; return; }
                while (p < end) {
                    skip_value();
                    skip_ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    expect(']');
                    break;
                }
            } else {
                while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r') ++p;
            }
        }
        std::vector<int64_t> parse_int_array() {
            expect('[');
            std::vector<int64_t> arr;
            skip_ws();
            if (p < end && *p == ']') { ++p; return arr; }
            while (p < end) {
                arr.push_back(parse_int());
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                expect(']');
                break;
            }
            return arr;
        }
    };

public:
    SafeTensorsFile() = default;
    explicit SafeTensorsFile(const std::string& path) { open(path); }
    ~SafeTensorsFile() { close(); }
    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

    void open(const std::string& path) {
        close();
        hFile_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile_ == INVALID_HANDLE_VALUE)
            throw std::runtime_error("Cannot open safetensors: " + path);
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(hFile_, &sz) || sz.QuadPart < 8)
            throw std::runtime_error("Invalid safetensors size: " + path);
        file_size_ = size_t(sz.QuadPart);
        hMap_ = CreateFileMappingA(hFile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap_) throw std::runtime_error("CreateFileMapping failed: " + path);
        base_ = static_cast<const uint8_t*>(MapViewOfFile(hMap_, FILE_MAP_READ, 0, 0, 0));
        if (!base_) throw std::runtime_error("MapViewOfFile failed: " + path);

        uint64_t header_len = 0;
        std::memcpy(&header_len, base_, 8);
        if (8 + header_len > file_size_)
            throw std::runtime_error("Corrupt safetensors header: " + path);
        const uint8_t* data_base = base_ + 8 + header_len;
        const size_t data_avail = file_size_ - size_t(8 + header_len);

        Parser pr{reinterpret_cast<const char*>(base_ + 8),
                  reinterpret_cast<const char*>(base_ + 8 + header_len)};
        pr.expect('{');
        pr.skip_ws();
        while (pr.p < pr.end && *pr.p != '}') {
            std::string key = pr.parse_string();
            pr.expect(':');
            if (key == "__metadata__") {
                pr.skip_value();
            } else {
                pr.expect('{');
                TensorView tv{};
                size_t off0 = 0, off1 = 0;
                pr.skip_ws();
                while (pr.p < pr.end && *pr.p != '}') {
                    std::string field = pr.parse_string();
                    pr.expect(':');
                    if (field == "dtype") tv.dtype = parse_dtype(pr.parse_string());
                    else if (field == "shape") tv.shape = pr.parse_int_array();
                    else if (field == "data_offsets") {
                        auto offs = pr.parse_int_array();
                        if (offs.size() != 2) throw std::runtime_error("Bad data_offsets");
                        off0 = size_t(offs[0]);
                        off1 = size_t(offs[1]);
                    } else {
                        pr.skip_value();
                    }
                    pr.skip_ws();
                    if (pr.p < pr.end && *pr.p == ',') ++pr.p;
                    pr.skip_ws();
                }
                pr.expect('}');
                if (off1 < off0 || off1 > data_avail)
                    throw std::runtime_error("Tensor out of range: " + key);
                tv.data = data_base + off0;
                tv.nbytes = off1 - off0;
                tensors_.emplace(std::move(key), std::move(tv));
            }
            pr.skip_ws();
            if (pr.p < pr.end && *pr.p == ',') ++pr.p;
            pr.skip_ws();
        }
    }

    void close() {
        tensors_.clear();
        if (base_) { UnmapViewOfFile(base_); base_ = nullptr; }
        if (hMap_) { CloseHandle(hMap_); hMap_ = nullptr; }
        if (hFile_ != INVALID_HANDLE_VALUE) { CloseHandle(hFile_); hFile_ = INVALID_HANDLE_VALUE; }
    }

    bool has(const std::string& k) const { return tensors_.count(k) != 0; }
    const TensorView& get(const std::string& k) const {
        auto it = tensors_.find(k);
        if (it == tensors_.end()) throw std::runtime_error("Missing tensor: " + k);
        return it->second;
    }
    const std::unordered_map<std::string, TensorView>& all() const { return tensors_; }
};

} // namespace sd15