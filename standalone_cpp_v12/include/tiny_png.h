#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace sd15 {

// Self-contained RFC-2083 24-bit RGB PNG writer using zlib stored blocks (zero external deps, <0.5ms).
inline void write_png_rgb(const std::string& path, int w, int h, const uint8_t* rgb) {
    static uint32_t crc_tab[256];
    static bool crc_ready = false;
    if (!crc_ready) {
        for (uint32_t n = 0; n < 256; ++n) {
            uint32_t c = n;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            crc_tab[n] = c;
        }
        crc_ready = true;
    }
    auto crc32 = [&](const uint8_t* d, size_t n) {
        uint32_t c = 0xffffffffu;
        for (size_t i = 0; i < n; ++i) c = crc_tab[(c ^ d[i]) & 0xffu] ^ (c >> 8);
        return c ^ 0xffffffffu;
    };
    auto be32 = [](std::vector<uint8_t>& out, uint32_t v) {
        out.push_back(uint8_t(v >> 24)); out.push_back(uint8_t(v >> 16));
        out.push_back(uint8_t(v >> 8));  out.push_back(uint8_t(v));
    };
    auto chunk = [&](std::vector<uint8_t>& out, const char tag[4], const uint8_t* data, size_t len) {
        be32(out, uint32_t(len));
        size_t start = out.size();
        out.insert(out.end(), tag, tag + 4);
        out.insert(out.end(), data, data + len);
        be32(out, crc32(out.data() + start, 4 + len));
    };

    const size_t row_bytes = 1 + size_t(w) * 3;
    const size_t raw_size = size_t(h) * row_bytes;
    std::vector<uint8_t> raw(raw_size);
    uint32_t s1 = 1, s2 = 0;
    for (int y = 0; y < h; ++y) {
        uint8_t* dst = raw.data() + size_t(y) * row_bytes;
        dst[0] = 0; // filter None
        const uint8_t* src = rgb + size_t(y) * size_t(w) * 3;
        for (size_t i = 0; i < size_t(w) * 3; ++i) dst[1 + i] = src[i];
        for (size_t i = 0; i < row_bytes; ++i) {
            s1 += dst[i]; if (s1 >= 65521u) s1 -= 65521u;
            s2 += s1;     if (s2 >= 65521u) s2 -= 65521u;
        }
    }
    std::vector<uint8_t> zbuf;
    zbuf.reserve(raw_size + (raw_size / 65535 + 1) * 5 + 6);
    zbuf.push_back(0x78); zbuf.push_back(0x01); // zlib no-compression header
    for (size_t off = 0; off < raw_size; ) {
        uint16_t blk = uint16_t(raw_size - off > 65535 ? 65535 : raw_size - off);
        bool last = (off + blk == raw_size);
        zbuf.push_back(last ? 1 : 0);
        zbuf.push_back(uint8_t(blk & 0xff)); zbuf.push_back(uint8_t(blk >> 8));
        uint16_t nblk = uint16_t(~blk);
        zbuf.push_back(uint8_t(nblk & 0xff)); zbuf.push_back(uint8_t(nblk >> 8));
        zbuf.insert(zbuf.end(), raw.data() + off, raw.data() + off + blk);
        off += blk;
    }
    be32(zbuf, (s2 << 16) | s1);

    std::vector<uint8_t> png;
    png.reserve(zbuf.size() + 64);
    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.insert(png.end(), sig, sig + 8);
    std::vector<uint8_t> ihdr;
    be32(ihdr, uint32_t(w)); be32(ihdr, uint32_t(h));
    ihdr.push_back(8); ihdr.push_back(2); ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
    chunk(png, "IHDR", ihdr.data(), ihdr.size());
    chunk(png, "IDAT", zbuf.data(), zbuf.size());
    chunk(png, "IEND", nullptr, 0);

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot open output PNG: " + path);
    if (std::fwrite(png.data(), 1, png.size(), fp) != png.size()) {
        std::fclose(fp);
        throw std::runtime_error("Failed writing PNG: " + path);
    }
    std::fclose(fp);
}

} // namespace sd15