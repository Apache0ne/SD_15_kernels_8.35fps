#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <stdexcept>
namespace test7layout {
// Non-cryptographic checksum for stale checkpoints and accidental corruption.
inline uint64_t digest(const uint8_t* p,size_t bytes){
    uint64_t h=14695981039346656037ull;
    if(bytes%8) throw std::runtime_error("Unaligned Test 7 payload");
    for(size_t i=0;i<bytes;i+=8){
        uint64_t v;
        std::memcpy(&v,p+i,8);
        h=(h^v)*1099511628211ull;
    }
    return h;
}
struct Header { uint64_t version,n,k,w,s,payload; };
inline Header signature(int n,int k,const uint8_t* w,const uint8_t* s){
    return {0x5445535437570001ull,uint64_t(n),uint64_t(k),
            digest(w,size_t(n)*k/2),digest(s,size_t(n)*k/32),0};
}
inline std::vector<uint8_t> read(const std::string& path,int n,int k,
                                 const uint8_t* w,const uint8_t* s){
    std::ifstream in(path,std::ios::binary);
    Header h{},ref=signature(n,k,w,s);
    std::vector<uint8_t> data(size_t(n)*k/32*17);
    if(!in.read(reinterpret_cast<char*>(&h),sizeof(h)) || h.version!=ref.version ||
       h.n!=ref.n || h.k!=ref.k || h.w!=ref.w || h.s!=ref.s ||
       !in.read(reinterpret_cast<char*>(data.data()),data.size()) ||
       in.peek()!=std::char_traits<char>::eof() || digest(data.data(),data.size())!=h.payload)
        throw std::runtime_error("Missing, stale or damaged Test 7 layout. Run pack_test7.exe for "+path);
    return data;
}
}
