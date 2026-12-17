#define NOMINMAX
#include <filesystem>
#include <iostream>
#include "test7_layout.h"
#include "safetensors.h"
int main(int argc,char** argv) try {
    if(argc!=3) throw std::runtime_error("Usage: pack_test7.exe model.safetensors output_directory");
    sd15::SafeTensorsFile sf(argv[1]);
    std::filesystem::create_directories(argv[2]);
    int count=0;
    for(const auto& entry:sf.all()){
        const auto& key=entry.first;
        if(key.find(".resnets.")==std::string::npos ||
           !(key.ends_with(".conv1.W_packed") || key.ends_with(".conv2.W_packed"))) continue;
        const auto name=key.substr(0,key.size()-9);
        if(name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.")!=std::string::npos)
            throw std::runtime_error("Invalid layer name");
        const auto& w=entry.second;
        const auto& s=sf.get(name+".W_scales");
        if(w.shape.size()!=2 || w.shape[0]<=0 || w.shape[0]>1280 ||
           w.shape[1]<=0 || w.shape[1]>65536) throw std::runtime_error(name);
        int n=int(w.shape[0]),k=int(w.shape[1])*2;
        if(n%32 || k%256 || w.nbytes!=size_t(n)*k/2 || s.nbytes!=size_t(n)*k/32)
            throw std::runtime_error("Unsupported shape "+name);
        std::vector<uint8_t> data(w.nbytes+s.nbytes);
        // Scatter original four-byte words directly to the consuming MMA lane.
        for(int c=0;c<n;c++){
            for(int q=0;q<k/64;q++){
                size_t slab=size_t(c/32)*(k/64)+q;
                for(int j=0;j<8;j++){
                    int lane=(c%8)*4+j%4;
                    size_t vec=slab*64+((c/16)%2)*32+lane;
                    size_t word=vec*4+((c/8)%2)*2+j/4;
                    std::memcpy(data.data()+word*4,w.data+size_t(c)*(k/2)+q*32+j*4,4);
                }
            }
            for(int g=0;g<k/128;g++){
                size_t idx=(size_t(c/32)*(k/128)+g)*32+c%32;
                std::memcpy(data.data()+w.nbytes+idx*4,s.data+size_t(c)*(k/32)+4*g,4);
            }
        }
        auto h=test7layout::signature(n,k,w.data,s.data);
        h.payload=test7layout::digest(data.data(),data.size());
        auto path=(std::filesystem::path(argv[2])/(name+".t7")).string();
        std::ofstream out(path,std::ios::binary);
        out.write(reinterpret_cast<const char*>(&h),sizeof(h));
        out.write(reinterpret_cast<const char*>(data.data()),data.size());
        out.close();
        if(!out) throw std::runtime_error("Write failed "+path);
        ++count;
    }
    if(!count) throw std::runtime_error("No Test 7 layers");
    std::cout<<"Packed "<<count<<" Test 7 layers"<<std::endl;
    return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<std::endl; return 1; }
