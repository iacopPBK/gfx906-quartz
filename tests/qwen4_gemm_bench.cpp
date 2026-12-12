// hipcc -O2 -std=c++17 --offload-arch=gfx906 -fno-strict-aliasing -Iquartz tests/qwen4_gemm_bench.cpp -o /tmp/q4bench
// flock --exclusive /tmp/quartz-gpu.lock /tmp/q4bench
#include "kernels/dev.h"
#include "kernels/pf_gemm.h"
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
namespace q40 {
#include "arch/qwen4/qwen4_gemm.h"
}

static void check(hipError_t err) {
    if (err != hipSuccess) {
        fprintf(stderr, "%s\n", hipGetErrorString(err));
        exit(1);
    }
}

template<class T> T *buffer(size_t n, bool init = false) {
    T *p;
    check(hipMalloc(&p, n * sizeof(T)));
    if (init) {
        static std::mt19937 rng(42);
        std::vector<T> data(n);
        for (auto &x : data) x = sizeof(T) == 1 ? int(rng()%255)-127 : (1+rng()%64)*0.0005f;
        check(hipMemcpy(p, data.data(), n*sizeof(T), hipMemcpyHostToDevice));
    }
    return p;
}

int main() {
    constexpr int cap = 4096, weights = 8192*2048;
    check(hipSetDevice(1));
    auto peer = buffer<unsigned short>(cap*2048);
    check(hipSetDevice(0));
    check(hipDeviceEnablePeerAccess(1, 0));
    auto a = buffer<int8_t>(cap*4096, true);
    auto sa = buffer<float>(cap*4096/32, true);
    auto w = buffer<char>(weights, true);
    auto sw = buffer<__half>(weights/32, true);
    auto c = buffer<float>(cap*8192);
    hipEvent_t start, end;
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
    struct Shape { int n, k, bf; };
    Shape shapes[] = {{6144,2048,0},{2048,2048,1},{256,2048,0},{4096,2048,0},
                      {32,2048,0},{2048,256,0},{8192,2048,0},{2048,2048,0},{2048,4096,0}};
    puts("M,N,K,bf16,base_us,t64_us,g1_us,g2_us,g8_us,n32_us,n32t64_us,dispatch_us");
    for (int m : {1024,512,256,128,63,65,129,513,897,2048,4096}) for (auto shape : shapes) {
        int n=shape.n, k=shape.k, bf=shape.bf;
        int mp = (m+127)/128*128;
        q40::p4_gemm_launch op{m, nullptr, a, sa, mp, w, sw, k, k, c, n, n, bf, bf ? peer : nullptr};
        auto launch = [&](int v) {
            switch (v) {
                case 0: return m <= 64 ? op.run<64,64>() : op.run<128,64>();
                case 1: return op.run<64,64>();
                case 2: return op.run<128,64,1>();
                case 3: return op.run<128,64,2>();
                case 4: return op.run<128,64,8>();
                case 5: return op.run<128,32>();
                case 6: return op.run<64,32>();
                default: return op.dispatch();
            }
        };
        size_t bytes = size_t(m)*n*(bf ? 2 : 4);
        std::vector<char> ref(bytes), got(bytes);
        constexpr int variants = 8, repeats = 8;
        std::vector<float> samples[variants];
        for (int v=0; v<variants; ++v) {
            check(hipMemset(c, v, bytes));
            if (bf) {
                check(hipSetDevice(1));
                check(hipMemset(peer, 0xaa, bytes));
                check(hipDeviceSynchronize());
                check(hipSetDevice(0));
            }
            launch(v);
            check(hipDeviceSynchronize());
            check(hipMemcpy(got.data(), c, bytes, hipMemcpyDeviceToHost));
            if (!v) ref = got;
            if (ref != got) return fprintf(stderr,"Mismatch M=%d N=%d K=%d variant=%d\n",m,n,k,v), 1;
            if (bf) {
                check(hipMemcpy(got.data(), peer, bytes, hipMemcpyDeviceToHost));
                if (ref != got) return fprintf(stderr,"Peer mismatch M=%d variant=%d\n",m,v), 1;
            }
            launch(v);
        }
        for (int round=0; round<9; ++round) for (int i=0; i<variants; ++i) {
            int v = (i+round)%variants;
            check(hipEventRecord(start));
            for (int j=0; j<repeats; ++j) launch(v);
            check(hipEventRecord(end));
            check(hipEventSynchronize(end));
            float ms;
            check(hipEventElapsedTime(&ms,start,end));
            samples[v].push_back(ms*1000/repeats);
        }
        printf("%d,%d,%d,%d",m,n,k,bf);
        for (auto &s : samples) {
            std::sort(s.begin(),s.end());
            printf(",%.2f",s[s.size()/2]);
        }
        puts("");
        fflush(stdout);
    }
}
