// Independent worker. Recompute all queen conflicts from row and diagonal loads.
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>

struct Random {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    int draw(uint64_t n) {
        assert(n);
        uint64_t x;
        do { x = next(); } while (x < (-n)%n);
        return x%n;
    }
};

template<int N> struct Search {
    std::array<int,N> queen, row{};
    std::array<int,2*N> left{}, right{};
    Random rng;
    int pairs = 0;
    int attacks(int c,int r) const {
        return row[r] + left[c+r] + right[N+c-r];
    }
    void update(int c,int r,int d) {
        row[r]+=d; left[c+r]+=d; right[N+c-r]+=d;
    }
    explicit Search(uint64_t stream) : rng{stream} {
        for(int c=0;c<N;++c){
            int r = queen[c] = rng.draw(N);
            pairs+=attacks(c,r);
            update(c,r,1);
        }
    }
    int direct() const {
        int p=0;
        for(int c=0;c<N;++c) for(int j=0;j<c;++j) {
            int diff=queen[c]-queen[j];
            p += diff==0 || diff==c-j || diff==j-c;
        }
        return p;
    }
    int advance(int steps) {
        std::array<int,N> choices;
        for(int s=0;s<steps && pairs;++s){
            int count=0;
            for(int c=0;c<N;++c)
                if(attacks(c,queen[c])>3) choices[count++]=c;
            int c=choices[rng.draw(count)];
            update(c,queen[c],-1);
            int old = attacks(c,queen[c]), lo=N;
            count=0;
            for(int r=0;r<N;++r){
                int v=attacks(c,r);
                if(v<lo) { lo=v; count=0; }
                if(v==lo) choices[count++]=r;
            }
            queen[c]=choices[rng.draw(count)];
            update(c,queen[c],1);
            assert(lo<=old);
            pairs+=lo-old;
        }
        assert(pairs==direct());
        return pairs;
    }
};

template<int N> void run(int start, int n) {
    // Disjoint stream positions. Each search uses much less than 2^20 draws.
    constexpr uint64_t jump=0x9e3779b97f4a7c15ULL << 20;
    std::array<int,16> hist{};
    for(int i=start;i<start+n;++i){
        Search<N> a(jump*(2*i)), b(jump*(2*i+1));
        int prefix=a.advance(24);
        bool late_a=a.advance(60)==0;
        bool never=a.advance(12)==0;
        bool late_b=b.advance(12)==0;
        bool early_b=b.advance(60)==0;
        int code=8*(prefix>=4)+4*(!prefix || early_b)+2*(late_a || late_b)+never;
        ++hist[code];
    }
    for(int code=0;code<16;++code) std::cout<<hist[code]<<'\n';
}

int main(int argc, char** argv) {
    assert(argc==4);
    int n=std::stoi(argv[1]), first=std::stoi(argv[2]), size=std::stoi(argv[3]);
    switch(n){
        case 12: run<12>(first,size); break;
        case 16: run<16>(first,size); break;
        case 20: run<20>(first,size); break;
        case 24: run<24>(first,size); break;
        default: return 1;
    }
}
