// Two independently seeded min-conflicts search paths, coupled across clocks.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
using namespace std;
constexpr int N=16, B=12;
using Board=array<int,N>;
int attacks(const Board& r,int i,int j) {
    return r[i]==r[j] || abs(r[i]-r[j])==abs(i-j);
}
int check(const Board& r) {
    int s=0;
    for(int i=0;i<N;i++) for(int j=0;j<i;j++) s+=attacks(r,i,j);
    return s;
}
void run(unsigned seed,int blocks){
    mt19937 rng(seed);
    auto draw=[&](int n){return uniform_int_distribution<int>(0,n-1)(rng);};
    Board r,counts{},choices;
    for(int &v:r) v=draw(N);
    for(int i=0;i<N;i++) for(int j=0;j<i;j++) if(attacks(r,i,j)) counts[i]++,counts[j]++;
    int best=check(r),age=0;
    for(int m=1;m<=blocks;m++){
        int current=best;
        for(int step=0;step<B;step++){
            int n=0;
            for(int j=0;j<N;j++) if(counts[j]) choices[n++]=j;
            if(!n) {current=0; break;}
            int i=choices[draw(n)];
            Board costs{};
            for(int j=0;j<N;j++) if(i!=j){
                counts[j]-=attacks(r,i,j);
                int d=abs(i-j), y=r[j];
                costs[y]++;
                if(y>=d) costs[y-d]++;
                if(y+d<N) costs[y+d]++;
            }
            int lo=*min_element(costs.begin(),costs.end());
            n=0;
            for(int y=0;y<N;y++) if(costs[y]==lo) choices[n++]=y;
            r[i]=choices[draw(n)];
            counts[i]=lo;
            current=0;
            for(int j=0;j<N;j++){
                if(j!=i) counts[j]+=attacks(r,i,j);
                current+=counts[j];
            }
            current/=2;
            age++;
            if(current<best) best=current,age=0;
        }
        assert(current==check(r) && current==best);
        cout<<','<<current<<','<<age;
    }
}
int main(int argc,char** argv){
    assert(argc==4);
    int first=stoi(argv[1]), size=stoi(argv[2]), prefix=stoi(argv[3]);
    for(int i=first;i<first+size;i++){
        cout<<i;
        run(i*2,prefix?prefix:7);
        if(!prefix) run(i*2+1,6);
        cout<<'\n';
    }
}
