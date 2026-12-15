// Discrete constructions for two distance instances and one minimum-area instance.
#include <array>
#include <random>
#include <algorithm>
#include <cassert>
#include <iostream>
using namespace std;
constexpr int S=10000;
struct Point{int x,y,z;};
struct Objective{
    int num,den;
    array<int,3> lo,hi;
    bool better(Objective b)const{return 1LL*num*b.den>1LL*den*b.num;}
};
template<int N,bool tri>
Objective evaluate(const array<Point,N>& x){
    Objective s{1000000000,0,{},{}};
    for(int i=0;i<N;i++)for(int j=0;j<i;j++){
        int a=x[i].x-x[j].x,b=x[i].y-x[j].y,c=x[i].z-x[j].z;
        if constexpr(tri){
            for(int k=0;k<j;k++){
                int det=abs(a*(x[k].y-x[j].y)-b*(x[k].x-x[j].x));
                if(det<s.num){s.num=det;s.lo={i,j,k};}
            }
            s.den=S*S;
        }else{
            int q=a*a+b*b+c*c;
            if(q<s.num){s.num=q;s.lo={i,j,0};}
            if(q>s.den){s.den=q;s.hi={i,j,0};}
        }
    }
    assert(s.den>0);
    return s;
}
template<int N,bool tri,bool space>
void run(int task, int id, int when){
    mt19937 rng(7000000+task*10000+id);
    auto uniform=[&](int max){return uniform_int_distribution<int>(0,max)(rng);};
    array<Point,N> x;
    for(auto &p:x){
        p={uniform(S),uniform(S),space?uniform(S):0};
        if(tri && p.x+p.y>S){p.x=S-p.x;p.y=S-p.y;}
    }
    auto s=evaluate<N,tri>(x);
    int streak=0,count=0;
    cout<<task<<' '<<id<<' '<<when;
    for(int w=0;w<5;++w){
        cout<<' '<<s.num<<' '<<s.den<<' '<<streak<<' '<<count;
        count=0;
        for(int t=0;t<256;t++){
            int k=uniform(tri?2:3);
            int i=tri?s.lo[k]:(k<2?s.lo[k]:s.hi[k-2]);
            auto old=x[i];
            int scale=(w<when?1:12)*(tri?2:1);
            auto change=[&](int v){return clamp(v+(uniform(4000)-2000)/scale,0,S);};
            x[i]={change(old.x),change(old.y),space?change(old.z):0};
            if(tri && x[i].x+x[i].y>S){x[i].x=S-x[i].x;x[i].y=S-x[i].y;}
            auto next=evaluate<N,tri>(x);
            if(next.better(s)){s=next;streak=0;count++;}
            else{x[i]=old;streak++;}
        }
    }
    cout<<' '<<s.num<<' '<<s.den;
    for(auto p:x)cout<<' '<<p.x<<' '<<p.y<<' '<<p.z;
    cout<<'\n';
}
int main(){
    for(int id=0;id<1160;id++)for(int k=0;k<=5;k++){
        run<16,false,false>(0,id,k);
        run<14,false,true>(1,id,k);
        run<11,true,false>(2,id,k);
    }
}
