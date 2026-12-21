// Query-major arrays. Midrank doubled (1-based), tie pairs are counted exactly.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdint>
using I = int32_t;
extern "C" __declspec(dllexport)
void encode38(int m, int n, const double *x, I *order, I *rank, I *ties) {
    for(int q=0;q<n;++q,x+=m,order+=m,rank+=m){
        std::iota(order,order+m,0);
        std::sort(order,order+m,[x](int i,int j){return x[i]<x[j];});
        int pairs=0;
        for(int a=0,b;a<m;a=b){
            b=a+1;
            while(b<m && x[order[b]]==x[order[a]]) ++b;
            for(int i=a;i<b;++i) rank[order[i]]=a+b+1;
            pairs+=(b-a)*(b-a-1)/2;
        }
        ties[q]=pairs;
    }
}

static inline int prefix(const int *tree,int k){
    int v=0;
    for(;k;k-=k&-k) v+=tree[k];
    return v;
}

extern "C" __declspec(dllexport)
void corr38(int m,int n,const I *order,const I *x,const I *y,double *sp,I *sum){
    for(int q=0;q<n;++q,order+=m,x+=m,y+=m){
        int tree[801]={};
        int num=0;
        int64_t xx=0,xy=0,yy=0;
        for(int a=0,b;a<m;a=b){
            b=a+1;
            while(b<m && x[order[b]]==x[order[a]]) ++b;
            // Query the entire tied X group before insertion. Skip equal Y.
            for(int i=a;i<b;++i){
                int id=order[i], t=y[id];
                num+=prefix(tree,t-1)+prefix(tree,t)-a;
                int u=x[id]-m-1,v=t-m-1;
                xx+=u*u; yy+=v*v; xy+=u*v;
            }
            for(int i=a;i<b;++i)
                for(int k=y[order[i]];k<=2*m;k+=k&-k) ++tree[k];
        }
        sp[q]=xy/std::sqrt(double(xx)*yy);
        sum[q]=num;
    }
}
