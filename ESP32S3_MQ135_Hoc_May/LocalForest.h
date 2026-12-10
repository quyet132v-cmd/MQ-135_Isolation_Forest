#pragma once
#include <stdint.h>
#include <math.h>
#include <algorithm>

// Isolation Forest for four raw ADC window features [mean, min, max, population SD].
namespace mq {
constexpr int BaselineSize=48, TreeCount=48, Subsample=32, MaxDepth=5;
struct Features { float v[4]; };

class Forest {
  struct Node {
    float split;
    int8_t dim, left, right;
    uint8_t size;
  };
  static constexpr int NodeCount=2*Subsample-1;
  Node trees[TreeCount][NodeCount]{};
  float correction[Subsample+1]{};
  uint32_t rng=0;
  float cutoff=0;
  bool hasSplits=false;

  uint32_t next() {
    rng^=rng<<13;
    rng^=rng>>17;
    rng^=rng<<5;
    return rng;
  }
  int build(Node *tree,int &used,const Features* rows,uint8_t* ids,int n,int depth) {
    int at=used++;
    Node &node=tree[at];
    node.dim=-1; node.size=n;
    if(n<2 || depth==MaxDepth) return at;
    int choices[4], k=0;
    float lo[4],hi[4];
    for(int j=0;j<4;j++) {
      lo[j]=hi[j]=rows[ids[0]].v[j];
      for(int i=1;i<n;i++) {
        lo[j]=std::min(lo[j],rows[ids[i]].v[j]);
        hi[j]=std::max(hi[j],rows[ids[i]].v[j]);
      }
      if(lo[j]<hi[j]) choices[k++]=j;
    }
    if(k==0) return at;
    int dim=choices[next()%k];
    double fraction=double(next())/4294967296.0;
    node.split=float(lo[dim]+fraction*(double(hi[dim])-lo[dim]));
    if(node.split>=hi[dim]) node.split=lo[dim];
    int leftCount=0;
    for(int i=0;i<n;i++)
      if(rows[ids[i]].v[dim]<=node.split) std::swap(ids[i],ids[leftCount++]);
    node.dim=dim;
    node.left=build(tree,used,rows,ids,leftCount,depth+1);
    node.right=build(tree,used,rows,ids+leftCount,n-leftCount,depth+1);
    return at;
  }

public:
  void fit(const Features (&rows)[BaselineSize]) {
    rng=0x6a09e667; hasSplits=false;
    for(int n=2;n<=Subsample;n++) correction[n]=correction[n-1]+2.0f/n;
    for(int t=0;t<TreeCount;t++) {
      uint8_t ids[BaselineSize];
      for(int i=0;i<BaselineSize;i++) ids[i]=i;
      for(int i=0;i<Subsample;i++) {
        int j=i+int(next()%(BaselineSize-i));
        std::swap(ids[i],ids[j]);
      }
      int used=0;
      build(trees[t],used,rows,ids,Subsample,0);
      hasSplits |= trees[t][0].dim>=0;
    }
    float values[BaselineSize];
    for(int i=0;i<BaselineSize;i++) values[i]=score(rows[i]);
    std::sort(values,values+BaselineSize);
    // Linearly interpolated empirical 98th percentile of baseline anomaly scores.
    float pos=0.98f*(BaselineSize-1);
    int i=int(pos);
    cutoff=values[i]+(pos-i)*(values[i+1]-values[i]);
  }
  float score(const Features& x) const {
    double path=0;
    for(int t=0;t<TreeCount;t++) {
      int at=0,depth=0;
      while(trees[t][at].dim>=0) {
        const Node& n=trees[t][at];
        at=x.v[n.dim]<=n.split?n.left:n.right;
        ++depth;
      }
      path+=depth+correction[trees[t][at].size];
    }
    return float(exp2(-path/(TreeCount*correction[Subsample])));
  }
  float threshold() const { return cutoff; }
  bool usable() const { return hasSplits; }
};
}
