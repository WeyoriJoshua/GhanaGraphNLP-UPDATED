"""Known-mechanism synthetic retrieval benchmark; independent query groups, signed log-edge evidence.
This tests attribution rules, not the Ghanaian data-generating process.
"""
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.sparse import csr_matrix
from math import sqrt
GRID=(0.,.125,.25,.5,1.,2.,4.,8.)
SCENARIOS=('S-A','S-B','S-C','S-D','S-E','S-F')

def generate(rng,scenario,n,shift=False):
    k=12;E=rng.normal(size=(n,k));D=rng.normal(size=(n,k));r=rng.normal(size=(n,k));bridge=rng.permutation(n)
    # Query -> bridge is a permutation graph (unit edge); bridge -> candidate edges carry positive weights.
    B=np.empty_like(r);B[bridge]=np.exp(r);A=csr_matrix((np.ones(n),(np.arange(n),bridge)),shape=(n,n));G=np.log(A@B)
    flat=np.log(B[bridge]);assert np.array_equal(G,flat)
    if scenario=='S-C':D=G.copy()
    wt,wg={'S-A':(1.5,0.),'S-B':(0.,2.5),'S-C':(1.,2.),'S-D':(1.3,1.8),'S-E':(1.3,-1.8 if shift else 1.8),'S-F':(1.3,0. if shift else 1.8)}[scenario]
    logits=wt*E+wg*G
    if scenario=='S-A':logits+=1.2*D
    probs=softmax(logits,axis=1);u=rng.random(n);y=np.minimum((u[:,None]>np.cumsum(probs,axis=1)).sum(1),k-1)
    rw=np.zeros_like(G);pm=np.zeros_like(G)
    for _ in range(20):
        new=bridge[rng.permutation(n)];assert np.array_equal(np.sort(new),np.sort(bridge));rw+=np.log(B[new])/20
        p=np.argsort(rng.random(G.shape),axis=1);perm=np.take_along_axis(G,p,1);assert np.array_equal(np.sort(perm,axis=1),np.sort(G,axis=1));pm+=perm/20
    return E,D,G,rw,pm,y,probs

def hits(s,y):return s.argmax(1)==y

def select(val):
    E,D,G,_,_,y,_=val
    a=min(GRID,key=lambda w:(-hits(E+w*D,y).mean(),w));b=E+a*D
    g=min(GRID,key=lambda w:(-hits(b+w*G,y).mean(),w));naive=min(GRID,key=lambda w:(-hits(E+w*G,y).mean(),w))
    return a,g,naive

def inference(rng,d,reps):
    # Exact iid query-bootstrap distribution conditional on observed joint difference patterns.
    values,counts=np.unique(d,axis=0,return_counts=True);n=len(d);delta=d.mean(0);sample=rng.multinomial(n,counts/n,size=reps)@values/n
    lo,hi=np.quantile(sample,[.025,.975],axis=0);p=(1+(np.abs(sample-delta)>=np.abs(delta)-1e-14).sum(0))/(reps+1);order=np.argsort(p[:3],kind='stable');h=np.empty(3);h[order]=np.minimum(1,np.maximum.accumulate((3-np.arange(3))*p[order]));return delta,lo,hi,p,h

def run(reps=200,bootstrap=1000):
    rows=[]
    for sc in SCENARIOS:
        for rep in range(reps):
            rng=np.random.default_rng(20261212+100000*SCENARIOS.index(sc)+rep);val=generate(rng,sc,512);a,g,ng=select(val)
            domains=('iid','shift') if sc in ('S-E','S-F') else ('iid',)
            for domain in domains:
                E,D,G,R,P,y,prob=generate(rng,sc,1024,domain=='shift');base=E+a*D;pred=[base+g*G,base,base+g*R,base+g*P,E+ng*G,E,base+G];ix=np.arange(len(y));hp=np.stack([hits(p,y) for p in pred]).astype(np.int8);op=np.stack([prob[ix,p.argmax(1)] for p in pred]);pairs=((0,1),(0,2),(0,3),(4,5),(6,1));d=np.stack([hp[i]-hp[j] for i,j in pairs],1);truth=np.array([(op[i]-op[j]).mean() for i,j in pairs]);delta,lo,hi,p,h=inference(rng,d,bootstrap)
                # Structural specificity + positive incremental utility, all three tests in Holm family.
                csuf=bool(np.all(lo[:3]>0)&np.all(h<.05));naive=bool(lo[3]>0);target=(sc in ('S-B','S-D','S-E','S-F') and domain=='iid')
                row=dict(scenario=sc,domain=domain,rep=rep,alpha=a,gamma=g,naive_gamma=ng,ground_truth_positive=target,csuf_claim=csuf,naive_claim=naive,csuf_correct=csuf==target,naive_correct=naive==target,probe_top1_change=float(np.mean(pred[6].argmax(1)!=base.argmax(1))),graph_harm_detected=bool(hi[0]<0),probe_harm_detected=bool(hi[4]<0),flat_equal=True)
                for j,name in enumerate(('residual','rewire','perm','naive','probe')):
                    row.update({name+'_delta':delta[j],name+'_lo':lo[j],name+'_hi':hi[j],name+'_oracle_conditional':truth[j],name+'_covered':bool(lo[j]<=truth[j]<=hi[j]),name+'_p':p[j]})
                    if j<3:row[name+'_holm']=h[j]
                rows.append(row)
    df=pd.DataFrame(rows);out=[]
    for (sc,dom),d in df.groupby(['scenario','domain'],sort=True):
        n=len(d);r=dict(scenario=sc,domain=dom,reps=n,ground_truth_positive=bool(d.ground_truth_positive.iloc[0]),mean_residual_pp=100*d.residual_delta.mean(),mean_oracle_conditional_pp=100*d.residual_oracle_conditional.mean(),conditional_coverage=d.residual_covered.mean(),mean_probe_top1_change=d.probe_top1_change.mean(),harm_detection=d.graph_harm_detected.mean())
        for method in ('csuf','naive'):
            ph=d[method+'_claim'].mean();z=1.95996398454;center=(ph+z*z/(2*n))/(1+z*z/n);half=z*sqrt(ph*(1-ph)/n+z*z/(4*n*n))/(1+z*z/n);r.update({method+'_claim_rate':ph,method+'_claim_lo':max(0,center-half),method+'_claim_hi':min(1,center+half),method+'_accuracy':d[method+'_correct'].mean()})
        out.append(r)
    return df,pd.DataFrame(out)
