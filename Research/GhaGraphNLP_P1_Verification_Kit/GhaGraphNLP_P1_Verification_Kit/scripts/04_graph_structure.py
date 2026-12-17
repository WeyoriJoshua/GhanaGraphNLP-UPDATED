"""Audits exported directed graph edges and computes weak-component and degree stats.
CSV edge list: source,target,relation,weight (weight optional).
No reimplementation of unknown graph scoring choices is claimed.
"""
import argparse,json
from pathlib import Path
import pandas as pd
import networkx as nx

def main():
    p=argparse.ArgumentParser();p.add_argument('--edges',required=True);p.add_argument('--out',default='outputs/graph_structure.json');p.add_argument('--language-node-prefix',default='language:');a=p.parse_args()
    df=pd.read_csv(a.edges,keep_default_na=False)
    if not {'source','target','relation'}.issubset(df):raise ValueError('Expected source,target,relation[,weight]')
    if df.duplicated(['source','target','relation']).any():raise ValueError('Duplicate typed edges')
    g=nx.DiGraph();g.add_edges_from(df[['source','target']].itertuples(index=False,name=None))
    n_hub=[x for x in g if str(x).startswith(a.language_node_prefix)]
    def stats(h):return {'nodes':h.number_of_nodes(),'edges':h.number_of_edges(),'weak_components':nx.number_weakly_connected_components(h),
                          'mean_total_degree':(2*h.number_of_edges()/h.number_of_nodes() if h.number_of_nodes() else 0)}
    g0=g.copy();g0.remove_nodes_from(n_hub)
    output={'typed_directed_edges':len(df),'relation_counts':df.relation.value_counts().to_dict(),
       'with_hubs':stats(g),'without_hubs':stats(g0),'identified_hubs':len(n_hub),
       'CAUTION':'DiGraph collapses parallel relations sharing endpoints; check whether graph has parallel typed edges and provide exact node IDs and prefixes.'}
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(output,indent=2),encoding='utf8');print(json.dumps(output,indent=2))
if __name__=='__main__':main()
