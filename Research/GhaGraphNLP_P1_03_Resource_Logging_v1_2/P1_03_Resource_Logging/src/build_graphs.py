"""Exploratory typed graph from training partition only. No model training."""
from pathlib import Path
import json,collections,datetime,uuid
from split_audit import sha,uid,key,readcsv,writecsv

def build(root,split_dir):
 root=Path(root).resolve();d=Path(split_dir).resolve();g=json.loads((d/'gate.json').read_text())
 if g.get('split_structure_status')!='PASS':raise ValueError('Split structure did not pass')
 for name,h in g['artifact_sha256'].items():
  p=(d/name).resolve()
  if p.parent!=d or not p.is_file() or sha(p)!=h:raise ValueError('Split artifact checksum failure: '+name)
 rows=readcsv(d/'split_manifest.csv');train=[r for r in rows if r['partition']=='train'];held=[r for r in rows if r['partition']!='train']
 nodes={};edges={};membership=[]
 def node(kind,lang,text):
  n=uid(kind,lang,text);nodes.setdefault(n,{'node_id':n,'type':kind,'language':lang,'value':text});return n
 def edge(a,b,rel,weight=1):
  k=(a,b,rel);edges[k]=max(weight,edges.get(k,0))
 seen_sentences=set()
 for r in train:
  a=node('sentence','en',r['english']);b=node('sentence',r['language'],r['target']);edge(a,b,'translation')
  membership.append({'pair_id':r['pair_id'],'english_node_id':a,'local_node_id':b})
  for n,lang,text in [(a,'en',r['english']),(b,r['language'],r['target'])]:
   if n in seen_sentences:continue
   seen_sentences.add(n);ln=node('language',lang,lang);edge(n,ln,'belongs_to')
   # Explicit surface tokens; punctuation/diacritics retained, not a morphology model.
   for token,count in collections.Counter(text.split()).items():
    t=node('surface_token',lang,token);edge(n,t,'contains_surface_token',count)
 # Held-out sentence nodes may not participate. Shared surface tokens are allowed.
 for r in held:
  for lang,text in [('en',r['english']),(r['language'],r['target'])]:
   if uid('sentence',lang,text) in nodes:raise ValueError('Held-out sentence leaked into graph')
 if len(membership)!=len(train) or sum(rel=='translation' for _,_,rel in edges)!=len(train):raise ValueError('Training translation coverage mismatch')
 if any(a not in nodes or b not in nodes for a,b,_ in edges):raise ValueError('Dangling graph edge')
 out=root/'artifacts/graphs'/('P1_02_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True,exist_ok=False)
 writecsv(out/'train_nodes.csv',sorted(nodes.values(),key=lambda r:r['node_id']),['node_id','type','language','value'])
 edge_rows=[{'source':a,'target':b,'relation':rel,'weight':w} for (a,b,rel),w in sorted(edges.items())]
 writecsv(out/'train_edges.csv',edge_rows,['source','target','relation','weight']);writecsv(out/'translation_membership.csv',sorted(membership,key=lambda r:r['pair_id']),['pair_id','english_node_id','local_node_id'])
 report={'protocol':'P1_02_v0.1','purpose':'exploratory_training_partition_graph_construction','input_split_gate_sha256':sha(d/'gate.json'),'input_split_manifest_sha256':sha(d/'split_manifest.csv'),'code_sha256':sha(Path(__file__)),'training_pairs':len(train),'nodes':len(nodes),'edges':len(edges),'node_types':dict(collections.Counter(n['type'] for n in nodes.values())),'relations':dict(collections.Counter(r['relation'] for r in edge_rows)),'heldout_sentence_nodes':0,'checks_status':'PASS','model_training_performed':False,'training_authorized':False,'scope':'No full-corpus graph is built. No validation/test translation edges are used. This is an exploratory graph, not a frozen benchmark or evidence of model effectiveness.','tokens':'Whitespace-delimited surface tokens, preserving punctuation/case; not linguistic word segmentation. No co-occurrence/PPMI relation yet.','edge_semantics':'Directed translation en->local, sentence->language belongs_to, sentence->surface_token contains with occurrence weight. No reverse edges implicit.'}
 (out/'graph_report.json').write_text(json.dumps(report,indent=2));(out/'gate.json').write_text(json.dumps({'graph_construction_status':'PASS','training_authorized':False,'artifact_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()}},indent=2))
 return out,report
