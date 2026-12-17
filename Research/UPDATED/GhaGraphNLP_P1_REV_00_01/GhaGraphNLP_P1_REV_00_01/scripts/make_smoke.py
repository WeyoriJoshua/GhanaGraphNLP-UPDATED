"""Generate invented fixtures; never mix with research inputs."""
from pathlib import Path
from core import *
ROOT=Path(__file__).resolve().parents[1]
for scenario in ('clean','contaminated'):
    base=ROOT/'examples'/scenario;base.mkdir(parents=True,exist_ok=True);rows=[]
    # Artificial tokens, not Ghanaian translations.
    for l in LANGS:
        for p,terms in [('train',('cobalt','quartz')),('validation',('velvet','saffron')),('candidate_test',('ember','fjord'))]:
            for i,t in enumerate(terms):rows.append(dict(pair_id=f'{l}_{p}_{i}',language=l,english=t,local=l+'_'+t,partition=p,global_group_id=t))
    if scenario=='contaminated':rows[2]['english']='cobalt';rows[2]['global_group_id']='cobalt'
    write_csv(base/'pairs.csv',rows,list(rows[0]));dump(base/'config.json',{'synthetic':True,'sources':[{'path':f'examples/{scenario}/pairs.csv'}],'columns':{'pair_id':'pair_id','language':'language','english':'english','local':'local','partition':'partition','group_id':'global_group_id'},'char_threshold':.9,'min_chars':20,'historical':{}})
