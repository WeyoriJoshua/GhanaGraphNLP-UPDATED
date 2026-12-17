from pathlib import Path
import datetime,uuid,json
from resource_monitor import Recorder
from build_graphs import build
from split_audit import sha,readcsv

def run(root):
 root=Path(root).resolve();session=root/'artifacts/graph_resources'/('P1_02_profile_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]);session.mkdir(parents=True,exist_ok=False)
 rec=Recorder(session)
 try:graph_dir,report=rec.call('graph_construction_and_csv_export',lambda:build(root,root/'inputs/split'),count=len(readcsv(root/'inputs/split/train.csv')),unit='training_pairs')
 finally:rec.finish()
 result={'graph_output_directory':str(graph_dir),'input_split_gate_sha256':sha(root/'inputs/split/gate.json'),'graph_report_sha256':sha(graph_dir/'graph_report.json'),'phase_scope':'checksum validation plus graph construction plus output serialization; original implementation includes all three','repeat_policy':'single fresh construction; no latency percentile claimed','graph_artifact_bytes':sum(p.stat().st_size for p in graph_dir.iterdir() if p.is_file()),'model_training_performed':False}
 (session/'graph_resource_report.json').write_text(json.dumps(result,indent=2));return session,result
