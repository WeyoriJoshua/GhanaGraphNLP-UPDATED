"""Optional offline frozen semantic screen. Install requirements-semantic separately."""
import argparse
from pathlib import Path
from core import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--inventory',required=True);p.add_argument('--model-dir',required=True);p.add_argument('--revision',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');p.add_argument('--batch-size',type=int,default=16);a=p.parse_args()
    from sentence_transformers import SentenceTransformer
    modelpath=Path(a.model_dir);assert modelpath.is_dir(),'Provide a local pinned checkpoint directory';model=SentenceTransformer(str(modelpath),device=a.device,local_files_only=True,trust_remote_code=False);model.max_seq_length=512
    rows=read_csv(a.inventory); E=model.encode(['query: '+r['text'] for r in rows],batch_size=a.batch_size,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True);out=Path(a.output);out.mkdir(parents=True,exist_ok=True);file=out/'semantic_embeddings.npz';np.savez_compressed(file,text_ids=np.array([r['text_id'] for r in rows]),embeddings=E);dump(out/'semantic_manifest.json',{'embedding_sha256':sha(file),'inventory_sha256':sha(a.inventory),'model_revision':a.revision,'model_directory':str(modelpath.resolve()),'checkpoint_file_hashes':{str(x.relative_to(modelpath)):sha(x) for x in modelpath.rglob('*') if x.is_file()},'prefix':'query: ','max_seq_length':512,'note':'Revision label supplied by operator; verify against upstream snapshot. Semantic similarity is a screening heuristic.'})
if __name__=='__main__':main()
