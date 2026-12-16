# %% [markdown]
# # GhaGraphNLP Paper Two V2 — Module 02
# **Parameter-matched text-only adapter versus one-hop inductive, sentence–word GraphSAGE-style encoder.**
#
# Uses frozen V3 splits and P2-V2-01 training graph. All lexical node prototypes are formed from training-sentence LaBSE representations only; training nodes use leave-one-out prototypes, preventing a train-only self-echo effect. Held-out sentences are encoded independently and receive neighbors only from frozen training vocabulary. Translation supervision never becomes a message-passing edge.
#
# **Scope:** This is a clean **new** experiment, not a reproduction of the original Phase 2 GNN numbers. It tests an inductive sentence–word GraphSAGE mean-aggregator against a roughly parameter-matched text-only MLP under the same pair supervision, objective, training budgets, seeds, and retrieval candidate pools. Subsequent modules must investigate full heterogeneous graphs and rewiring.
#
# Use the **same conda environment as Paper One**; install missing packages once with `%pip install pandas numpy scipy torch sentence-transformers`.

# %%
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from itertools import product
import gc, hashlib, json, os, platform, random, time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F
from sentence_transformers import SentenceTransformer
import sentence_transformers

# %% [markdown]
# ## A. Frozen configuration and source integrity
# All experiment decisions are explicit here; completed output folders are not overwritten. Incomplete training can resume from verified seed checkpoints. Any changed input fingerprint stops the run.

# %%
ROOT = Path(r"D:\My PhD\phd_graph_neural networks")
PROJECT = ROOT / "GhaGraphNLP_v2"
P2 = PROJECT / "Paper_Two_v2"
P1_RESULTS = PROJECT / "Paper_One_v2" / "results"
GRAPH = P2 / "results" / "p2v2_01_inductive_graph_contract_v1"
MANIFEST = PROJECT / "data" / "corrected_global_splits_v3" / "global_split_manifest.csv"
OUT = P2 / "results" / "p2v2_02_matched_mlp_sage_v2_loo"
CHECKPOINT_DIR = OUT / "checkpoints"
CACHE_DIR = OUT / "fresh_labse_cache"

EXPECTED_MANIFEST_SHA256 = "e84f949dd5f103ca88cbd34a883bd6fe053434f8f10b363ab81c8ef053847b9f"
LABSE_REPO = "sentence-transformers/LaBSE"
LABSE_COMMIT = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
DIM = 768
OUT_DIM = 256
MLP_HIDDEN = 384
SEEDS = [42, 43, 44, 45, 46]
MAX_EPOCHS = 12
PATIENCE = 3
TRAIN_BATCH_SIZE = 128
ENCODE_BATCH_SIZE = 24
EVAL_BATCH_SIZE = 2048
SCORE_BATCH_SIZE = 64
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
TEMPERATURE = 0.07
DROPOUT = 0.1
LANGUAGES = ["ewe", "fante", "ga", "kusaal", "twi"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NODE_FILE = GRAPH / "P2V2_Training_Graph_Nodes.csv"
EDGE_FILE = GRAPH / "P2V2_Training_Graph_Edges.csv"
SUP_FILE = GRAPH / "P2V2_Train_Translation_Supervision.csv"
ATT_FILE = GRAPH / "P2V2_Heldout_Inference_Attachments_DO_NOT_TRAIN.csv"
CONTRACT_FILE = GRAPH / "P2V2_01_Graph_Contract_Report.json"
GRAPH_FILES = [NODE_FILE, EDGE_FILE, SUP_FILE, ATT_FILE, CONTRACT_FILE]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(payload, path):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False


for p in [MANIFEST] + GRAPH_FILES:
    require(p.is_file(), f"Required source is missing: {p}\nRun P2-V2-01 first.")

manifest_sha = sha256_file(MANIFEST)
require(manifest_sha == EXPECTED_MANIFEST_SHA256, "Frozen V3 manifest SHA256 changed")
contract = json_read(CONTRACT_FILE)
require(contract["manifest_sha256"] == manifest_sha, "Module 01 is not based on this V3 manifest")
require(contract["status"] == "TRAINING_ONLY_GRAPH_CONTRACT_VERIFIED_NEURAL_INFERENCE_PENDING",
        "Module 01 graph contract status is not the expected one")
require(contract["training_graph_uses_validation_data"] is False and contract["training_graph_uses_test_data"] is False,
        "Module 01 source audit indicates held-out graph involvement")

for filename, expected_hash in contract["source_sha256"].items():
    path = GRAPH / filename
    require(path.is_file() and sha256_file(path) == expected_hash,
            f"Module 01 graph source has changed: {filename}")

sources = {p.name: sha256_file(p) for p in [MANIFEST] + GRAPH_FILES}
protocol = {
    "module": "P2-V2-02", "protocol_version": "1.1_train_leave_one_out",
    "manifest_sha256": manifest_sha, "input_hashes": sources,
    "labse_repo": LABSE_REPO, "labse_commit": LABSE_COMMIT,
    "models": ["text_mlp", "inductive_word_sage"],
    "seeds": SEEDS, "epochs": MAX_EPOCHS, "patience": PATIENCE,
    "train_batch_size": TRAIN_BATCH_SIZE, "encode_batch_size": ENCODE_BATCH_SIZE,
    "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
    "temperature": TEMPERATURE, "dropout": DROPOUT,
    "model_dimensions": [DIM, MLP_HIDDEN, OUT_DIM],
    "word_features": "train_only_word_prototypes_leave_one_out_for_train_nodes",
    "train_node_self_excluded_from_neighbor_prototypes": True,
    "graph_aggregation": "one_hop_mean_training_word_prototypes_leave_one_out",
    "loss": "symmetric_multi_positive_info_nce_same_english_pivot",
    "selection": "best_validation_macro_recall_at_1_then_earliest_epoch",
    "candidate_scope": "same_language_and_evaluation_partition",
    "tie_handling": "scipy_rankdata_average", "device": DEVICE,
    "torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__,
    "numpy": np.__version__, "pandas": pd.__version__
}
protocol_signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode("utf-8")).hexdigest()
if OUT.exists():
    require(not (OUT / "P2V2_02_Final_Report.json").exists(),
            "This result folder is frozen. Change OUT to a new version for a new experiment.")
    previous_config = OUT / "P2V2_02_Protocol.json"
    require(previous_config.is_file() and json_read(previous_config)["protocol_signature"] == protocol_signature,
            "Existing output folder belongs to a different protocol. Change OUT version.")
else:
    OUT.mkdir(parents=True)
    json_write({**protocol, "protocol_signature": protocol_signature}, OUT / "P2V2_02_Protocol.json")
CHECKPOINT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)
print("Inputs verified. Graph:", GRAPH)
print("Output:", OUT, "| Compute:", DEVICE)

# %% [markdown]
# ## B. Frozen graph, held-out attachment and split checks
# The graph has only training sentence and word nodes. Held-out nodes never enter training topology. We reconstruct held-out query identities using the same pivot grouping and candidate definitions used in Paper One.

# %%
manifest = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False)
nodes = pd.read_csv(NODE_FILE, dtype=str, keep_default_na=False)
edges = pd.read_csv(EDGE_FILE, dtype=str, keep_default_na=False)
supervision = pd.read_csv(SUP_FILE, dtype=str, keep_default_na=False)
attachments = pd.read_csv(ATT_FILE, dtype=str, keep_default_na=False)

require(len(manifest) == 22882, "Unexpected V3 record count")
require(manifest.record_id.is_unique, "Duplicate record IDs")
require(manifest.split.value_counts().to_dict() == {"train": 18305, "validation": 2289, "test": 2288},
        "V3 split counts differ")
require(manifest.groupby("english_pivot_key").split.nunique().max() == 1,
        "English pivot crosses data splits")
require(set(manifest.language) == set(LANGUAGES), "Unexpected language inventory")
require(nodes.node_id.is_unique, "Duplicate graph node IDs")
require(nodes.source_partition.eq("train").all(), "Nontrain node detected")
require(edges.source_partition.eq("train").all(), "Held-out graph edge detected")
require(edges.relation.eq("CONTAINS_WORD").all(), "Unexpected graph relation")
require(supervision.partition.eq("train").all(), "Held-out label in training supervision")
require(len(supervision) == len(manifest[manifest.split == "train"]) == 18305,
        "Training supervision count mismatch")
require(len(attachments) == 4577 and attachments.record_id.is_unique,
        "Held-out attachment count or uniqueness mismatch")
require(set(attachments.record_id) == set(manifest.loc[manifest.split != "train", "record_id"]),
        "Held-out attachments do not match manifest")

sent_nodes = nodes[nodes.node_type.isin(["sentence_english", "sentence_target"])].copy()
word_nodes = nodes[nodes.node_type.eq("word")].copy()
require(len(sent_nodes) > 0 and len(word_nodes) > 0, "Graph has no sentence or word nodes")
require(set(edges.sentence_node_id).issubset(set(sent_nodes.node_id)), "Edge source not training sentence")
require(set(edges.word_node_id).issubset(set(word_nodes.node_id)), "Edge target not train vocabulary")
require(not edges.duplicated(["sentence_node_id", "word_node_id"]).any(), "Duplicate graph edge")
require(set(supervision.english_sentence_node_id).issubset(set(sent_nodes.node_id)), "English label node missing")
require(set(supervision.target_sentence_node_id).issubset(set(sent_nodes.node_id)), "Target label node missing")

train_sentence_set = set(sent_nodes.node_id)
heldout_pivots = set(manifest.loc[manifest.split != "train", "english_pivot_key"])
require(not heldout_pivots.intersection(set(sent_nodes.english_pivot_key)),
        "Heldout English pivot found in training nodes")
require(not set(attachments.record_id).intersection(set(sent_nodes.record_id)),
        "Held-out target appeared in train graph")

# Do not trust the attachment CSV without checking the ids came from frozen word vocabulary.
word_ids = set(word_nodes.node_id)
for col in ["english_word_node_ids_json", "target_word_node_ids_json"]:
    parsed = attachments[col].map(json.loads)
    require(parsed.map(lambda ids: isinstance(ids, list) and set(ids).issubset(word_ids)).all(),
            f"Found nontraining word node in attachment column {col}")

# Fixed text representation for training graph English pivot nodes.
train_english_nodes = sent_nodes[sent_nodes.node_type.eq("sentence_english")].set_index("english_pivot_key")
train_target_nodes = sent_nodes[sent_nodes.node_type.eq("sentence_target")].set_index("record_id")
require(train_english_nodes.index.is_unique and train_target_nodes.index.is_unique,
        "Ambiguous training sentence lookup")

# Verify supervision aligned with manifest pairs.
train_pairs = manifest.loc[manifest.split == "train"].sort_values("record_id").reset_index(drop=True)
sup_by_id = supervision.set_index("record_id")
require(sup_by_id.index.is_unique and set(sup_by_id.index) == set(train_pairs.record_id),
        "Supervision labels do not match training records")
require((train_target_nodes.loc[train_pairs.record_id, "english_pivot_key"].to_numpy()
         == train_pairs.english_pivot_key.to_numpy()).all(),
        "Target node pivot mismatch")

print("Graph isolation: PASS | train sentences:", len(sent_nodes),
      "| training words:", len(word_nodes), "| edges:", len(edges))

# %% [markdown]
# ## C. Fresh pinned LaBSE encoding
# A single new LaBSE cache is shared by both experimental branches. The cache contains sentence text embeddings only; trained model weights or old Module 05 embeddings are never reused.

# %%
heldout_frame = manifest.loc[manifest.split.isin(["validation", "test"])].copy()
all_texts = sorted(set(sent_nodes.text.tolist()
                       + heldout_frame.english.tolist()
                       + heldout_frame.target.tolist()))
require(all_texts and all(isinstance(t, str) and len(t) > 0 for t in all_texts),
        "Invalid sentence embedding input")
texts_digest = hashlib.sha256(json.dumps(all_texts, ensure_ascii=False).encode("utf-8")).hexdigest()
texts_path = CACHE_DIR / "texts.json"
vecs_path = CACHE_DIR / "labse_vectors.npy"
cache_meta_path = CACHE_DIR / "cache_manifest.json"

if cache_meta_path.exists():
    meta = json_read(cache_meta_path)
    require(meta["protocol_signature"] == protocol_signature and meta["texts_sha256"] == texts_digest,
            "Stale or incompatible LaBSE cache")
    require(texts_path.is_file() and vecs_path.is_file(), "Incomplete LaBSE cache")
    require(sha256_file(texts_path) == meta["texts_file_sha256"] and
            sha256_file(vecs_path) == meta["vectors_file_sha256"], "Corrupt LaBSE cache")
    vecs = np.load(vecs_path, allow_pickle=False)
    require(vecs.shape == (len(all_texts), DIM), "Cached embedding dimensions wrong")
    print("Reused verified, newly created P2-V2-02 LaBSE cache")
else:
    print("Computing fresh pinned LaBSE vectors for", len(all_texts), "unique sentence texts")
    st = SentenceTransformer(LABSE_REPO, revision=LABSE_COMMIT, device=DEVICE, trust_remote_code=False)
    require(int(st.get_sentence_embedding_dimension()) == DIM, "LaBSE dimension mismatch")
    require(getattr(st, "default_prompt_name", None) is None, "Unexpected LaBSE prompt")
    st.eval()
    vecs = st.encode(all_texts, batch_size=ENCODE_BATCH_SIZE, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=True)
    vecs = np.asarray(vecs, dtype=np.float32)
    require(vecs.shape == (len(all_texts), DIM) and np.isfinite(vecs).all(),
            "Invalid LaBSE embeddings")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    texts_path.write_text(json.dumps(all_texts, ensure_ascii=False), encoding="utf-8")
    np.save(vecs_path, vecs, allow_pickle=False)
    json_write({
        "protocol_signature": protocol_signature, "texts_sha256": texts_digest,
        "texts_file_sha256": sha256_file(texts_path), "vectors_file_sha256": sha256_file(vecs_path),
        "repository": LABSE_REPO, "requested_revision": LABSE_COMMIT,
        "n_unique_texts": len(all_texts), "dimension": DIM,
        "source": "FRESH_LABSE_SENTENCE_ENCODER_NOT_MODULE05_CACHE"
    }, cache_meta_path)
    del st
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

text_lookup = {text: i for i, text in enumerate(all_texts)}

def text_vector(text):
    return vecs[text_lookup[text]]

# %% [markdown]
# ## D. Training-only lexical message aggregation
# Pool frozen training-sentence LaBSE embeddings into training word prototypes. Exclude each training sentence from its OWN word-neighbor aggregates (leave-one-out). At inference, an unseen sentence uses the full frozen training-word prototypes and only its own tokens. This is a one-hop, bipartite GraphSAGE mean-aggregator. It is not a two-layer full heterogeneous GNN.

# %%
train_sentence_ids = sent_nodes.node_id.tolist()
word_node_ids = word_nodes.node_id.tolist()
sent_index = {v: i for i, v in enumerate(train_sentence_ids)}
word_index = {v: i for i, v in enumerate(word_node_ids)}
node_base = np.stack([text_vector(t) for t in sent_nodes.text], axis=0).astype(np.float32)

# All word features are computed from TRAINING sentence embeddings only.
# The held-out sentence sees the full, frozen training-word prototype.
word_sum = np.zeros((len(word_nodes), DIM), dtype=np.float32)
word_degree = np.zeros(len(word_nodes), dtype=np.int64)
w_idx = np.array([word_index[w] for w in edges.word_node_id], dtype=np.int64)
s_idx = np.array([sent_index[s] for s in edges.sentence_node_id], dtype=np.int64)
np.add.at(word_sum, w_idx, node_base[s_idx])
np.add.at(word_degree, w_idx, 1)
require((word_degree >= 2).all(),
        "Word with fewer than two training sentence neighbors; raise minimum DF or define a fallback")

full_proto = word_sum / word_degree[:, None]
full_proto /= np.maximum(np.linalg.norm(full_proto, axis=1, keepdims=True), 1e-12)

# CRITICAL REVIEWER CONTROL: training and inductive inference must see
# the same causal information. A training sentence cannot be one of the
# observations used to produce its OWN neighbor feature. For sentence s,
# each neighbor word's context is the training-word mean EXCLUDING s.
# This also guards against a training-only self-echo advantage.
train_context = np.zeros((len(sent_nodes), DIM), dtype=np.float32)
order_edges = np.argsort(s_idx, kind="stable")
sorted_s_idx = s_idx[order_edges]
sorted_w_idx = w_idx[order_edges]
starts = np.searchsorted(sorted_s_idx, np.arange(len(sent_nodes) + 1))

for si in range(len(sent_nodes)):
    neighboring_words = sorted_w_idx[starts[si]:starts[si+1]]
    if len(neighboring_words) == 0:
        continue
    remaining_count = word_degree[neighboring_words] - 1
    valid = remaining_count > 0
    if not np.any(valid):
        continue
    remaining_words = neighboring_words[valid]
    other_sentence_means = (
        word_sum[remaining_words] - node_base[si][None, :]
    ) / remaining_count[valid, None]
    other_sentence_means /= np.maximum(
        np.linalg.norm(other_sentence_means, axis=1, keepdims=True),
        1e-12
    )
    train_context[si] = other_sentence_means.mean(axis=0)

require(np.isfinite(train_context).all(), "Nonfinite leave-one-out context")
require((np.linalg.norm(train_context, axis=1) > 0).all(),
        "A training sentence has no leave-one-out graph context")

# One-hop message-passing CONTROLS, not learned word-node embeddings.
node_feature = {v: (node_base[i], train_context[i])
                for i, v in enumerate(train_sentence_ids)}

# A held-out sentence never changes or enters these word prototypes.
def context_for_word_ids(ids):
    if not ids:
        return np.zeros(DIM, dtype=np.float32)
    return full_proto[[word_index[i] for i in ids]].mean(axis=0, dtype=np.float32)

# Sanity test: a training word used by precisely two sentence nodes
# must have the other sentence's vector as its leave-one-out mean.
for wi in np.flatnonzero(word_degree == 2)[:10]:
    neighbors = s_idx[w_idx == wi]
    require(len(neighbors) == 2 and neighbors[0] != neighbors[1],
            "Two-document leave-one-out unit test: invalid neighbors")
    test_other = word_sum[wi] - node_base[neighbors[0]]
    test_other /= max(float(np.linalg.norm(test_other)), 1e-12)
    expected_other = node_base[neighbors[1]].copy()
    expected_other /= max(float(np.linalg.norm(expected_other)), 1e-12)
    require(np.allclose(test_other, expected_other, atol=3e-5),
            "Leave-one-out word feature unit test failed")

print("Training word prototypes: leave-one-out per training sentence (PASS)")

att_by_record = attachments.set_index("record_id")
heldout_features = {}
for split in ["validation", "test"]:
    frame = manifest.loc[manifest.split.eq(split)].sort_values("record_id").reset_index(drop=True)
    en_first = frame.drop_duplicates("english_pivot_key").sort_values("english_pivot_key")
    en_features, target_features = {}, {}
    for r in en_first.itertuples(index=False):
        a = att_by_record.loc[r.record_id]
        en_features[r.english_pivot_key] = (
            text_vector(r.english), context_for_word_ids(json.loads(a["english_word_node_ids_json"]))
        )
    for r in frame.itertuples(index=False):
        a = att_by_record.loc[r.record_id]
        target_features[r.record_id] = (
            text_vector(r.target), context_for_word_ids(json.loads(a["target_word_node_ids_json"]))
        )
    heldout_features[split] = {"en": en_features, "target": target_features}

# Verify direct CSV graph neighbor assignment equals a fresh lexical computation.
import re, unicodedata
TOKEN_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+(?:[.,]\d+)?", flags=re.UNICODE)
def lexical_tokens(text):
    text = unicodedata.normalize("NFC", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cc", "Cf") or ch in "\t\n")
    return set(TOKEN_PATTERN.findall(" ".join(text.casefold().split())))
word_by_language_token = {(r.language, r.text): r.node_id for r in word_nodes.itertuples(index=False)}
for rec in heldout_frame.itertuples(index=False):
    a = att_by_record.loc[rec.record_id]
    for text, lang, column in [
        (rec.english, "en", "english_word_node_ids_json"),
        (rec.target, rec.language, "target_word_node_ids_json")
    ]:
        computed = {word_by_language_token[(lang, t)] for t in lexical_tokens(text)
                    if (lang, t) in word_by_language_token}
        recorded = set(json.loads(a[column]))
        require(computed == recorded, f"Held-out attachment mismatch: {rec.record_id}/{lang}")

print("Frozen training-word prototype construction: PASS")
print("All held-out lexical attachments independently verified: PASS")

# %% [markdown]
# ## E. Matched model architecture and multi-positive objective
# The MLP receives LaBSE text features only. The GraphSAGE-style encoder receives the same LaBSE feature plus a frozen mean-aggregated training-word neighbor vector. Their trainable parameter counts should be within 1%; both train with identical pair minibatches, temperature, epochs, learning rate, weight decay and selection criterion.

# %%
class TextOnlyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(DIM, MLP_HIDDEN)
        self.fc2 = nn.Linear(MLP_HIDDEN, OUT_DIM)
        self.norm = nn.LayerNorm(OUT_DIM)
    def forward(self, base, neighbor):
        x = F.dropout(base, p=DROPOUT, training=self.training)
        h = F.gelu(self.fc1(x))
        h = F.dropout(h, p=DROPOUT, training=self.training)
        return F.normalize(self.norm(self.fc2(h)), p=2, dim=-1)


class InductiveWordGraphSAGE(nn.Module):
    """One-hop bipartite mean-GraphSAGE: h=LN(W_self*x + W_word*mean_word_neighbors)."""
    def __init__(self):
        super().__init__()
        self.self_fc = nn.Linear(DIM, OUT_DIM)
        self.neighbor_fc = nn.Linear(DIM, OUT_DIM)
        self.norm = nn.LayerNorm(OUT_DIM)
    def forward(self, base, neighbor):
        x = F.dropout(base, p=DROPOUT, training=self.training)
        n = F.dropout(neighbor, p=DROPOUT, training=self.training)
        return F.normalize(self.norm(self.self_fc(x) + self.neighbor_fc(n)), p=2, dim=-1)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

MODEL_CLASSES = {"text_mlp": TextOnlyMLP, "inductive_word_sage": InductiveWordGraphSAGE}
param_counts = {name: parameter_count(cls()) for name, cls in MODEL_CLASSES.items()}
match_gap = abs(param_counts["text_mlp"] - param_counts["inductive_word_sage"])
match_fraction = match_gap / max(param_counts.values())
require(match_fraction < .01, f"Not parameter-matched: {param_counts}")
print("Trainable parameters:", param_counts, "| relative gap:", f"{100*match_fraction:.3f}%")

# Same English pivot may occur in multiple training examples.
# Multi-positive symmetric InfoNCE avoids treating those equivalents as negatives.
def symmetric_multi_positive_loss(z_en, z_tgt, pivots, temperature=TEMPERATURE):
    scores = (z_tgt @ z_en.T) / temperature
    mask = pivots[:, None].eq(pivots[None, :])
    require(bool(mask.diagonal().all()), "Missing batch-positive diagonal")
    masked = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    target_to_en = torch.logsumexp(scores, dim=1) - torch.logsumexp(masked, dim=1)
    en_to_target = torch.logsumexp(scores, dim=0) - torch.logsumexp(masked, dim=0)
    return 0.5*(target_to_en.mean() + en_to_target.mean())

# Positive mask unit test.
x = torch.eye(3, dtype=torch.float32)
piv = torch.tensor([1, 1, 2])
require(torch.isfinite(symmetric_multi_positive_loss(x, x, piv)), "Multi-positive loss not finite")

# %% [markdown]
# ## F. One common, leakage-safe retrieval protocol
# Both methods use the same validation and test query/candidate sets and the same multi-positive gold labels. Best epochs are selected only on validation macro Recall@1. Test rankings are computed **after** selection, once per model/seed.

# %%

def make_retrieval_task(split, lang, direction):
    sub = (manifest.loc[(manifest.split == split) & (manifest.language == lang)]
           .sort_values("record_id").reset_index(drop=True))
    unique_en = sub.drop_duplicates("english_pivot_key").sort_values("english_pivot_key").reset_index(drop=True)
    if direction == "target_to_english":
        query_ids = sub.record_id.tolist()
        candidate_ids = unique_en.english_pivot_key.tolist()
        pos_index = {s: i for i, s in enumerate(candidate_ids)}
        positives = [[pos_index[s]] for s in sub.english_pivot_key]
        qkind, ckind = "target", "en"
    elif direction == "english_to_target":
        query_ids = unique_en.english_pivot_key.tolist()
        candidate_ids = sub.record_id.tolist()
        by_pivot = defaultdict(list)
        for i, s in enumerate(sub.english_pivot_key): by_pivot[s].append(i)
        positives = [by_pivot[s] for s in query_ids]
        qkind, ckind = "en", "target"
    else:
        raise ValueError(direction)
    return {"split": split, "language": lang, "direction": direction,
            "query_ids": query_ids, "candidate_ids": candidate_ids,
            "positives": positives, "query_kind": qkind, "candidate_kind": ckind}

TASKS = [make_retrieval_task(s, l, d) for s, l, d in product(
    ["validation", "test"], LANGUAGES, ["target_to_english", "english_to_target"])]
require(len(TASKS) == 20, "Expected 20 language/direction/split evaluation tasks")
require(sum(len(t["query_ids"]) for t in TASKS if t["split"] == "test") == 4575,
        "Test query count does not match Paper One V3")

# Training tensors built from the pair-supervision CSV, NOT graph translation edges.
train_sup = sup_by_id.loc[train_pairs.record_id]
train_en_ids = train_sup.english_sentence_node_id.tolist()
train_tgt_ids = train_sup.target_sentence_node_id.tolist()
train_pivots = train_pairs.english_pivot_key.tolist()
train_pivot_idx = pd.factorize(train_pivots, sort=True)[0].astype(np.int64)
train_en_base = torch.from_numpy(np.stack([node_feature[k][0] for k in train_en_ids]))
train_en_ctx = torch.from_numpy(np.stack([node_feature[k][1] for k in train_en_ids]))
train_tgt_base = torch.from_numpy(np.stack([node_feature[k][0] for k in train_tgt_ids]))
train_tgt_ctx = torch.from_numpy(np.stack([node_feature[k][1] for k in train_tgt_ids]))


def embed_features(model, keys, features):
    bases = np.stack([features[k][0] for k in keys]).astype(np.float32)
    ctxs = np.stack([features[k][1] for k in keys]).astype(np.float32)
    if model is None:  # frozen LaBSE
        return bases
    z = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(keys), EVAL_BATCH_SIZE):
            base = torch.from_numpy(bases[i:i+EVAL_BATCH_SIZE]).to(DEVICE)
            neigh = torch.from_numpy(ctxs[i:i+EVAL_BATCH_SIZE]).to(DEVICE)
            z.append(model(base, neigh).cpu().numpy())
    return np.concatenate(z, axis=0)


def evaluate_retrieval(model, split, variant, seed):
    # Reuse encoded vectors for repeated queries/candidates within this split.
    features = heldout_features[split]
    rep = {
        "en": {k: vec for k, vec in zip(features["en"],
             embed_features(model, list(features["en"]), features["en"]))},
        "target": {k: vec for k, vec in zip(features["target"],
             embed_features(model, list(features["target"]), features["target"]))}
    }
    rows = []
    for task in TASKS:
        if task["split"] != split: continue
        q_matrix = np.stack([rep[task["query_kind"]][k] for k in task["query_ids"]])
        c_matrix = np.stack([rep[task["candidate_kind"]][k] for k in task["candidate_ids"]])
        for offset in range(0, len(q_matrix), SCORE_BATCH_SIZE):
            scores = q_matrix[offset:offset+SCORE_BATCH_SIZE] @ c_matrix.T
            for j, values in enumerate(scores):
                i = offset+j
                ranks = rankdata(-values, method="average")
                r = float(np.min(ranks[task["positives"][i]]))
                rows.append({
                    "evaluation_split": split, "language": task["language"],
                    "direction": task["direction"], "variant": variant, "seed": int(seed),
                    "query_id": task["query_ids"][i], "rank": r,
                    "r_at_1": float(r <= 1), "r_at_5": float(r <= 5),
                    "r_at_10": float(r <= 10), "mrr": 1.0/r,
                    "num_candidates": len(c_matrix), "num_positives": len(task["positives"][i])
                })
    result = pd.DataFrame(rows)
    expected = 4575 if split == "test" else sum(len(t["query_ids"]) for t in TASKS if t["split"] == split)
    require(len(result) == expected, f"{split}: evaluation count mismatch {len(result)} != {expected}")
    return result


def macro_metrics(result):
    setting = result.groupby(["language", "direction"])[["r_at_1", "r_at_5", "r_at_10", "mrr"]].mean()
    require(len(setting) == 10, "Incomplete macro language-direction settings")
    return setting.mean().to_dict()

# %% [markdown]
# ## G. Fresh model training and checkpointing
# The same training batches are generated for both branches at each seed. The selected epoch is the best validation macro Recall@1; test labels are never used in training or model selection.

# %%
def checkpoint_files(name, seed):
    root = CHECKPOINT_DIR / f"{name}__seed_{seed}"
    return root.with_suffix(".pt"), root.with_suffix(".json")


def load_checkpoint(name, seed):
    weights, meta = checkpoint_files(name, seed)
    if not weights.exists() and not meta.exists():
        return None
    require(weights.is_file() and meta.is_file(), "Incomplete training checkpoint")
    info = json_read(meta)
    require(info["protocol_signature"] == protocol_signature and
            info["model_name"] == name and info["seed"] == seed and
            sha256_file(weights) == info["checkpoint_sha256"],
            f"Incompatible/corrupt checkpoint: {weights}")
    return info


def fit_one(name, seed):
    info = load_checkpoint(name, seed)
    if info is not None:
        print("Verified prior model checkpoint:", name, seed)
        return info
    set_seed(seed)
    model = MODEL_CLASSES[name]().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    n = len(train_pairs)
    best_score, best_epoch, wait = -float("inf"), None, 0
    history = []
    initial_clock = time.perf_counter()
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    state = None
    for epoch in range(1, MAX_EPOCHS+1):
        model.train()
        order = np.random.default_rng(seed*1000 + epoch).permutation(n)
        epoch_losses = []
        for offset in range(0, n, TRAIN_BATCH_SIZE):
            idx = order[offset:offset+TRAIN_BATCH_SIZE]
            en_b = train_en_base[idx].to(DEVICE)
            en_c = train_en_ctx[idx].to(DEVICE)
            tg_b = train_tgt_base[idx].to(DEVICE)
            tg_c = train_tgt_ctx[idx].to(DEVICE)
            pivots = torch.from_numpy(train_pivot_idx[idx]).to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            z_en = model(en_b, en_c)
            z_tgt = model(tg_b, tg_c)
            loss = symmetric_multi_positive_loss(z_en, z_tgt, pivots)
            require(bool(torch.isfinite(loss)), f"Nonfinite training loss: {name}/{seed}/{epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        val_rows = evaluate_retrieval(model, "validation", name, seed)
        val = macro_metrics(val_rows)
        score = float(val["r_at_1"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(epoch_losses)),
                        "val_macro_r1": score, "val_macro_mrr": float(val["mrr"])})
        print(f"{name:20s} seed={seed} epoch={epoch:02d} loss={history[-1]['train_loss']:.4f} val_r1={score:.5f}")
        if score > best_score + 1e-10:
            best_score, best_epoch, wait = score, epoch, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= PATIENCE: break
    require(state is not None and best_epoch is not None, "No best model state")
    weights, meta = checkpoint_files(name, seed)
    torch.save(state, weights)
    info = {"model_name": name, "seed": seed, "best_epoch": best_epoch,
            "validation_macro_r1": best_score, "epochs_completed": len(history),
            "training_seconds": time.perf_counter()-initial_clock,
            "max_gpu_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
            "trainable_parameters": parameter_count(model), "protocol_signature": protocol_signature,
            "checkpoint_sha256": sha256_file(weights), "history": history}
    json_write(info, meta)
    del model, state
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    gc.collect()
    return info


# Frozen baseline is evaluated once. It is not a trainable control.
frozen_out = OUT / "Frozen_LaBSE_Query_Ranks.csv"
if frozen_out.exists():
    frozen = pd.read_csv(frozen_out, dtype={"query_id": str})
    require(len(frozen) == sum(len(t["query_ids"]) for t in TASKS), "Frozen baseline incomplete")
else:
    frozen = pd.concat([evaluate_retrieval(None, split, "frozen_labse", -1)
                        for split in ["validation", "test"]], ignore_index=True)
    frozen.to_csv(frozen_out, index=False)

# Paper One benchmark cross-check. Stops if the supposedly common evaluation protocol diverges materially.
ref = P1_RESULTS / "module_17_authoritative_rebuild_v1" / "Final_Seven_Model_Test_Benchmark.csv"
if ref.is_file():
    historic = pd.read_csv(ref)
    row = historic.loc[historic.variant.eq("labse")]
    require(len(row) == 1, "Paper One reference LaBSE row missing")
    present = macro_metrics(frozen.loc[frozen.evaluation_split.eq("test")])
    discrepancy = abs(float(row.iloc[0].r_at_1) - present["r_at_1"])
    json_write({"Paper1_LaBSE_R1": float(row.iloc[0].r_at_1),
                "P2_fresh_LaBSE_R1": present["r_at_1"], "absolute_difference": discrepancy,
                "classification": "PASS" if discrepancy <= 0.01 else "FAIL_PROTOCOL_MISMATCH"},
               OUT / "Paper1_Frozen_Baseline_Crosscheck.json")
    require(discrepancy <= 0.01, "Frozen LaBSE differs from Paper One by more than 0.01 R@1: check protocol")

logs = []
for seed in SEEDS:
    for model_name in MODEL_CLASSES:
        logs.append(fit_one(model_name, seed))

# %% [markdown]
# ## H. Final locked validation/test evaluation and results
# Test rankings are computed only from the best-validation checkpoints. The paired comparison keeps **seed and query ID aligned**. We report all seeds and do not infer a universal graph advantage from one seed.

# %%
results = [frozen]
for seed in SEEDS:
    for name in MODEL_CLASSES:
        info = load_checkpoint(name, seed)
        require(info is not None, f"Checkpoint missing: {name}/{seed}")
        model = MODEL_CLASSES[name]().to(DEVICE)
        weights, _ = checkpoint_files(name, seed)
        model.load_state_dict(torch.load(weights, map_location=DEVICE, weights_only=True))
        model.eval()
        rows = pd.concat([evaluate_retrieval(model, split, name, seed)
                          for split in ["validation", "test"]], ignore_index=True)
        results.append(rows)
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()

all_ranks = pd.concat(results, ignore_index=True)
KEY = ["variant", "seed", "evaluation_split", "language", "direction", "query_id"]
require(not all_ranks.duplicated(KEY).any(), "Duplicate final query-level keys")
expected_per_variant = {"frozen_labse": 1, "text_mlp": len(SEEDS), "inductive_word_sage": len(SEEDS)}
expected_per_run = sum(len(t["query_ids"]) for t in TASKS)
require(len(all_ranks) == expected_per_run*sum(expected_per_variant.values()),
        "Final rank record count unexpected")
all_ranks.sort_values(KEY).to_csv(OUT / "P2V2_02_Query_Level_Ranks.csv", index=False)

setting_cols = ["variant", "seed", "evaluation_split", "language", "direction"]
setting = (all_ranks.groupby(setting_cols, as_index=False)
           .agg(n_queries=("query_id", "size"), r_at_1=("r_at_1", "mean"),
                r_at_5=("r_at_5", "mean"), r_at_10=("r_at_10", "mean"), mrr=("mrr", "mean")))
macros = (setting.groupby(["variant", "seed", "evaluation_split"], as_index=False)
          .agg(n_settings=("language", "size"), r_at_1=("r_at_1", "mean"),
               r_at_5=("r_at_5", "mean"), r_at_10=("r_at_10", "mean"), mrr=("mrr", "mean")))
require(macros.n_settings.eq(10).all(), "Incomplete language-direction macro score")
setting.to_csv(OUT / "P2V2_02_Language_Direction_Metrics.csv", index=False)
macros.to_csv(OUT / "P2V2_02_Seed_Macro_Metrics.csv", index=False)

# Paired query-level differences in identical test pools and training seeds.
test = all_ranks[all_ranks.evaluation_split.eq("test")]
mlp = test[test.variant.eq("text_mlp")]
sage = test[test.variant.eq("inductive_word_sage")]
paired_keys = ["seed", "evaluation_split", "language", "direction", "query_id"]
paired = mlp.merge(sage, on=paired_keys, suffixes=("_mlp", "_sage"), validate="one_to_one")
require(len(paired) == 4575*len(SEEDS), "Paired test results incomplete")
for metric in ["r_at_1", "r_at_5", "r_at_10", "mrr"]:
    paired["delta_"+metric] = paired[metric+"_sage"]-paired[metric+"_mlp"]
paired[[*paired_keys, "delta_r_at_1", "delta_r_at_5", "delta_r_at_10", "delta_mrr"]].to_csv(
    OUT / "P2V2_02_Paired_Test_Query_Effects.csv", index=False)

seed_paired = (paired.groupby(["seed", "language", "direction"], as_index=False)
               .agg(delta_r_at_1=("delta_r_at_1", "mean"), delta_mrr=("delta_mrr", "mean")))
seed_macro = (seed_paired.groupby("seed", as_index=False)
              .agg(delta_macro_r1=("delta_r_at_1", "mean"),
                   delta_macro_mrr=("delta_mrr", "mean")))
seed_paired.to_csv(OUT / "P2V2_02_Paired_Language_Direction_Effects.csv", index=False)
seed_macro.to_csv(OUT / "P2V2_02_Paired_Seed_Macro_Effects.csv", index=False)

# Statistical interpretation: only 5 independent training seeds; any seed-based
# exact two-sided sign-flip test has minimum attainable p=0.0625.
def seed_signflip_p(values):
    obs = abs(float(np.mean(values)))
    return float(np.mean([abs(float(np.mean(np.array(values)*np.array(s)))) >= obs-1e-12
                          for s in product([-1, 1], repeat=len(values))]))

stat_report = {
    "number_of_seeds": len(SEEDS),
    "comparison": "one_hop_inductive_word_sage_MINUS_parameter_matched_text_mlp",
    "macro_r1_effect_mean": float(seed_macro.delta_macro_r1.mean()),
    "macro_r1_effect_std_across_seeds": float(seed_macro.delta_macro_r1.std(ddof=1)),
    "macro_mrr_effect_mean": float(seed_macro.delta_macro_mrr.mean()),
    "macro_mrr_effect_std_across_seeds": float(seed_macro.delta_macro_mrr.std(ddof=1)),
    "seed_signflip_p_r1_two_sided": seed_signflip_p(seed_macro.delta_macro_r1.to_numpy()),
    "seed_signflip_p_mrr_two_sided": seed_signflip_p(seed_macro.delta_macro_mrr.to_numpy()),
    "statistical_limitations": "Five runs share one test corpus and only five training seeds; these p-values describe seed variation and are not independent test-dataset replication. Minimum possible two-sided exact p-value with five seeds is 0.0625."
}
json_write(stat_report, OUT / "P2V2_02_Paired_Statistics.json")
pd.DataFrame(logs).drop(columns="history").to_csv(OUT / "P2V2_02_Training_Efficiency.csv", index=False)

report = {
    "project": "GhaGraphNLP Paper Two V2", "module": "P2-V2-02",
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "status": "ONE_HOP_INDUCTIVE_GRAPH_VS_MATCHED_MLP_COMPLETED",
    "protocol_signature": protocol_signature,
    "manifest_sha256": manifest_sha,
    "training_graph_source": str(GRAPH),
    "training_graph_uses_heldout_data": False,
    "heldout_attachment_matches_own_sentence_tokens": True,
    "translation_supervision_is_a_graph_edge": False,
    "inductive_neural_forward_tested": True,
    "full_heterogeneous_graph_recreated": False,
    "degree_preserving_rewiring_performed": False,
    "seeds": SEEDS,
    "parameter_counts": param_counts,
    "parameter_relative_gap": match_fraction,
    "model_feature_difference": "GraphSAGE receives training-only word prototypes; for training sentences, the node itself is omitted from every neighbor prototype; the MLP receives no graph context",
    "training_context_self_exclusion": True,
    "trained_models": list(MODEL_CLASSES),
    "frozen_baseline": "LaBSE",
    "test_queries_per_seed": 4575,
    "source_hashes": sources,
    "software": {"python": platform.python_version(), "numpy": np.__version__,
                 "pandas": pd.__version__, "torch": torch.__version__,
                 "sentence_transformers": sentence_transformers.__version__},
    "pending_critical_controls": ["sentence_word_vs_full_heterogeneous_graph", "degree_preserving_rewiring", "comparison_to_other_GNN_architectures"]
}
json_write(report, OUT / "P2V2_02_Final_Report.json")
outputs = {p.relative_to(OUT).as_posix(): sha256_file(p)
           for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "P2V2_02_Output_Checksums.json"}
json_write(outputs, OUT / "P2V2_02_Output_Checksums.json")

print("\n"+"="*76)
print("PAPER TWO V2 — MATCHED SUPERVISED ADAPTER VS INDUCTIVE GRAPH")
print("="*76)
print("Trainable parameters:", param_counts, "relative gap", round(100*match_fraction, 4), "%")
print("\nTEST RECALL@1 AND MRR PER MODEL/SEED")
print(macros.loc[macros.evaluation_split.eq("test"),
                 ["variant", "seed", "r_at_1", "mrr"]].to_string(index=False))
print("\nPAIRED GRAPH MINUS MLP EFFECTS")
print(seed_macro.to_string(index=False))
print("\nFINAL STATUS:", report["status"])
print("Output:", OUT)
