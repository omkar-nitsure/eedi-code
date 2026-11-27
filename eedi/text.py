"""Question text for Eedi T34: SBERT embeddings, the text question-question graph and the text-based initial question vectors.

Text: data/Eddi_text_extracted_questions.csv (one row per question, question_id = the T34 QuestionId, 0..947), column complete_question
  (the question, its four answer options and a description in words of any diagram). Embeddings as in WWW (teaqr.data.
  compute_question_embeddings): SentenceTransformer all-MiniLM-L6-v2, encode(batch_size=64, normalize_embeddings=False); the model ends
  in a Normalize layer, so the 384-dim vectors have unit length. Computed once (python run_eedi.py text-embed) into
  data/question_text_minilm.npz with the md5 of the CSV; every run reads that file, so all runs use the same vectors.

Text graph (WWW's small-community rule, teaqr.data.build_bert_similarity_edges with a global threshold): pairs i < j with cosine >= the
  value that keeps TARGET_DENSITY (1%) of all question pairs. WWW estimates that value from 2M random pairs; with 919 questions all
  421,821 pairs are used (np.quantile, linear interpolation = torch.quantile's default).

Initial question vectors from text (two ways, models.py):
  projection  E0_q = X W^T: the fixed embeddings X times a learned 384 x hidden matrix (WWW's InputProjection, bias-free Linear).
  pca         the free question table starts at PCA(X) to `hidden` dimensions (centred, components from the SVD, each component's sign
              fixed so that its largest-magnitude loading is positive), scaled by one factor so that its RMS equals INIT_STD (0.1, the
              LightGCN table's N(0, 0.1)); then it is trained freely like the ID table. For HiTER (hiter-tpca) the RMS is instead
              that of HiTER's own question table (models.hiter_init_std, about 0.064 for 919 questions).
"""
import hashlib
import os

import numpy as np
import pandas as pd

TEXT_PATH = "/users/onitsure/EEDI/data/Eddi_text_extracted_questions.csv"
TEXT_MD5 = "694e33254e88f8c220d9391d192944a0"
TEXT_COLUMN = "complete_question"
EMB_PATH = "/users/onitsure/EEDI/data/question_text_minilm.npz"
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"                   # WWW teaqr.data.SBERT_MODEL_NAME
SBERT_BATCH_SIZE = 64
EMB_DIM = 384
TARGET_DENSITY = 0.01                                   # WWW target_density
INIT_STD = 0.1                                          # LightGCN's N(0, 0.1) table


def file_md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_texts(path=TEXT_PATH):
    """question_id -> text (Series indexed by question_id, sorted), after checking the file."""
    got = file_md5(path)
    assert path != TEXT_PATH or got == TEXT_MD5, f"{path}: md5 {got}, expected {TEXT_MD5}"
    q = pd.read_csv(path)
    assert q["question_id"].is_unique, "duplicate question_id"
    s = q.set_index("question_id")[TEXT_COLUMN].sort_index()
    assert s.notna().all() and (s.astype(str).str.strip() != "").all(), "empty question text"
    return s.astype(str)


def compute_embeddings(texts, model_name=SBERT_MODEL_NAME, batch_size=SBERT_BATCH_SIZE):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device="cpu")
    emb = model.encode(list(texts), batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=False)
    return np.asarray(emb, dtype=np.float32)


def write_embeddings(path=EMB_PATH, force=False):
    assert force or not os.path.exists(path), f"{path} exists (use --force to overwrite)"
    s = load_texts()
    emb = compute_embeddings(s.values)
    assert emb.shape == (len(s), EMB_DIM) and np.isfinite(emb).all()
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez(tmp, question_id=s.index.to_numpy(np.int64), emb=emb, text_md5=np.array(TEXT_MD5), model=np.array(SBERT_MODEL_NAME),
             column=np.array(TEXT_COLUMN))
    os.replace(tmp, path)
    return path


def load_embeddings(question_ids, path=EMB_PATH):
    """Embeddings (float32, len(question_ids) x 384) in the order of question_ids (the model's question index)."""
    z = np.load(path)
    assert str(z["text_md5"]) == TEXT_MD5 and str(z["model"]) == SBERT_MODEL_NAME and str(z["column"]) == TEXT_COLUMN, \
        f"{path} was not made from the current text file / model / column"
    ids, emb = z["question_id"], z["emb"]
    pos = {int(q): i for i, q in enumerate(ids)}
    missing = [int(q) for q in question_ids if int(q) not in pos]
    assert not missing, f"no text embedding for questions {missing[:10]}"
    out = emb[[pos[int(q)] for q in question_ids]]
    assert out.dtype == np.float32 and np.isfinite(out).all()
    return out


def info(path=EMB_PATH):
    return dict(text_path=TEXT_PATH, text_md5=TEXT_MD5, text_column=TEXT_COLUMN, sbert_model=SBERT_MODEL_NAME, emb_md5=file_md5(path))


def cosine_matrix(emb):
    x = np.asarray(emb, dtype=np.float64)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


def text_qq_edges(emb, target_density=TARGET_DENSITY):
    """Pairs i < j with cosine >= the (1 - target_density) quantile of all pairs' cosines. Returns (src, dst, cosine, threshold)."""
    c = cosine_matrix(emb)
    i, j = np.triu_indices(len(c), k=1)
    v = c[i, j]
    threshold = float(np.quantile(v, 1 - target_density))
    keep = v >= threshold
    return i[keep].astype(np.int64), j[keep].astype(np.int64), v[keep], threshold


def pca_init(emb, dim, init_std=INIT_STD, dtype=np.float32):
    """PCA of the embeddings to `dim` dimensions (see the module docstring), RMS = init_std, computed in float64 and returned as
    `dtype` (float32 for LightGCN; float64 for HiTER, whose tables are float64)."""
    x = np.asarray(emb, dtype=np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    comp = vt[:dim]                                                       # dim x 384, rows = principal directions
    flip = np.sign(comp[np.arange(dim), np.abs(comp).argmax(axis=1)])
    comp = comp * flip[:, None]
    z = xc @ comp.T
    z = z * (init_std / np.sqrt(np.mean(z ** 2)))
    return z.astype(dtype)
