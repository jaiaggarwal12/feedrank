"""
ml/retrieval.py  —  Upgrades 1 + 5
=====================================
Two-Tower Retrieval with FAISS ANN Search + User Embeddings

Simulates the real Instagram/TikTok candidate generation stage:
  10M posts  →  [Two-Tower ANN]  →  ~1000 candidates  →  [XGBoost Ranker]  →  Top-20

Architecture:
  User Tower: user_id + chronotype + hour_sin/cos → 64-dim user embedding
  Post Tower: category_emb + quality + virality   → 64-dim post embedding
  Similarity: dot product (inner product search via FAISS)

Trained via Alternating Least Squares (implicit feedback matrix factorization).
Same principle as YouTube's two-tower retrieval (Covington et al., 2016)
and Instagram's embedding-based retrieval (EBR, 2020).
"""
import os, sys, pickle, numpy as np
import pandas as pd
from datetime import datetime

try:
    import faiss
    FAISS_OK = True
except ImportError:
    FAISS_OK = False
    print("[INFO] FAISS unavailable; using NumPy dot-product fallback")

try:
    import implicit
    IMPLICIT_OK = True
except ImportError:
    IMPLICIT_OK = False

from scipy.sparse import csr_matrix

EMBED_DIM  = 64
CATEGORIES = ["romantic","memes","fitness","tech","news","travel","study"]
CAT2IDX    = {c:i for i,c in enumerate(CATEGORIES)}

SAVE_PATH  = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "retrieval.pkl"
)


class TwoTowerRetrieval:
    """
    Stage 1: Candidate Generation (Recall)
    
    Retrieves top-K candidate posts for a user using approximate nearest
    neighbour search in a shared embedding space.
    
    User embedding  = ALS user factor + time-of-day projection
    Post embedding  = ALS item factor + content feature projection
    
    FAISS IndexFlatIP = exact inner product (use IndexIVFFlat for billion scale).
    """

    def __init__(self, embed_dim: int = EMBED_DIM):
        self.dim          = embed_dim
        self.user_factors = None   # (n_users, dim)  from ALS
        self.item_factors = None   # (n_posts, dim)  from ALS
        self.post_ids     = None   # mapping: faiss_idx → post_id
        self.index        = None   # FAISS index
        self.trained      = False
        self.metrics      = {}

        # Time projection: (2,) [hour_sin, hour_cos] → (dim,)
        rng = np.random.default_rng(42)
        self.W_time = rng.normal(0, 0.05, (2, embed_dim)).astype(np.float32)
        # Category projection for content features
        self.W_cat  = rng.normal(0, 0.05, (len(CATEGORIES), embed_dim)).astype(np.float32)

    def _user_embedding(self, user_idx: int, hour: int) -> np.ndarray:
        """Combine ALS user factor with time-of-day context."""
        u = self.user_factors[user_idx].copy()
        t = np.array([np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24)],
                     dtype=np.float32)
        u += t @ self.W_time          # inject time context into user vector
        norm = np.linalg.norm(u)
        return u / (norm + 1e-8)

    def _post_embedding(self, item_idx: int, category: str,
                        quality: float, virality: float) -> np.ndarray:
        """Combine ALS item factor with content features."""
        p = self.item_factors[item_idx].copy()
        ci = CAT2IDX.get(category, 0)
        p += self.W_cat[ci] * quality    # content quality modulates category embedding
        p += self.W_cat[ci] * virality * 0.3
        norm = np.linalg.norm(p)
        return p / (norm + 1e-8)

    def train(self, interactions_df: pd.DataFrame,
              posts_df: pd.DataFrame, users_df: pd.DataFrame):
        """
        Train ALS on the user-item interaction matrix, then build FAISS index.
        interactions_df columns: user_id, post_id, engaged (bool), watch_time
        """
        print("  Building interaction matrix …")
        n_users = users_df.id.max() + 1
        n_posts = posts_df.id.max() + 1
        self.post_ids = posts_df.id.values

        # Confidence-weighted matrix: watch_time as implicit confidence
        # c_ui = 1 + alpha * watch_time  (Hu et al. 2008 ALS)
        alpha = 0.5
        rows, cols, data = [], [], []
        for _, row in interactions_df.iterrows():
            if row.engaged:
                rows.append(int(row.user_id))
                cols.append(int(row.post_id))
                data.append(1.0 + alpha * float(row.watch_time))

        mat = csr_matrix((data, (rows, cols)), shape=(n_users, n_posts))

        if IMPLICIT_OK and mat.nnz > 0:
            print("  Training ALS (implicit feedback) …")
            model = implicit.als.AlternatingLeastSquares(
                factors=self.dim, iterations=20, regularization=0.01,
                alpha=40, use_gpu=False, random_state=42
            )
            model.fit(mat, show_progress=False)
            self.user_factors = np.array(model.user_factors, dtype=np.float32)
            self.item_factors = np.array(model.item_factors, dtype=np.float32)
        else:
            print("  ⚠ Using random embeddings (implicit not available / no data)")
            rng = np.random.default_rng(42)
            self.user_factors = rng.normal(0, 0.1, (n_users, self.dim)).astype(np.float32)
            self.item_factors = rng.normal(0, 0.1, (n_posts, self.dim)).astype(np.float32)

        # Build post embedding matrix with content features
        print("  Building post embedding index …")
        post_map = posts_df.set_index("id")
        emb_matrix = np.zeros((n_posts, self.dim), dtype=np.float32)
        for pid in self.post_ids:
            if pid >= n_posts: continue
            row = post_map.loc[pid]
            emb_matrix[pid] = self._post_embedding(
                pid, row["category"], float(row["quality"]), float(row["virality"]))

        # FAISS index
        if FAISS_OK:
            self.index = faiss.IndexFlatIP(self.dim)   # inner product = cosine after normalise
            self.index.add(emb_matrix)
        else:
            self.index = emb_matrix   # numpy fallback

        self.trained = True
        self.metrics = {
            "n_users": int(n_users), "n_posts": int(n_posts),
            "nnz": int(mat.nnz), "embed_dim": self.dim,
            "backend": "FAISS" if FAISS_OK else "numpy",
            "trained_at": datetime.utcnow().isoformat(),
        }
        print(f"  ✅ Retrieval index built: {n_posts} posts, {int(mat.nnz)} interactions, "
              f"dim={self.dim}, backend={self.metrics['backend']}")

    def retrieve(self, user_id: int, hour: int, k: int = 100) -> list[int]:
        """
        Return top-k post_ids for user at given hour.
        This is the Recall/Candidate-Generation stage.
        """
        if not self.trained:
            # Cold start: return all post IDs
            return list(self.post_ids[:k])

        uid = min(user_id, len(self.user_factors)-1)
        u_emb = self._user_embedding(uid, hour).reshape(1, -1)

        if FAISS_OK and isinstance(self.index, faiss.Index):
            _, indices = self.index.search(u_emb, k)
            return [int(self.post_ids[i]) for i in indices[0] if i < len(self.post_ids)]
        else:
            # numpy fallback
            scores = self.index @ u_emb.T
            top    = np.argsort(scores.ravel())[::-1][:k]
            return [int(self.post_ids[i]) for i in top if i < len(self.post_ids)]

    def get_user_embedding(self, user_id: int, hour: int = 12) -> list[float]:
        """Return the user's 64-dim embedding (for the UI)."""
        if not self.trained: return [0.0]*8
        uid = min(user_id, len(self.user_factors)-1)
        u   = self._user_embedding(uid, hour)
        return [round(float(x),4) for x in u[:8]]  # return first 8 dims for display

    def save(self):
        os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
        with open(SAVE_PATH, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls):
        if os.path.exists(SAVE_PATH):
            with open(SAVE_PATH, "rb") as f:
                return pickle.load(f)
        return cls()


_retrieval: TwoTowerRetrieval | None = None

def get_retrieval() -> TwoTowerRetrieval:
    global _retrieval
    if _retrieval is None:
        _retrieval = TwoTowerRetrieval.load()
    return _retrieval


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))
    from db.database import init_db, SessionLocal, User, Post, Interaction
    from db.seed import seed
    init_db(); seed()
    db = SessionLocal()

    interactions = pd.read_sql("SELECT user_id, post_id, engaged, watch_time FROM interactions", db.bind)
    posts        = pd.read_sql("SELECT id, category, quality, virality FROM posts", db.bind)
    users        = pd.read_sql("SELECT id FROM users", db.bind)
    db.close()

    r = TwoTowerRetrieval(embed_dim=64)
    r.train(interactions, posts, users)

    print(f"\nRetrieve top-20 for user 0 at 22:00:")
    cands = r.retrieve(0, hour=22, k=20)
    print(f"  Post IDs: {cands}")

    print(f"\nUser 0 embedding (first 8 dims, hour=22):")
    print(f"  {r.get_user_embedding(0, hour=22)}")
