import os
import math
import re
from collections import Counter, defaultdict
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Ensure NLTK stopwords are available
try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))

STEMMER = PorterStemmer()


def preprocess_text(text):
    """Clean, tokenize, remove stopwords, and stem text (matches Part 1 pipeline)."""
    if not isinstance(text, str):
        return []
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    tokens = [STEMMER.stem(w) for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    return tokens


class ClothingSearchEngine:
    def __init__(self, cache_path=None):
        if cache_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            cache_path = os.path.abspath(os.path.join(base_dir, "..", "Part1", "df_processed_cache.pkl"))

        print(f"Loading dataset from: {cache_path}")
        self.df = pd.read_pickle(cache_path)

        # Ensure numeric columns exist as clean floats
        for raw_col, num_col in [
            ("selling_price", "selling_price_numeric"),
            ("actual_price", "actual_price_numeric"),
            ("average_rating", "average_rating_numeric"),
            ("discount", "discount_numeric"),
        ]:
            if num_col not in self.df.columns and raw_col in self.df.columns:
                self.df[num_col] = pd.to_numeric(
                    self.df[raw_col].astype(str).str.replace(r"[^0-9.]", "", regex=True),
                    errors="coerce",
                )

        self.products_by_pid = self.df.set_index("pid")
        self.n_docs = len(self.df)

        # Build Inverted Index, TF-IDF vectors, BM25 stats, and Custom Score signals
        self.inverted_index = defaultdict(set)
        self.tf_index = defaultdict(dict)
        self.doc_lengths = {}
        self.product_signals = {}

        for _, row in self.df.iterrows():
            pid = row["pid"]
            tokens = row["search_tokens"] if isinstance(row["search_tokens"], list) else []
            self.doc_lengths[pid] = len(tokens)

            for term, freq in Counter(tokens).items():
                self.inverted_index[term].add(pid)
                self.tf_index[term][pid] = freq

            # Precompute Custom Score signals (Part 3)
            raw_rating = row.get("average_rating_numeric")
            if pd.notna(raw_rating):
                rating_val = float(raw_rating)
                rating_source = f"{rating_val:.1f}"
            else:
                rating_val = 3.0
                rating_source = "3.0 (No reviews)"
            rating_norm = min(max(rating_val / 5.0, 0.0), 1.0)

            raw_disc = row.get("discount_numeric")
            discount_val = float(raw_disc) if pd.notna(raw_disc) else 0.0
            discount_norm = min(max(discount_val / 100.0, 0.0), 1.0)

            is_oos = str(row.get("out_of_stock", False)).strip().lower() == "true"
            stock_factor = 0.05 if is_oos else 1.0

            title_tokens = set(row["title_processed"]) if isinstance(row.get("title_processed"), list) else set()

            self.product_signals[pid] = {
                "rating_norm": rating_norm,
                "rating_source": rating_source,
                "discount_norm": discount_norm,
                "discount_val": discount_val,
                "is_oos": is_oos,
                "stock_factor": stock_factor,
                "title_tokens": title_tokens,
            }

        self.inverted_index = dict(self.inverted_index)
        self.avgdl = sum(self.doc_lengths.values()) / self.n_docs if self.n_docs > 0 else 1.0

        # Compute IDF for TF-IDF and BM25
        self.idf = {
            term: math.log(self.n_docs / len(postings))
            for term, postings in self.inverted_index.items()
        }
        self.bm25_idf = {
            term: math.log((self.n_docs - len(postings) + 0.5) / (len(postings) + 0.5) + 1.0)
            for term, postings in self.inverted_index.items()
        }

        # Precompute normalized L2 TF-IDF vectors
        self.doc_vectors = {}
        for _, row in self.df.iterrows():
            pid = row["pid"]
            tokens = row["search_tokens"] if isinstance(row["search_tokens"], list) else []
            vec = {t: freq * self.idf[t] for t, freq in Counter(tokens).items() if t in self.idf}
            norm = math.sqrt(sum(w ** 2 for w in vec.values()))
            if norm > 0:
                vec = {t: w / norm for t, w in vec.items()}
            self.doc_vectors[pid] = vec

        print(f"Search engine ready: {self.n_docs} products, {len(self.inverted_index)} terms.")

    def search_and(self, query_terms):
        """Conjunctive AND retrieval: return PIDs containing ALL query terms."""
        if not query_terms:
            return set()
        postings = [self.inverted_index.get(t, set()) for t in query_terms]
        return set.intersection(*postings)

    def _score_tfidf(self, query_terms, matching_pids):
        q_counts = Counter(query_terms)
        q_vec = {t: freq * self.idf[t] for t, freq in q_counts.items() if t in self.idf}
        norm = math.sqrt(sum(w ** 2 for w in q_vec.values()))
        if norm > 0:
            q_vec = {t: w / norm for t, w in q_vec.items()}

        results = []
        for pid in matching_pids:
            d_vec = self.doc_vectors[pid]
            score = sum(qw * d_vec.get(t, 0.0) for t, qw in q_vec.items())
            results.append((pid, score))
        results.sort(key=lambda x: (-x[1], x[0]))
        return results

    def _score_bm25(self, query_terms, matching_pids, k1=1.5, b=0.75):
        results = []
        for pid in matching_pids:
            doc_len = self.doc_lengths[pid]
            score = 0.0
            for t in query_terms:
                if t not in self.bm25_idf:
                    continue
                tf = self.tf_index[t].get(pid, 0)
                if tf > 0:
                    num = tf * (k1 + 1.0)
                    den = tf + k1 * (1.0 - b + b * (doc_len / self.avgdl))
                    score += self.bm25_idf[t] * (num / den)
            results.append((pid, score))
        results.sort(key=lambda x: (-x[1], x[0]))
        return results

    def _score_custom(self, query_terms, matching_pids):
        bm25_res = self._score_bm25(query_terms, matching_pids)
        if not bm25_res:
            return []
        max_bm25 = bm25_res[0][1] if bm25_res[0][1] > 0 else 1.0
        q_set = set(query_terms)
        n_q = len(q_set) if q_set else 1

        results = []
        for pid, raw_bm25 in bm25_res:
            sig = self.product_signals[pid]
            norm_bm25 = raw_bm25 / max_bm25
            title_cov = len(q_set.intersection(sig["title_tokens"])) / n_q

            base_score = (
                0.35 * norm_bm25
                + 0.20 * title_cov
                + 0.35 * sig["rating_norm"]
                + 0.10 * sig["discount_norm"]
            )
            final_score = base_score * sig["stock_factor"]
            results.append((pid, final_score))
        results.sort(key=lambda x: (-x[1], x[0]))
        return results

    def format_document(self, pid, score=None, rank=None):
        """Return a clean dictionary with all product fields for the UI and RAG."""
        row = self.products_by_pid.loc[pid]
        sig = self.product_signals[pid]

        images = row.get("images", [])
        if not isinstance(images, list):
            images = []

        raw_details = row.get("product_details", {})
        details = {}
        if isinstance(raw_details, dict):
            details = raw_details
        elif isinstance(raw_details, list):
            for item in raw_details:
                if isinstance(item, dict):
                    details.update(item)

        return {
            "pid": pid,
            "rank": rank,
            "score": round(float(score), 4) if score is not None else None,
            "title": str(row.get("title", "No Title")),
            "description": str(row.get("description", "")) if pd.notna(row.get("description")) else "No description available.",
            "brand": str(row.get("brand", "Unknown")) if pd.notna(row.get("brand")) else "Unknown",
            "category": str(row.get("category", "Clothing")) if pd.notna(row.get("category")) else "Clothing",
            "sub_category": str(row.get("sub_category", "")) if pd.notna(row.get("sub_category")) else "",
            "selling_price": str(row.get("selling_price", "N/A")),
            "actual_price": str(row.get("actual_price", "N/A")),
            "discount": f"{sig['discount_val']:.0f}%" if sig["discount_val"] > 0 else "0%",
            "discount_num": sig["discount_val"],
            "average_rating": sig["rating_source"],
            "out_of_stock": sig["is_oos"],
            "seller": str(row.get("seller", "N/A")) if pd.notna(row.get("seller")) else "N/A",
            "url": str(row.get("url", "#")),
            "images": images,
            "image_main": images[0] if images else "",
            "product_details": details,
        }

    def search(self, query, method="custom", top_k=20):
        """
        General search function called by the Web UI.
        Returns (results_list, total_matches, query_terms).
        """
        query_terms = preprocess_text(query)
        matching_pids = self.search_and(query_terms)
        total_matches = len(matching_pids)

        if not matching_pids:
            return [], 0, query_terms

        if method == "tfidf":
            ranked = self._score_tfidf(query_terms, matching_pids)
        elif method == "bm25":
            ranked = self._score_bm25(query_terms, matching_pids)
        else:
            ranked = self._score_custom(query_terms, matching_pids)

        formatted = [
            self.format_document(pid, score=sc, rank=idx)
            for idx, (pid, sc) in enumerate(ranked[:top_k], start=1)
        ]
        return formatted, total_matches, query_terms

    def get_document(self, pid):
        """Retrieve a single product by PID for the Document Details page."""
        if pid not in self.products_by_pid.index:
            return None
        return self.format_document(pid)