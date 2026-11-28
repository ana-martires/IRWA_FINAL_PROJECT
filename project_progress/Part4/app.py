import time
import uuid
from flask import Flask, render_template, request, session
from search_engine import ClothingSearchEngine
from rag_service import generate_baseline_rag, generate_improved_rag
from analytics import WebAnalyticsStore

app = Flask(__name__)
app.secret_key = "irwa-2026-secret-key"

# Initialize Search Engine and In-Memory Web Analytics Warehouse
engine = ClothingSearchEngine()
analytics = WebAnalyticsStore()

SAMPLE_QUERIES = [
    "men winter hooded sweatshirt",
    "women black full sleeve round neck top",
    "men blue slim fit jeans",
    "women cotton printed kurta",
    "men black polo shirt",
]


def _get_session_id():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())[:12]
    return session["sid"]


@app.route("/")
def index():
    t0 = time.time()
    sid = _get_session_id()
    analytics.log_request(
        session_id=sid,
        ip_addr=request.remote_addr,
        user_agent=request.headers.get("User-Agent", ""),
        endpoint="/",
        method="GET",
        response_ms=(time.time() - t0) * 1000,
    )
    return render_template("index.html", sample_queries=SAMPLE_QUERIES)


@app.route("/search")
def search():
    t0 = time.time()
    sid = _get_session_id()
    query = request.args.get("q", "").strip()
    method = request.args.get("method", "custom").strip().lower()
    if method not in ("custom", "bm25", "tfidf"):
        method = "custom"

    results, total_matches, query_terms = engine.search(query, method=method, top_k=20)

    # Generate both Improved RAG summary and Baseline RAG summary (for comparison)
    improved_summary = generate_improved_rag(query, results, query_terms)
    baseline_summary = generate_baseline_rag(query, results)

    elapsed_ms = (time.time() - t0) * 1000
    analytics.log_request(
        session_id=sid,
        ip_addr=request.remote_addr,
        user_agent=request.headers.get("User-Agent", ""),
        endpoint="/search",
        method="GET",
        raw_query=query,
        query_terms=query_terms,
        ranking_method=method,
        num_results=total_matches,
        response_ms=elapsed_ms,
    )

    return render_template(
        "results.html",
        query=query,
        method=method,
        results=results,
        total_matches=total_matches,
        improved_summary=improved_summary,
        baseline_summary=baseline_summary,
        elapsed_ms=round(elapsed_ms, 1),
    )


@app.route("/doc/<pid>")
def doc_details(pid):
    t0 = time.time()
    sid = _get_session_id()
    query = request.args.get("q", "")
    method = request.args.get("method", "custom")
    rank = request.args.get("rank", 0)

    doc = engine.get_document(pid)
    if doc is None:
        return "Product not found", 404

    # Log click & start dwell-time timer
    analytics.log_click(
        session_id=sid,
        ip_addr=request.remote_addr,
        user_agent=request.headers.get("User-Agent", ""),
        doc_dict=doc,
        query_str=query,
        rank_pos=rank,
    )
    analytics.log_request(
        session_id=sid,
        ip_addr=request.remote_addr,
        user_agent=request.headers.get("User-Agent", ""),
        endpoint=f"/doc/{pid}",
        method="GET",
        response_ms=(time.time() - t0) * 1000,
    )

    return render_template("doc_details.html", doc=doc, query=query, method=method)


@app.route("/dashboard")
def dashboard():
    t0 = time.time()
    sid = _get_session_id()
    analytics.log_request(
        session_id=sid,
        ip_addr=request.remote_addr,
        user_agent=request.headers.get("User-Agent", ""),
        endpoint="/dashboard",
        method="GET",
        response_ms=(time.time() - t0) * 1000,
    )
    stats = analytics.get_dashboard_data()
    return render_template("dashboard.html", stats=stats)


if __name__ == "__main__":
    app.run(debug=True, port=5000)