import os
import urllib.request
import json


def _call_llm_api(prompt):
    """
    Calls a 3rd-party LLM API (Groq or Gemini via environment variables).
    Returns None if no API key is configured so the local fallback can take over.
    """
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if groq_key:
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = {
            "model": "llama-3.1-8b-instant",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 350,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {groq_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[RAG Warning] Groq API failed: {e}")

    if gemini_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as e:
            print(f"[RAG Warning] Gemini API failed: {e}")

    return None


def generate_baseline_rag(query, results):
    """
    BASELINE RAG:
    - Passes raw Top-5 products (including out-of-stock items) with only title & price.
    - Uses a generic prompt without structured guidance or zero-result handling.
    """
    top_items = results[:5]
    context = "\n".join(
        f"- {p['title']} (Price: {p['selling_price']})" for p in top_items
    )
    prompt = (
        f"User query: {query}\n"
        f"Products:\n{context}\n"
        f"Summarize these products for the user."
    )

    api_answer = _call_llm_api(prompt)
    if api_answer:
        return api_answer

    if not top_items:
        return "Here are the products found for your query: none."
    titles = ", ".join(p["title"] for p in top_items[:3])
    return f"We found {len(results)} products for '{query}'. Top items include: {titles}."


def generate_improved_rag(query, results, query_terms):
    """
    IMPROVED RAG:
    1. Stock-Aware Filtering & Rich Metadata: Excludes out-of-stock items from recommendations
       and includes brand, rating, discount, and product details in context.
    2. Structured Shopping Prompt + Grounding: Prevents hallucination and formats output into
       Best Overall Pick, Best Value Deal, and Fit/Availability Notes.
    3. 'No Good Products' / Zero-Match Handler: Gives actionable query-relaxation advice
       when 0 products or 0 in-stock products match.
    """
    # Improvement 3: Handle 0 total matches or all items out of stock
    if not results:
        advice = (
            f"No products matched ALL terms in '{query}' due to strict AND filtering. "
            f"Try removing a specific attribute (e.g., sleeve length, neckline, or fit) to broaden your search."
        )
        return advice

    in_stock = [p for p in results if not p["out_of_stock"]]
    oos_count = len(results[:10]) - len([p for p in results[:10] if not p["out_of_stock"]])

    if not in_stock:
        return (
            f"All {len(results)} matching products for '{query}' are currently OUT OF STOCK. "
            f"Try searching with fewer constraints to find available alternatives."
        )

    # Improvement 1: Rich metadata context from top 5 IN-STOCK products
    top_available = in_stock[:5]
    context_lines = []
    for p in top_available:
        details_str = ", ".join(f"{k}: {v}" for k, v in list(p["product_details"].items())[:4])
        context_lines.append(
            f"- Title: {p['title']} | Brand: {p['brand']} | Price: ₹{p['selling_price']} "
            f"(Discount: {p['discount']}) | Rating: {p['average_rating']} | Details: [{details_str}]"
        )
    context = "\n".join(context_lines)

    # Improvement 2: Structured, grounded shopping assistant prompt
    prompt = f"""You are a helpful e-commerce shopping assistant. Answer ONLY using the product data below. Do NOT invent sizes, colors, or materials not explicitly stated.

User Query: "{query}"
Available In-Stock Products:
{context}

Provide a concise, structured recommendation in 3 short bullet points:
1. Best Overall Match: Name the top matching product, its brand, price, and rating.
2. Best Value Deal: Highlight the item with the strongest combination of high rating and discount.
3. Buyer Note: Mention any fit/style variation (e.g., Tapered vs. Slim, or missing reviews) or note that {oos_count} out-of-stock item(s) were filtered out."""

    api_answer = _call_llm_api(prompt)
    if api_answer:
        return api_answer

    # Grounded deterministic fallback when no external API key is set
    best_match = top_available[0]
    best_deal = max(top_available, key=lambda x: x["discount_num"])
    oos_note = f" ({oos_count} out-of-stock item(s) were excluded from recommendations.)" if oos_count > 0 else ""

    return (
        f"• Best Overall Match: {best_match['title']} by {best_match['brand']} at ₹{best_match['selling_price']} "
        f"(Rating: {best_match['average_rating']}, Discount: {best_match['discount']}).\n"
        f"• Best Value Deal: {best_deal['title']} offers {best_deal['discount']} off at ₹{best_deal['selling_price']} "
        f"(Rating: {best_deal['average_rating']}).\n"
        f"• Buyer Note: Showing {len(in_stock)} in-stock options matching all query terms.{oos_note}"
    )