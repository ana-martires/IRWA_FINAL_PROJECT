import time
import uuid
from datetime import datetime
from collections import Counter


class WebAnalyticsStore:
    """
    In-memory Star Schema data warehouse for Web Analytics:
    - Dimension Tables: dim_sessions, dim_queries, dim_documents
    - Fact Tables: fact_requests, fact_clicks
    """

    def __init__(self):
        self.dim_sessions = {}    # session_id -> dict
        self.dim_queries = {}     # query_id -> dict
        self.dim_documents = {}   # pid -> dict
        self.fact_requests = []   # list of request dicts
        self.fact_clicks = []     # list of click dicts

        # Track open document clicks per session to compute Dwell Time
        self._open_clicks = {}    # session_id -> click_dict

    @staticmethod
    def _parse_user_agent(ua_string):
        ua = (ua_string or "").lower()
        if "mobile" in ua or "android" in ua or "iphone" in ua:
            device = "Mobile"
        else:
            device = "Desktop"

        if "edg" in ua:
            browser = "Edge"
        elif "chrome" in ua:
            browser = "Chrome"
        elif "firefox" in ua:
            browser = "Firefox"
        elif "safari" in ua:
            browser = "Safari"
        else:
            browser = "Other"

        if "windows" in ua:
            os_name = "Windows"
        elif "mac" in ua:
            os_name = "macOS"
        elif "linux" in ua:
            os_name = "Linux"
        elif "android" in ua:
            os_name = "Android"
        elif "iphone" in ua or "ipad" in ua:
            os_name = "iOS"
        else:
            os_name = "Other"

        return browser, os_name, device

    def get_or_create_session(self, session_id, ip_addr, user_agent):
        now = datetime.now()
        if session_id not in self.dim_sessions:
            browser, os_name, device = self._parse_user_agent(user_agent)
            self.dim_sessions[session_id] = {
                "session_id": session_id,
                "ip_address": ip_addr or "127.0.0.1",
                "browser": browser,
                "os": os_name,
                "device_type": device,
                "start_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                "last_activity_ts": time.time(),
                "queries_history": [],
                "missions": [],
            }
        else:
            self.dim_sessions[session_id]["last_activity_ts"] = time.time()
        return self.dim_sessions[session_id]

    def _close_open_dwell_time(self, session_id):
        """Compute dwell time when the user returns from a product details page."""
        open_click = self._open_clicks.pop(session_id, None)
        if open_click and open_click["dwell_time_sec"] is None:
            elapsed = round(time.time() - open_click["_start_ts"], 2)
            open_click["dwell_time_sec"] = elapsed

    def _assign_mission(self, session_obj, raw_query, query_terms):
        """
        Group consecutive queries with overlapping terms into the same logical Mission
        within a physical session (bonus requirement).
        """
        q_set = set(query_terms)
        missions = session_obj["missions"]
        if not missions:
            mission_id = f"M-{len(missions) + 1}"
            missions.append({"mission_id": mission_id, "terms": q_set, "queries": [raw_query]})
            return mission_id

        last_mission = missions[-1]
        if q_set.intersection(last_mission["terms"]):
            last_mission["terms"].update(q_set)
            last_mission["queries"].append(raw_query)
            return last_mission["mission_id"]

        mission_id = f"M-{len(missions) + 1}"
        missions.append({"mission_id": mission_id, "terms": q_set, "queries": [raw_query]})
        return mission_id

    def log_request(self, session_id, ip_addr, user_agent, endpoint, method="GET",
                    raw_query=None, query_terms=None, ranking_method=None, num_results=None, response_ms=0.0):
        session_obj = self.get_or_create_session(session_id, ip_addr, user_agent)

        # If returning to /search or /, close any open product dwell-time timer
        if endpoint in ("/", "/search"):
            self._close_open_dwell_time(session_id)

        now = datetime.now()
        query_id = None
        mission_id = None

        if raw_query is not None:
            q_clean = raw_query.strip().lower()
            query_terms = query_terms or []
            mission_id = self._assign_mission(session_obj, q_clean, query_terms)
            session_obj["queries_history"].append(q_clean)

            # Upsert Dim_Query
            query_id = f"Q-{abs(hash((q_clean, ranking_method))) % 1000000}"
            self.dim_queries[query_id] = {
                "query_id": query_id,
                "raw_query": q_clean,
                "num_terms": len(query_terms),
                "terms_order": " -> ".join(query_terms),
                "ranking_method": ranking_method or "custom",
                "num_results": num_results if num_results is not None else 0,
            }

        req_record = {
            "request_id": str(uuid.uuid4())[:8],
            "session_id": session_id,
            "mission_id": mission_id,
            "query_id": query_id,
            "endpoint": endpoint,
            "http_method": method,
            "date": now.strftime("%Y-%m-%d"),
            "hour_of_day": now.hour,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "response_time_ms": round(response_ms, 2),
        }
        self.fact_requests.append(req_record)
        return query_id

    def log_click(self, session_id, ip_addr, user_agent, doc_dict, query_str="", rank_pos=0):
        self.get_or_create_session(session_id, ip_addr, user_agent)
        self._close_open_dwell_time(session_id)

        pid = doc_dict["pid"]
        # Upsert Dim_Document
        self.dim_documents[pid] = {
            "pid": pid,
            "title": doc_dict["title"],
            "brand": doc_dict["brand"],
            "category": doc_dict["category"],
            "selling_price": doc_dict["selling_price"],
            "average_rating": doc_dict["average_rating"],
            "out_of_stock": doc_dict["out_of_stock"],
        }

        now = datetime.now()
        click_record = {
            "click_id": str(uuid.uuid4())[:8],
            "session_id": session_id,
            "pid": pid,
            "title": doc_dict["title"][:45],
            "related_query": query_str or "(direct)",
            "rank_position": int(rank_pos) if rank_pos else 0,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "dwell_time_sec": None,
            "_start_ts": time.time(),
        }
        self.fact_clicks.append(click_record)
        self._open_clicks[session_id] = click_record

    def get_dashboard_data(self):
        """Aggregate KPIs and chart series for the Web Analytics Dashboard."""
        total_requests = len(self.fact_requests)
        total_sessions = len(self.dim_sessions)
        total_clicks = len(self.fact_clicks)
        search_reqs = [r for r in self.fact_requests if r["endpoint"] == "/search"]
        total_searches = len(search_reqs)

        ctr = round((total_clicks / total_searches * 100), 1) if total_searches > 0 else 0.0
        avg_resp = round(sum(r["response_time_ms"] for r in self.fact_requests) / total_requests, 1) if total_requests > 0 else 0.0

        dwell_vals = [c["dwell_time_sec"] for c in self.fact_clicks if c["dwell_time_sec"] is not None]
        avg_dwell = round(sum(dwell_vals) / len(dwell_vals), 1) if dwell_vals else 0.0

        # Top queries
        query_counts = Counter(
            self.dim_queries[r["query_id"]]["raw_query"]
            for r in search_reqs
            if r["query_id"] in self.dim_queries
        )
        top_queries = query_counts.most_common(7)

        # Query length distribution (number of terms)
        term_len_counts = Counter(
            self.dim_queries[r["query_id"]]["num_terms"]
            for r in search_reqs
            if r["query_id"] in self.dim_queries
        )
        sorted_term_lens = sorted(term_len_counts.items())

        # Clicks by rank position
        rank_counts = Counter(c["rank_position"] for c in self.fact_clicks if c["rank_position"] > 0)
        sorted_ranks = sorted(rank_counts.items())

        # Requests by hour of day
        hour_counts = Counter(r["hour_of_day"] for r in self.fact_requests)
        sorted_hours = sorted(hour_counts.items())

        # Browser & Device breakdown
        browser_counts = Counter(s["browser"] for s in self.dim_sessions.values())
        device_counts = Counter(s["device_type"] for s in self.dim_sessions.values())

        # Ranking method usage
        method_counts = Counter(
            self.dim_queries[r["query_id"]]["ranking_method"]
            for r in search_reqs
            if r["query_id"] in self.dim_queries
        )

        # Convert sets in missions to lists so JSON serialization works cleanly
        clean_sessions = []
        for s in self.dim_sessions.values():
            s_copy = dict(s)
            s_copy["missions"] = [
                {
                    "mission_id": m["mission_id"],
                    "terms": list(m["terms"]),
                    "queries": m["queries"],
                }
                for m in s["missions"]
            ]
            clean_sessions.append(s_copy)

        # Recent clicks (clean without internal _start_ts)
        recent_clicks = [
            {k: v for k, v in c.items() if not k.startswith("_")}
            for c in reversed(self.fact_clicks[-10:])
        ]

        return {
            "kpis": {
                "total_requests": total_requests,
                "total_sessions": total_sessions,
                "total_searches": total_searches,
                "total_clicks": total_clicks,
                "ctr": ctr,
                "avg_response_ms": avg_resp,
                "avg_dwell_sec": avg_dwell,
            },
            "top_queries_labels": [q for q, _ in top_queries],
            "top_queries_values": [c for _, c in top_queries],
            "term_len_labels": [f"{n} terms" for n, _ in sorted_term_lens],
            "term_len_values": [c for _, c in sorted_term_lens],
            "rank_labels": [f"Rank #{r}" for r, _ in sorted_ranks],
            "rank_values": [c for _, c in sorted_ranks],
            "hour_labels": [f"{h:02d}:00" for h, _ in sorted_hours],
            "hour_values": [c for _, c in sorted_hours],
            "browser_labels": list(browser_counts.keys()),
            "browser_values": list(browser_counts.values()),
            "device_labels": list(device_counts.keys()),
            "device_values": list(device_counts.values()),
            "method_labels": list(method_counts.keys()),
            "method_values": list(method_counts.values()),
            "sessions_list": clean_sessions,
            "recent_clicks": recent_clicks,
        }