import json
import urllib.parse
import xml.etree.ElementTree as ET
import requests
from typing import Optional
from ddgs import DDGS
from langchain_core.tools import tool

from app.config import BLACKLISTED_STATIC_DOMAINS, PROXY

def search_google_news_rss(query: str, max_results: int = 6) -> list:
    try:
        safe_q = urllib.parse.quote(query.strip())
        rss_url = f"https://news.google.com/rss/search?q={safe_q}&hl=en-US&gl=US&ceid=US:en"
        headers = {'User-Agent': 'Mozilla/5.0'}
        resp = requests.get(rss_url, headers=headers, timeout=10)
        if resp.status_code == 200:
            root = ET.fromstring(resp.content)
            items = root.findall('.//item')
            hits = []
            for item in items[:max_results]:
                title = item.find('title').text if item.find('title') is not None else ""
                link = item.find('link').text if item.find('link') is not None else ""
                source_elem = item.find('source')
                source_name = source_elem.text if source_elem is not None else "Wire"
                pub_date = item.find('pubDate').text if item.find('pubDate') is not None else "Recent"
                hits.append({"title": title, "url": link, "content": f"{title} (Published by {source_name} at {pub_date})"})
            return hits
    except Exception:
        pass
    return []

def call_web_search(query: str, max_results: int = 6) -> tuple[list, Optional[str]]:
    news_hits = search_google_news_rss(query, max_results=max_results)
    clean_hits = [h for h in news_hits if not any(b in h["url"].lower() for b in BLACKLISTED_STATIC_DOMAINS)]
    if clean_hits: 
        return clean_hits, None
        
    try:
        clean_q = query.replace('"', '').replace("'", "").strip()
        with DDGS(proxy=PROXY, timeout=12) as ddgs:
            raw = list(ddgs.text(clean_q, max_results=max_results + 2))
            if raw:
                filtered = [{"title": r.get("title", ""), "url": r.get("href", ""), "content": r.get("body", "")} 
                            for r in raw if not any(b in r.get("href", "").lower() for b in BLACKLISTED_STATIC_DOMAINS)]
                if filtered: 
                    return filtered[:max_results], None
    except Exception as e:
        return [], f"Search Exception: {str(e)[:60]}"
        
    return [], "Zero search results"

@tool
def agent_web_search(query: str) -> str:
    """USE THIS to search the live internet for news or verify claims. Never use full sentences."""
    hits, err = call_web_search(query, max_results=5)
    if err: 
        return json.dumps({"error": err})
    return json.dumps(hits, ensure_ascii=False)