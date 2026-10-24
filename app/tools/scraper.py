import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

def scrape_article_and_links(url: str) -> dict:
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    try:
        resp = requests.get(url, headers=headers, timeout=15, allow_redirects=True)
        if resp.status_code != 200: 
            return {"text": "", "outbound_links": [], "error": f"HTTP {resp.status_code}"}
        
        soup = BeautifulSoup(resp.content, 'html.parser')
        
        meta_refresh = soup.find('meta', attrs={'http-equiv': 'refresh'})
        if meta_refresh:
            content_str = meta_refresh.get('content', '')
            if 'url=' in content_str.lower():
                real_url = content_str.split('url=')[-1].replace("'", "").replace('"', '').strip()
                resp = requests.get(real_url, headers=headers, timeout=15)
                soup = BeautifulSoup(resp.content, 'html.parser')

        paragraphs = [p.get_text().strip() for p in soup.find_all('p') if len(p.get_text().strip()) > 35]
        body_text = "\n".join(paragraphs)[:4500]
        return {"text": body_text, "outbound_links": [], "error": None}
    except Exception as e:
        return {"text": "", "outbound_links": [], "error": str(e)}

@tool
def read_webpage(url: str) -> str:
    """USE THIS to open a specific URL and read its text to verify claims or catch hallucinations."""
    data = scrape_article_and_links(url)
    if data["error"]: 
        return f"Error reading page: {data['error']}"
    return f"TEXT:\n{data['text'][:2000]}"