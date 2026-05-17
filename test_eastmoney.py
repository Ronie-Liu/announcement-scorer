import requests
import json
import re

headers = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://np-info.eastmoney.com/wap/notice/?infocode=AN202604291821749092",
}

url = "https://np-cnotice-wap.eastmoney.com/api/content/ann/rich?art_code=AN202604291821749092&client_source=web"
r = requests.get(url, headers=headers, timeout=30)
d = r.json()
print(f"Status: {r.status_code}")
print(f"success: {d.get('success')}")

data = d.get("data", {})
if data:
    print(f"Data keys: {list(data.keys())}")
    content = data.get("content", "")
    title = data.get("notice_title", "") or data.get("title", "")
    print(f"Title: {title[:100]}")
    print(f"Content length: {len(content)}")
    if content:
        clean = re.sub(r'<br\s*/?>', '\n', content, flags=re.IGNORECASE)
        clean = re.sub(r'<[^>]+>', ' ', clean)
        clean = re.sub(r'\s+', ' ', clean).strip()
        print(f"Cleaned: {len(clean)} chars")
        print(f"Preview: {clean[:1500]}")
    else:
        for k, v in data.items():
            if isinstance(v, str) and v:
                print(f"  {k} ({len(v)}): {v[:200]}")
else:
    print(f"Full: {json.dumps(d, ensure_ascii=False)[:1000]}")
