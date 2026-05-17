import requests
import json
import re

headers = {"User-Agent": "Mozilla/5.0"}

base = "https://np-cnotice-wap.eastmoney.com/api/content/ann/rich?art_code=AN202604291821749092&client_source=web"

r = requests.get(base, headers=headers, timeout=30)
d = r.json()
data = d.get("data", {})
print(f"=== 无分页参数 ===")
print(f"page_size: {data.get('page_size')}")
print(f"page_size_ch: {data.get('page_size_ch')}")
print(f"page_size_cht: {data.get('page_size_cht')}")
print(f"page_size_en: {data.get('page_size_en')}")
print(f"is_rich: {data.get('is_rich')}")
print(f"is_rich2: {data.get('is_rich2')}")
nc = data.get("notice_content", "")
print(f"notice_content 长度: {len(nc)}")
print(f"预览: {nc[:300]}")

print(f"\n=== 测试分页 ===")
for pi in range(1, 10):
    url = f"{base}&page_index={pi}"
    r2 = requests.get(url, headers=headers, timeout=10)
    d2 = r2.json()
    data2 = d2.get("data", {})
    if data2 and data2.get("success") != 0:
        nc2 = data2.get("notice_content", "")
        ps = data2.get("page_size", 0)
        print(f"page_index={pi}: success={d2.get('success')}, notice_content={len(nc2)} chars, page_size={ps}")
        if nc2:
            print(f"  预览: {nc2[:200]}")
    else:
        print(f"page_index={pi}: 失败 - {d2.get('error', d2.get('message', ''))}")
    if not nc2 and pi > data.get("page_size", 3) + 1:
        break
