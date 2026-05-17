import io
import json
import os
import re
import hashlib
from pathlib import Path

import akshare as ak
import requests
import pandas as pd
from fastapi import FastAPI, Query, HTTPException, Request
from fastapi.responses import StreamingResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="上市公司公告查询系统",
    description="通过 akshare 获取上市公司指定时间段内的公告信息，支持 Web 页面、API 调用及大模型智能评分。",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path("data/users")
SCORES_DIR = Path("data/scores")
DATA_DIR.mkdir(parents=True, exist_ok=True)
SCORES_DIR.mkdir(parents=True, exist_ok=True)

PRESET_PROVIDERS = {
    "deepseek": {
        "name": "DeepSeek V4",
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-v4-pro",
        "support_thinking": True,
        "support_agent": True,
        "agent_base_url": "https://api.deepseek.com/anthropic",
    },
    "qwen": {
        "name": "通义千问（免费额度）",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
        "support_thinking": False,
        "support_agent": False,
    },
    "zhipu": {
        "name": "智谱GLM（免费额度）",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4-flash",
        "support_thinking": False,
        "support_agent": False,
    },
    "moonshot": {
        "name": "Moonshot/Kimi（免费额度）",
        "base_url": "https://api.moonshot.cn/v1",
        "default_model": "moonshot-v1-8k",
        "support_thinking": False,
        "support_agent": False,
    },
    "custom": {
        "name": "自定义",
        "base_url": "",
        "default_model": "",
        "support_thinking": False,
        "support_agent": False,
    },
}

FRAMEWORK_MD = Path("framework.md").read_text(encoding="utf-8")
FRAMEWORK_MD = FRAMEWORK_MD.replace("{", "{{").replace("}", "}}")

DEFAULT_FRAMEWORK: dict = {
    "weights": {
        "dim1_event_nature": 30,
        "dim2_surprise": 25,
        "dim3_financial": 20,
        "dim4_moat": 15,
        "dim5_market": 10,
    },
}


# ============ 用户持久化 ============

def _user_file(username: str) -> Path:
    return DATA_DIR / f"{username}.json"


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def load_user_data(username: str) -> dict:
    fp = _user_file(username)
    if fp.exists():
        return json.loads(fp.read_text(encoding="utf-8"))
    return {}


def save_user_data(username: str, data: dict):
    fp = _user_file(username)
    fp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_llm_config(username: str) -> dict:
    data = load_user_data(username)
    cfg = data.get("llm_config", {})
    return {
        "provider": cfg.get("provider", "deepseek"),
        "api_key": cfg.get("api_key", ""),
        "base_url": cfg.get("base_url", "https://api.deepseek.com"),
        "model": cfg.get("model", "deepseek-v4-pro"),
        "temperature": cfg.get("temperature", 0.3),
        "max_tokens": cfg.get("max_tokens", 4096),
        "provider_mode": cfg.get("provider_mode", "standard"),
        "enable_thinking": cfg.get("enable_thinking", True),
        "reasoning_effort": cfg.get("reasoning_effort", "high"),
    }


def get_framework(username: str) -> dict:
    data = load_user_data(username)
    return data.get("scoring_framework", dict(DEFAULT_FRAMEWORK))


def get_user_prompt(username: str) -> str:
    data = load_user_data(username)
    return data.get("user_prompt", "")


# ============ Prompt 构建 ============

def build_scoring_prompt(announcement: dict, framework: dict, extra_prompt: str) -> str:
    w = framework.get("weights", DEFAULT_FRAMEWORK["weights"])
    w1 = w.get("dim1_event_nature", 30)
    w2 = w.get("dim2_surprise", 25)
    w3 = w.get("dim3_financial", w.get("dim3_financial_impact", 20))
    w4 = w.get("dim4_moat", w.get("dim4_market_sentiment", 15))
    w5 = w.get("dim5_market", 10)

    prompt = f"""## 公告信息
- 股票代码：{announcement.get('stock_code', '')}
- 公司名称：{announcement.get('company_name', '')}
- 公告标题：{announcement.get('title', '')}
- 公告类型：{announcement.get('notice_type', '')}
- 公告日期：{announcement.get('notice_date', '')}

---
{FRAMEWORK_MD}
---

"""
    if extra_prompt:
        prompt += f"## 用户额外要求\n{extra_prompt}\n\n"

    prompt += f"""## 当前权重
维度1（叙事）={w1}% | 维度2（预期差）={w2}% | 维度3（量化+质量）={w3}% | 维度4（护城河）={w4}% | 维度5（市场环境）={w5}%

## 输出要求
请严格按照以下JSON格式输出评分结果，不要输出其他内容：
```json
{{
  "prefilter_passed": true,
  "prefilter_notes": "",
  "dim1_score": 0,
  "dim1_reason": "",
  "dim1_3p_level": "Probable/Plausible/Possible",
  "dim1_3p_multiplier": 1.0,
  "dim2_score": 0,
  "dim2_reason": "",
  "dim2_method": "first/second/third/none",
  "dim3a_quant_score": 0,
  "dim3b_quality_multiplier": 1.0,
  "dim3b_signals": {{"ocf_to_netprofit": "green", "ar_to_revenue": "green", "inventory_to_sales": "green", "deducted_to_parent": "green", "gross_margin_trend": "green"}},
  "dim3_score": 0,
  "dim3_reason": "",
  "dim4_score": 0,
  "dim4_reason": "",
  "dim4_moat_type": "",
  "dim5_score": 0,
  "dim5_reason": "",
  "match_multiplier": 1.0,
  "match_reason": "",
  "composite_score": 0,
  "confidence": 80,
  "confidence_level": "高/中/低/极低",
  "risk_warnings": "",
  "summary": ""
}}
```"""
    return prompt


# ============ URL抓取 ============

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def _extract_eastmoney_ids(url: str):
    m = re.search(r'/notices/detail/(\d+)/(AN\d+)', url)
    if m:
        return m.group(1), m.group(2)
    return None, None


def _fetch_eastmoney_ann_content(ann_id: str, timeout: int = 30) -> tuple:
    base_url = f"https://np-cnotice-wap.eastmoney.com/api/content/ann/rich?art_code={ann_id}&client_source=web"
    print(f"[东方财富API] 尝试获取公告内容: {base_url}")
    try:
        resp = requests.get(base_url, headers=HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return "", f"API_HTTP_{resp.status_code}"
        data = resp.json()
        if data.get("success") != 1 or not data.get("data"):
            print(f"[东方财富API] 响应异常: {json.dumps(data, ensure_ascii=False)[:300]}")
            return "", "api_empty"

        d = data["data"]
        title = d.get("notice_title", "")
        page_size = d.get("page_size", 1)
        page_size = int(page_size) if page_size else 1
        print(f"[东方财富API] 标题: {title} | 共 {page_size} 页")

        all_pages = []
        for pi in range(1, page_size + 1):
            if pi == 1:
                page_html = d.get("notice_content", "")
            else:
                page_url = f"{base_url}&page_index={pi}"
                try:
                    pr = requests.get(page_url, headers=HEADERS, timeout=timeout // 2)
                    if pr.status_code == 200:
                        pd_data = pr.json()
                        if pd_data.get("success") == 1 and pd_data.get("data"):
                            page_html = pd_data["data"].get("notice_content", "")
                        else:
                            page_html = ""
                    else:
                        page_html = ""
                except Exception:
                    page_html = ""

            if page_html:
                page_text = re.sub(r'<br\s*/?>', '\n', page_html, flags=re.IGNORECASE)
                page_text = re.sub(r'<[^>]+>', ' ', page_text)
                page_text = re.sub(r'\s+', ' ', page_text).strip()
                all_pages.append(page_text)
                print(f"[东方财富API] 第{pi}页: {len(page_text)} 字符")

        content = "\n--- 第{}页 ---\n".format("{}").join(
            f"--- 第{i+1}页 ---\n{t}" for i, t in enumerate(all_pages)
        )
        content = content.strip()
        print(f"[东方财富API] 总计 {len(all_pages)} 页 | {len(content)} 字符")
        if len(content) > 30000:
            content = content[:30000] + "...(内容已截断)"
        return content, "ok"
    except Exception as e:
        print(f"[东方财富API] 失败: {e}")
        return "", f"api_error: {e}"


def _fetch_pdf_text(pdf_url: str, timeout: int = 30) -> tuple:
    print(f"[PDF下载] 尝试下载: {pdf_url}")
    try:
        resp = requests.get(pdf_url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        if resp.status_code != 200:
            return f"[PDF下载失败: HTTP {resp.status_code}]", f"pdf_http_{resp.status_code}"
        ct = resp.headers.get("Content-Type", "").lower()
        if "pdf" not in ct and not pdf_url.lower().endswith(".pdf"):
            print(f"[PDF下载] 非PDF内容类型: {ct}")
            if "html" in ct:
                raw = re.sub(r'<[^>]+>', ' ', resp.text)
                raw = re.sub(r'\s+', ' ', raw).strip()
                return raw[:30000] if raw else "[PDF页面内容为空]", "ok"
        try:
            import pdfplumber
            pdf_file = io.BytesIO(resp.content)
            pages_text = []
            with pdfplumber.open(pdf_file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        pages_text.append(page_text)
            content = "\n\n".join(pages_text)
            if content.strip():
                print(f"[PDF解析] 成功，共 {len(pages_text)} 页，长度: {len(content)} 字符")
                if len(content) > 30000:
                    content = content[:30000] + "...(内容已截断)"
                return content, "ok"
            else:
                return "[PDF文件内容为空或无法提取文本]", "pdf_empty"
        except ImportError:
            return "[PDF解析需要安装pdfplumber: pip install pdfplumber]", "pdf_no_lib"
    except Exception as e:
        print(f"[PDF解析] 失败: {e}")
        return f"[PDF解析失败: {e}]", f"pdf_error: {e}"


def _fetch_generic_html(url: str, timeout: int = 30) -> tuple:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        status_code = resp.status_code
        ct = resp.headers.get("Content-Type", "").lower()
        real_url = resp.url if hasattr(resp, "url") else url
        print(f"[URL抓取] HTTP {status_code} | {real_url} | ct={ct[:60]}")

        if status_code != 200:
            return f"[HTTP状态码: {status_code}]", f"HTTP_{status_code}"

        if "pdf" in ct:
            return _fetch_pdf_text(real_url, timeout)

        raw_text = resp.text
        if raw_text:
            raw_text = re.sub(r'<script[^>]*>.*?</script>', '', raw_text, flags=re.DOTALL | re.IGNORECASE)
            raw_text = re.sub(r'<style[^>]*>.*?</style>', '', raw_text, flags=re.DOTALL | re.IGNORECASE)
            raw_text = re.sub(r'<[^>]+>', ' ', raw_text)
            raw_text = re.sub(r'\s+', ' ', raw_text).strip()
        if not raw_text:
            return "[公告页面内容为空]", "empty"
        if len(raw_text) > 30000:
            raw_text = raw_text[:30000] + "...(内容已截断)"
        return raw_text, "ok"
    except Exception as e:
        print(f"[URL抓取失败] {url} → {e}")
        return f"[无法获取: {e}]", f"error: {e}"


def fetch_url_text(url: str, timeout: int = 30) -> tuple:
    if "data.eastmoney.com/notices/detail" in url:
        stock_code, ann_id = _extract_eastmoney_ids(url)
        if ann_id:
            print(f"[东方财富] 检测到东方财富公告页 | ann_id={ann_id} | stock_code={stock_code}")

            content, status = _fetch_eastmoney_ann_content(ann_id, timeout)
            if content:
                return content, status

            print(f"[东方财富] 文本API无内容，尝试获取PDF...")
            try:
                api_url = f"https://np-cnotice-wap.eastmoney.com/api/content/ann/rich?art_code={ann_id}&client_source=web"
                resp = requests.get(api_url, headers=HEADERS, timeout=timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("success") == 1 and data.get("data"):
                        pdf_link = data["data"].get("attach_url", "")
                        if pdf_link:
                            if not pdf_link.startswith("http"):
                                pdf_link = "https:" + pdf_link if pdf_link.startswith("//") else pdf_link
                            print(f"[东方财富] PDF链接: {pdf_link}")
                            return _fetch_pdf_text(pdf_link, timeout)
            except Exception as e:
                print(f"[东方财富] PDF API失败: {e}")

            return "[东方财富公告页无法提取内容，请尝试在浏览器中打开后复制]", "eastmoney_empty"

    return _fetch_generic_html(url, timeout)


# ============ LLM调用 ============

def _call_llm_openai(messages: list, llm_config: dict) -> tuple:
    try:
        from openai import OpenAI
    except ImportError:
        raise HTTPException(status_code=500, detail="请安装 openai 库: pip install openai")

    base_url = llm_config["base_url"].rstrip("/")
    print(f"[LLM-OpenAI] base_url={base_url} | model={llm_config['model']} | messages_count={len(messages)}")

    client = OpenAI(
        api_key=llm_config["api_key"],
        base_url=base_url,
        timeout=180,
    )

    create_kwargs = {
        "model": llm_config["model"],
        "messages": messages,
        "temperature": llm_config.get("temperature", 0.3),
        "max_tokens": llm_config.get("max_tokens", 4096),
    }

    if llm_config.get("enable_thinking"):
        extra = {"thinking": {"type": "enabled"}}
        if llm_config.get("reasoning_effort"):
            extra["reasoning_effort"] = llm_config["reasoning_effort"]
        create_kwargs["extra_body"] = extra
        print(f"[LLM-OpenAI] thinking=enabled | reasoning_effort={llm_config.get('reasoning_effort')}")

    resp = client.chat.completions.create(**create_kwargs)

    content = resp.choices[0].message.content or ""
    content = content.strip()
    usage = ""
    if hasattr(resp, "usage") and resp.usage:
        usage = f"prompt_tokens={resp.usage.prompt_tokens}, completion_tokens={resp.usage.completion_tokens}"
    print(f"[LLM-OpenAI] tokens: {usage} | 返回长度: {len(content)} 字符")
    return content, None


def _call_llm_anthropic(messages: list, llm_config: dict) -> tuple:
    agent_base = llm_config.get("agent_base_url", "https://api.deepseek.com/anthropic").rstrip("/")
    api_endpoint = f"{agent_base}/v1/messages"
    api_key = llm_config["api_key"]
    model = llm_config["model"]

    system_prompt = None
    user_messages = []
    for m in messages:
        if m["role"] == "system":
            system_prompt = m["content"]
        else:
            user_messages.append({"role": "user", "content": m["content"]})

    if len(user_messages) > 1:
        combined = "\n\n".join([m["content"] for m in user_messages])
        user_messages = [{"role": "user", "content": combined}]

    body = {
        "model": model,
        "max_tokens": llm_config.get("max_tokens", 4096),
        "messages": user_messages,
    }
    if system_prompt:
        body["system"] = system_prompt

    req_headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    print(f"[LLM-Anthropic] endpoint={api_endpoint} | model={model} | messages_count={len(messages)}")

    try:
        resp = requests.post(api_endpoint, headers=req_headers, json=body, timeout=180)
        print(f"[LLM-Anthropic] HTTP {resp.status_code}")

        if resp.status_code != 200:
            err_text = resp.text[:500]
            print(f"[LLM-Anthropic] 错误响应: {err_text}")
            return "", f"Anthropic API错误: HTTP {resp.status_code} - {err_text[:200]}"

        data = resp.json()
        content = ""
        if "content" in data:
            for block in data.get("content", []):
                if block.get("type") == "text":
                    content += block.get("text", "")

        if not content and "message" in data:
            content = data["message"].get("content", "")

        print(f"[LLM-Anthropic] 返回长度: {len(content)} 字符")
        content = content.strip()
        return content, None

    except requests.exceptions.Timeout:
        return "", "Anthropic API超时"
    except Exception as e:
        print(f"[LLM-Anthropic] 异常: {e}")
        import traceback
        return "", f"Anthropic API错误: {str(e)}"


def call_llm(messages: list, llm_config: dict) -> tuple:
    provider_mode = llm_config.get("provider_mode", "standard")

    if provider_mode == "agent":
        print(f"[LLM调用] Agent模式 (Anthropic API)")
        return _call_llm_anthropic(messages, llm_config)
    else:
        print(f"[LLM调用] 标准模式 (OpenAI API)")
        return _call_llm_openai(messages, llm_config)


# ============ JSON解析 ============

def parse_score_response(text: str) -> dict:
    original = text
    parsed_ok = True
    json_found = None

    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if json_match:
        json_found = json_match.group(1).strip()
        text = json_found
    else:
        brace_match = re.search(r'\{[\s\S]*\}', text)
        if brace_match:
            json_found = brace_match.group(0)
            text = json_found

    try:
        result = json.loads(text)
    except json.JSONDecodeError as e:
        parsed_ok = False
        print(f"[JSON解析失败] 错误: {e}")
        print(f"[JSON解析失败] 尝试解析的文本: {text[:300]}")
        result = {}

    int_keys = [
        "dim1_score", "dim2_score", "dim3_score", "dim4_score", "dim5_score",
        "composite_score", "confidence",
    ]
    for key in int_keys:
        try:
            result[key] = int(round(float(result.get(key, 0))))
        except (ValueError, TypeError, KeyError):
            result[key] = 0

    float_keys = ["dim1_3p_multiplier", "dim3b_quality_multiplier", "match_multiplier"]
    for key in float_keys:
        try:
            result[key] = round(float(result.get(key, 1.0)), 2)
        except (ValueError, TypeError):
            result[key] = 1.0

    result.setdefault("prefilter_passed", True)
    result.setdefault("dim1_3p_level", "")
    result.setdefault("dim2_method", "")
    result.setdefault("dim3a_quant_score", 0)
    result.setdefault("dim3b_signals", {})
    result.setdefault("dim4_moat_type", "")
    result.setdefault("confidence_level", "")
    result.setdefault("match_reason", "")

    result["_parsed_ok"] = parsed_ok
    result["_json_extracted"] = json_found
    result["_raw_response"] = original[:2000] if original else ""
    return result


# ============ Pydantic Models ============

class LoginRequest(BaseModel):
    username: str
    password: str


class LLMConfigRequest(BaseModel):
    provider: str = "deepseek"
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    temperature: float = 0.3
    max_tokens: int = 4096
    provider_mode: str = "standard"
    agent_base_url: str = ""
    enable_thinking: bool = True
    reasoning_effort: str = "high"


class ScoreRequest(BaseModel):
    announcements: list


class FrameworkRequest(BaseModel):
    framework: dict


class PromptRequest(BaseModel):
    prompt: str


# ============ API 路由 ============

@app.post("/api/login")
def login(req: LoginRequest):
    username = req.username.strip()
    password = req.password.strip()

    if not username or not password:
        raise HTTPException(status_code=400, detail="用户名和密码不能为空")

    data = load_user_data(username)

    if not data:
        data = {
            "password_hash": _hash_password(password),
            "llm_config": {
                "provider": "deepseek",
                "api_key": "",
                "base_url": "https://api.deepseek.com",
                "model": "deepseek-v4-pro",
                "temperature": 0.3,
                "max_tokens": 4096,
                "provider_mode": "standard",
                "agent_base_url": "https://api.deepseek.com/anthropic",
                "enable_thinking": True,
                "reasoning_effort": "high",
            },
            "scoring_framework": dict(DEFAULT_FRAMEWORK),
            "user_prompt": "",
        }
        save_user_data(username, data)
        return {"status": "registered", "username": username, "message": "账号已创建并登录"}

    if data["password_hash"] != _hash_password(password):
        raise HTTPException(status_code=401, detail="密码错误")

    return {"status": "ok", "username": username, "message": "登录成功"}


@app.post("/api/user/check")
def check_user(req: LoginRequest):
    username = req.username.strip()
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")
    if data["password_hash"] != _hash_password(req.password.strip()):
        raise HTTPException(status_code=401, detail="密码错误")
    return {"status": "ok"}


@app.get("/api/announcements")
def get_announcements(
    security: str = Query(..., description="企业代码，如 002553"),
    symbol: str = Query("全部", description="公告类型，默认全部"),
    begin_date: str = Query(..., description="起始日期，格式 YYYYMMDD，如 20250401"),
    end_date: str = Query(..., description="结束日期，格式 YYYYMMDD，如 20260101"),
    sort_order: str = Query("desc", description="排序方式，desc=日期降序，asc=日期升序"),
    username: str = Query("", description="用户名，用于加载已保存的评分"),
):
    try:
        df = ak.stock_individual_notice_report(
            security=security,
            symbol=symbol,
            begin_date=begin_date,
            end_date=end_date,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取公告数据失败: {str(e)}")

    if df is None or df.empty:
        return {"total": 0, "data": []}

    columns_map = {
        "代码": "stock_code",
        "名称": "company_name",
        "公告标题": "title",
        "公告类型": "notice_type",
        "公告日期": "notice_date",
        "网址": "url",
    }

    df = df.rename(columns=columns_map)

    if "notice_date" in df.columns:
        ascending = sort_order.lower() == "asc"
        df = df.sort_values(by="notice_date", ascending=ascending)

    records = df.to_dict(orient="records")

    saved_scores = {}
    if username:
        saved_scores = load_scores(username, security)

    for r in records:
        for k, v in r.items():
            if isinstance(v, float) and k != "stock_code":
                r[k] = str(v)
            if pd.isna(v):
                r[k] = ""
        url = r.get("url", "")
        if url and url in saved_scores:
            sd = saved_scores[url]
            r["score"] = sd.get("composite_score")
            r["_score_detail"] = sd
        else:
            r["score"] = None

    return {"total": len(records), "data": records}


@app.get("/api/announcements/export")
def export_announcements(
    security: str = Query(..., description="企业代码，如 002553"),
    symbol: str = Query("全部", description="公告类型，默认全部"),
    begin_date: str = Query(..., description="起始日期，格式 YYYYMMDD"),
    end_date: str = Query(..., description="结束日期，格式 YYYYMMDD"),
    fmt: str = Query("csv", description="导出格式，csv 或 xlsx"),
    sort_order: str = Query("desc", description="排序方式"),
):
    try:
        df = ak.stock_individual_notice_report(
            security=security,
            symbol=symbol,
            begin_date=begin_date,
            end_date=end_date,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取公告数据失败: {str(e)}")

    if df is None or df.empty:
        raise HTTPException(status_code=404, detail="未查询到公告数据")

    if "notice_date" in df.columns:
        ascending = sort_order.lower() == "asc"
        df = df.sort_values(by="公告日期" if "公告日期" in df.columns else "notice_date", ascending=ascending)

    if fmt == "csv":
        output = io.StringIO()
        df.to_csv(output, index=False, encoding="utf-8-sig")
        output.seek(0)
        filename = f"announcements_{security}_{begin_date}_{end_date}.csv"
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv; charset=utf-8-sig",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )
    elif fmt == "xlsx":
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="公告列表")
        output.seek(0)
        filename = f"announcements_{security}_{begin_date}_{end_date}.xlsx"
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )
    else:
        raise HTTPException(status_code=400, detail="不支持的导出格式，仅支持 csv 或 xlsx")


@app.get("/api/llm/providers")
def get_llm_providers():
    return PRESET_PROVIDERS


@app.post("/api/llm/config")
def save_llm_config(req: LLMConfigRequest, username: str = Query(...)):
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")
    data["llm_config"] = req.model_dump()
    save_user_data(username, data)
    return {"status": "ok", "config": data["llm_config"]}


@app.get("/api/llm/config")
def get_llm_config(username: str = Query(...)):
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")
    return data.get("llm_config", {})


@app.post("/api/framework")
def save_framework(req: FrameworkRequest, username: str = Query(...)):
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")
    data["scoring_framework"] = req.framework
    save_user_data(username, data)
    return {"status": "ok"}


@app.get("/api/framework")
def get_framework_api(username: str = Query(...)):
    return get_framework(username)


@app.post("/api/prompt")
def save_prompt(req: PromptRequest, username: str = Query(...)):
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")
    data["user_prompt"] = req.prompt
    save_user_data(username, data)
    return {"status": "ok"}


@app.get("/api/prompt")
def get_prompt(username: str = Query(...)):
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")
    return {"prompt": data.get("user_prompt", "")}


@app.post("/api/llm/score")
def score_announcements(req: ScoreRequest, username: str = Query(...)):
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")

    llm_config = data.get("llm_config", {})
    if not llm_config.get("api_key"):
        raise HTTPException(status_code=400, detail="请先配置大模型 API Key")

    framework = data.get("scoring_framework", dict(DEFAULT_FRAMEWORK))
    user_prompt = data.get("user_prompt", "")

    announcements = req.announcements
    if not announcements:
        raise HTTPException(status_code=400, detail="请选择至少一条公告")

    total = len(announcements)

    print(f"\n{'='*60}")
    print(f"[评分开始] 用户名: {username} | 共 {total} 条公告")
    print(f"[LLM配置] provider={llm_config['provider']} | model={llm_config['model']} | mode={llm_config.get('provider_mode', 'standard')}")
    print(f"{'='*60}")

    def generate():
        ok_count = 0
        fail_count = 0
        for i, ann in enumerate(announcements):
            print(f"\n--- 第 {i+1}/{total} 条: {ann.get('title', '')[:60]} ---")
            url = ann.get("url", "")
            content_text = ""
            url_status = "no_url"

            if url:
                content_text, url_status = fetch_url_text(url)
                print(f"[URL抓取] 状态: {url_status} | 内容长度: {len(content_text)} 字符")

            scoring_prompt = build_scoring_prompt(ann, framework, user_prompt)
            user_message = scoring_prompt
            if content_text:
                user_message += f"\n\n## 公告原文内容（供参考）\n{content_text}"

            messages = [
                {"role": "system", "content": "你是一位资深的A股市场分析师，擅长对上市公司公告进行量化评分。请严格按照JSON格式输出评分结果。"},
                {"role": "user", "content": user_message},
            ]

            try:
                llm_response, llm_error = call_llm(messages, llm_config)
                if llm_error:
                    raise Exception(llm_error)

                parsed = parse_score_response(llm_response)
                parsed["index"] = i
                parsed["title"] = ann.get("title", "")
                parsed["_url_status"] = url_status
                parsed["_url_content_length"] = len(content_text) if content_text else 0
                parsed["_prompt_length"] = len(user_message)
                parsed["_prompt_preview"] = scoring_prompt[:500] + ("..." if len(scoring_prompt) > 500 else "")
                print(f"[评分完成] 综合得分: {parsed.get('composite_score')} | 解析状态: {parsed.get('_parsed_ok')}")
                ok_count += 1
                yield f"data: {json.dumps(parsed, ensure_ascii=False)}\n\n"
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                print(f"[评分异常] 第{i+1}条公告评分失败:")
                print(tb)
                fail_count += 1
                err_result = {
                    "index": i,
                    "title": ann.get("title", ""),
                    "prefilter_passed": False,
                    "dim1_score": 0, "dim1_reason": f"评分失败: {str(e)[:40]}",
                    "dim2_score": 0, "dim2_reason": "",
                    "dim3_score": 0, "dim3_reason": "",
                    "dim4_score": 0, "dim4_reason": "",
                    "dim5_score": 0, "dim5_reason": "",
                    "match_multiplier": 1.0, "match_reason": "",
                    "composite_score": 0, "summary": f"评分出错: {str(e)[:60]}",
                    "confidence": 0, "confidence_level": "低",
                    "risk_warnings": str(e)[:200],
                    "_parsed_ok": False,
                    "_raw_response": "",
                    "_url_status": url_status,
                    "_url_content_length": len(content_text) if content_text else 0,
                    "_prompt_length": len(user_message),
                    "_prompt_preview": scoring_prompt[:500] + ("..." if len(scoring_prompt) > 500 else ""),
                    "_error": f"{str(e)[:500]}\n\n{tb[:800]}",
                }
                yield f"data: {json.dumps(err_result, ensure_ascii=False)}\n\n"

        print(f"\n{'='*60}")
        print(f"[评分结束] 成功: {ok_count} | 失败: {fail_count}")
        print(f"{'='*60}\n")
        yield f"data: {json.dumps({'done': True, 'ok_count': ok_count, 'fail_count': fail_count}, ensure_ascii=False)}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ============ 评分持久化 ============

def _get_score_file(username: str, security: str) -> Path:
    safe_user = re.sub(r'[<>:"/\\|?*]', '_', username)
    safe_code = re.sub(r'[<>:"/\\|?*]', '_', security)
    return SCORES_DIR / f"{safe_user}_{safe_code}.json"


def load_scores(username: str, security: str) -> dict:
    fp = _get_score_file(username, security)
    if fp.exists():
        try:
            return json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_scores(username: str, security: str, scores: dict):
    fp = _get_score_file(username, security)
    fp.write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")


class SaveScoresRequest(BaseModel):
    security: str
    scores: dict


@app.post("/api/scores")
def save_scores_api(req: SaveScoresRequest, username: str = Query(...)):
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")
    save_scores(username, req.security, req.scores)
    return {"status": "ok"}


@app.get("/api/scores")
def load_scores_api(
    security: str = Query(..., description="企业代码"),
    username: str = Query(...),
):
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")
    return load_scores(username, security)


@app.get("/api/trend")
def trend_api(
    security: str = Query(..., description="企业代码"),
    begin_date: str = Query(..., description="起始日期 YYYYMMDD"),
    end_date: str = Query(..., description="结束日期 YYYYMMDD"),
    username: str = Query(...),
):
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")

    all_scores = load_scores(username, security)
    trend = []

    try:
        df = ak.stock_individual_notice_report(
            security=security,
            symbol="全部",
            begin_date=begin_date,
            end_date=end_date,
        )
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                url = str(row.get("网址", ""))
                title = str(row.get("公告标题", ""))
                notice_date = str(row.get("公告日期", ""))
                notice_type = str(row.get("公告类型", ""))
                score_data = all_scores.get(url)
                if score_data:
                    trend.append({
                        "notice_date": notice_date,
                        "title": title[:100],
                        "notice_type": notice_type,
                        "url": url,
                        "composite_score": score_data.get("composite_score", 0),
                        "confidence": score_data.get("confidence", 0),
                        "confidence_level": score_data.get("confidence_level", ""),
                        "summary": (score_data.get("summary", "") or "")[:200],
                    })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取趋势数据失败: {str(e)}")

    trend.sort(key=lambda x: x["notice_date"])
    return {"trend": trend}


# ============ Agent工具 ============

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": "抓取指定URL的网页内容，返回纯文本。用于获取公告原文、新闻等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "要抓取的网页URL"}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "download_and_parse_pdf",
            "description": "下载PDF文件并解析为文本。用于处理PDF格式的公告。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "PDF文件的URL"}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_announcement_by_id",
            "description": "根据公告ID在东方财富获取公告详细内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "ann_id": {"type": "string", "description": "公告ID，如：AN202604291821749092"}
                },
                "required": ["ann_id"]
            }
        }
    },
]


def _execute_tool(tool_name: str, tool_args: dict) -> str:
    print(f"[Agent工具] 执行 {tool_name}({json.dumps(tool_args, ensure_ascii=False)})")
    try:
        if tool_name == "fetch_webpage":
            url = tool_args.get("url", "")
            if not url:
                return "错误：未提供URL"
            text, status = _fetch_generic_html(url)
            return f"状态: {status}\n内容长度: {len(text)} 字符\n\n{text[:8000]}"

        elif tool_name == "download_and_parse_pdf":
            url = tool_args.get("url", "")
            if not url:
                return "错误：未提供PDF URL"
            text, status = _fetch_pdf_text(url)
            return f"状态: {status}\n内容长度: {len(text)} 字符\n\n{text[:8000]}"

        elif tool_name == "search_announcement_by_id":
            ann_id = tool_args.get("ann_id", "")
            if not ann_id:
                return "错误：未提供公告ID"
            text, status = _fetch_eastmoney_ann_content(ann_id)
            if not text:
                api_url = f"https://np-cnotice-wap.eastmoney.com/api/content/ann/rich?art_code={ann_id}&client_source=web"
                try:
                    resp = requests.get(api_url, headers=HEADERS, timeout=30)
                    if resp.status_code == 200:
                        data = resp.json()
                        if data.get("success") == 1 and data.get("data"):
                            pdf_link = data["data"].get("attach_url", "")
                            if pdf_link:
                                if not pdf_link.startswith("http"):
                                    pdf_link = "https:" + pdf_link if pdf_link.startswith("//") else pdf_link
                                text, status = _fetch_pdf_text(pdf_link)
                except Exception as e:
                    return f"获取公告失败: {e}"
                if not text:
                    return "无法获取该公告的内容"
            return f"状态: {status}\n内容长度: {len(text)} 字符\n\n{text[:8000]}"

        else:
            return f"未知工具: {tool_name}"
    except Exception as e:
        return f"工具执行错误: {e}"


class AgentChatRequest(BaseModel):
    message: str
    history: list = []


@app.post("/api/agent/chat")
def agent_chat(req: AgentChatRequest, username: str = Query(...)):
    data = load_user_data(username)
    if not data:
        raise HTTPException(status_code=404, detail="用户不存在")

    llm_config = data.get("llm_config", {})
    if not llm_config.get("api_key"):
        raise HTTPException(status_code=400, detail="请先配置大模型 API Key")

    messages = [
        {"role": "system", "content": "你是一个能干的AI助手，可以自主调用工具来获取信息。当用户给你一个公告链接或公告ID时，请主动使用 search_announcement_by_id（传入ann_id如AN202604291821749092）来获取公告全文，不要只回复说你会去获取。获取到内容后分析总结。使用中文回复。"}
    ]
    for h in req.history:
        messages.append(h)
    messages.append({"role": "user", "content": req.message})

    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=llm_config["api_key"],
            base_url=llm_config["base_url"].rstrip("/"),
            timeout=180,
        )

        for _ in range(5):
            create_kwargs = {
                "model": llm_config["model"],
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 4096,
                "tools": AGENT_TOOLS,
                "tool_choice": "auto",
            }
            resp = client.chat.completions.create(**create_kwargs)
            msg = resp.choices[0].message

            if msg.tool_calls:
                messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]})

                for tc in msg.tool_calls:
                    try:
                        tool_args = json.loads(tc.function.arguments)
                    except Exception:
                        tool_args = {}
                    result = _execute_tool(tc.function.name, tool_args)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                continue
            else:
                content = msg.content or ""
                messages.append({"role": "assistant", "content": content})
                return {"reply": content, "history": messages[1:]}

        return {"reply": "已达到最大工具调用次数，请重新提问。", "history": req.history}

    except Exception as e:
        import traceback
        return {"reply": f"调用失败: {str(e)}", "history": req.history}


# ============ 页面入口 ============

@app.get("/")
def serve_index():
    return FileResponse("static/index.html")


@app.get("/config")
def serve_config():
    return FileResponse("static/index.html")


@app.get("/framework")
def serve_framework():
    return FileResponse("static/index.html")


@app.get("/agent")
def serve_agent():
    return FileResponse("static/index.html")


try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
except Exception:
    pass
