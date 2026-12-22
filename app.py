"""SEPA 選股助理：Gradio 即時問答版（Render 免費方案／Colab 共用）。

Render：環境變數 SITE_URL（主網站網址）、GROQ_API_KEY；服務啟動（含休眠後喚醒）時讀取主網站最新資料。

資料由使用者電腦每天執行 `python run.py publish` 產生並上傳到 data/：
- snapshot.csv：當日全部普通股的衍生指標、等級與程式評分
- pages/<代號>.md：追蹤中個股的 Wiki 頁（程式數字＋Claude 整理的新聞與分析）
- rules.md：規則摘要；meta.json：日期、大盤狀態、篩選漏斗
AI 問答與「AI 觀點」使用 Groq API（金鑰放在 Space 的 Secret：GROQ_API_KEY）。
學術專題、非投資建議。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import gradio as gr
import pandas as pd
import requests

DATA = Path(os.environ.get("SEPA_DATA", "data"))
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_QUESTIONS = 20          # 每個瀏覽工作階段最多提問次數
DISCLAIMER = "⚠️ **學術專題、非投資建議。** 本網站是成大資工「生成式 AI」課程期末專題，所有內容只用來展示篩選方法，不構成任何買賣建議。"

TIERS = ["準備買進", "密切留意", "觀察"]



# ---------------------------------------------------------------- 資料
def _read(name: str, as_json: bool = True):
    """讀主網站（HF 靜態 Space）公布的資料；有設 SITE_URL 就從網路讀，否則讀本機 data/。"""
    site = os.environ.get("SITE_URL", "").rstrip("/")
    if site:
        r = requests.get(f"{site}/data/{name}", timeout=60)
        if r.status_code == 404:
            return {} if as_json else ""
        r.raise_for_status()
        r.encoding = "utf-8"
        return r.json() if as_json else r.text
    f = DATA / name
    if not f.exists():
        return {} if as_json else ""
    return json.loads(f.read_text(encoding="utf-8")) if as_json else f.read_text(encoding="utf-8")


def load():
    meta = _read("meta.json")
    snap = pd.DataFrame(_read("snapshot.json"))
    snap["stock_id"] = snap["stock_id"].astype(str)
    return meta, snap, _read("rules.md", as_json=False), _read("pages.json"), _read("ai_views.json")


META, SNAP, RULES, PAGES, AI_VIEWS = load()
SNAP["label"] = SNAP["stock_id"] + " " + SNAP["name"]
TIER_ORDER = {t: i for i, t in enumerate(TIERS)}
SNAP["_o"] = SNAP["tier_label"].map(TIER_ORDER).fillna(9)
SNAP = SNAP.sort_values(["_o", "score", "rs_rating"], ascending=[True, False, False]).drop(columns="_o")
INDUSTRIES = ["全部"] + sorted(SNAP["industry"].dropna().unique().tolist())
_F = META["funnel"]  # 範圍選項與篩選漏斗一一對應
VIEW_CHOICES = [(f"全部普通股（{_F['all']}）", "all"), (f"→ 股票池（{_F['pool']}）", "pool"),
                (f"→ 趨勢樣板與 RS（{_F['trend']}）", "trend"), (f"→ 基本面＝三級名單（{_F['fund']}）", "fund"),
                (f"　準備買進（{_F['準備買進']}）", "準備買進"), (f"　密切留意（{_F['密切留意']}）", "密切留意"),
                (f"　觀察（{_F['觀察']}）", "觀察")]
LABELS = SNAP["label"].tolist()


def _pct(v, signed=False):
    if pd.isna(v):
        return "-"
    return f"{v:+.0%}" if signed else f"{v:.0%}"


def _ok(v):
    if pd.isna(v):
        return "－（未評估）"
    return "✅" if bool(v) else "❌"


def header_md() -> str:
    m, f = META["market"], META["funnel"]
    state = "-" if m.get("ok") is None else ("正常" if m["ok"] else "偏弱")
    return (
        f"# 📈 SEPA 選股助理\n以 Mark Minervini 的 SEPA 交易法則為核心的台股盤後篩選系統\n\n{DISCLAIMER}\n\n"
        f"**資料日期 {META['date']}**　｜　大盤：52 週新高 {m.get('new_high')} 家、新低 {m.get('new_low')} 家（{state}）　｜　"
        f"篩選漏斗：普通股 {f['all']} → 股票池 {f['pool']} → 趨勢樣板與 RS {f['trend']} → 基本面 {f['fund']} → "
        f"準備買進 {f['準備買進']}／密切留意 {f['密切留意']}／觀察 {f['觀察']}"
    )


# ---------------------------------------------------------------- 名單
def table(view: str, market: str, industry: str, min_score: float, query: str) -> pd.DataFrame:
    d = SNAP
    if view == "pool":
        d = d[d["liquid"] == True]  # noqa: E712
    elif view == "trend":
        d = d[d["trend_pass"] == True]  # noqa: E712
    elif view == "fund":
        d = d[d["tier_label"].isin(TIERS)]
    elif view in TIERS:
        d = d[d["tier_label"] == view]
    if market != "全部":
        d = d[d["market"] == ("twse" if market == "上市" else "tpex")]
    if industry != "全部":
        d = d[d["industry"] == industry]
    d = d[d["score"] >= min_score]
    q = (query or "").strip()
    if q:
        d = d[d["stock_id"].str.contains(q, regex=False) | d["name"].str.contains(q, regex=False)]
    return pd.DataFrame({
        "代號": d["stock_id"], "名稱": d["name"], "等級": d["tier_label"], "標籤": d["tags"].fillna(""),
        "評分": d["score"], "收盤": d["close"].round(2), "RS": d["rs_rating"].fillna(0).astype(int),
        "距52週高點": d["pct_below_high"].map(_pct), "底部": d["footprint"].fillna(""),
        "樞紐": d["pivot"].round(2), "警訊": d["warnings"].fillna("").map(lambda s: len([x for x in s.split("；") if x])),
        "產業": d["industry"], "Wiki": d["tracked"].map(lambda b: "📄" if b else ""),
    })


# ---------------------------------------------------------------- 個股
def _row(sid: str):
    m = SNAP[SNAP["stock_id"] == sid]
    return None if m.empty else m.iloc[0]


def program_page(r) -> str:
    """沒有 Wiki 頁的股票：用程式資料組成說明（與 Wiki 的 AUTO 區塊同樣格式）。"""
    parts = json.loads(r["score_parts"])
    L = [f"# {r['stock_id']} {r['name']}", "", f"> 學術專題、非投資建議。此股票目前不在追蹤名單，以下僅為程式資料。", "",
         f"## 今日狀態（{r['date']}）", "",
         f"- **等級**：{r['tier_label']}",
         f"- **程式評分**：{r['score']} / 100（" + "、".join(f"{k} {v}" for k, v in parts.items()) + "）",
         f"- 收盤 {r['close']:.2f}、RS 評等 {0 if pd.isna(r['rs_rating']) else int(r['rs_rating'])}、距 52 週高點 {_pct(r['pct_below_high'])}、"
         f"市值 {r['market_cap_e8']:,.0f} 億、近一個月成交金額 {r['turnover_month_e8']:,.0f} 億", ""]
    if r.get("failed"):
        L += [f"**未通過的條件**：{r['failed']}", ""]
    L += ["### 股票池", "", "| 條件 | 結果 |", "| --- | --- |",
          f"| 市值 ≥ 20 億 | {_ok(r['cap_ok'])} |", f"| 近一個月成交金額 ≥ 9 億 | {_ok(r['turnover_ok'])} |", "",
          "### 技術面", "", "| 條件 | 結果 |", "| --- | --- |",
          f"| 股價 > 50MA > 150MA > 200MA | {_ok(r['ma_order'])} |", f"| 200MA 上升 ≥ 1 個月 | {_ok(r['ma200_rising'])} |",
          f"| 距 52 週低點 ≥ +30% | {_ok(r['above_low'])} |", f"| 距 52 週高點 ≤ 25% | {_ok(r['near_high'])} |",
          f"| RS 評等 ≥ 70 | {_ok(r['rs_ok'])} |", f"| RS 線上升 ≥ 6 週 | {_ok(r['rs_line_up'])} |", "",
          "### 基本面", "", "基本面只對通過趨勢樣板的股票評估。" if pd.isna(r.get("eps_ok")) else
          f"EPS 年增 {_pct(r['eps_yoy'], True)}、營收年增 {_pct(r['rev_yoy'], True)}"]
    return "\n".join(L)


def stock_view(label: str):
    if not label:
        return "請在上方選擇或輸入股票。", "", []
    sid = label.split()[0]
    r = _row(sid)
    if r is None:
        return f"找不到 {label}", "", []
    md = PAGES.get(sid) or program_page(r)
    return md, "", []


# ---------------------------------------------------------------- Groq
SYSTEM = f"""你是「SEPA 選股助理」網站的說明助手。這是一個學術專題：依照 Mark Minervini 的 SEPA 法則，每天盤後篩選台股。
規則：
1. 只依據下方提供的「規則摘要」與「個股資料」回答；資料中沒有的就說不知道，不要編造數字、新聞或財報。
2. 不給買進、賣出、加碼、目標價或任何投資建議；若被要求，說明本網站只解釋篩選結果。
3. 程式的等級與評分是固定的，你只負責解釋原因，不要自行改變判斷。
4. 用繁體中文、口語清楚；必要時用條列。

# 規則摘要
{RULES}
"""


def groq(messages: list[dict], max_tokens: int = 3000) -> str:
    # gpt-oss 是推理模型，內部思考也算在 max_tokens 裡；上限太低時回答會被截斷（12/20 修正：700 → 3000）
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return "（網站尚未設定 GROQ_API_KEY，AI 功能暫時無法使用）"
    body = {"model": GROQ_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3}
    if GROQ_MODEL.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"
    err = "請求過多"
    for _ in range(2):
        try:
            r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60)
            if r.status_code == 429:
                time.sleep(3)
                continue
            r.raise_for_status()
            ch = r.json()["choices"][0]
            text = (ch["message"].get("content") or "").strip()
            if ch.get("finish_reason") == "length":
                text += "\n\n（回覆超過長度上限而被截斷，可以請 AI「繼續」或把問題問得更具體）"
            return text
        except Exception as e:  # noqa: BLE001
            err = str(e)
    return f"（AI 服務暫時無法回應，請稍後再試：{err}）"


_VIEW_CACHE: dict[str, str] = {}


def ai_view(label: str, live: bool = False) -> str:
    """AI 觀點：按下按鈕才產生；同一檔股票同一天只產生一次（快取），節省 token。"""
    if not label:
        return "請先選擇股票。"
    sid = label.split()[0]
    key = f"{META['date']}:{sid}"
    if key not in _VIEW_CACHE and sid in AI_VIEWS and not live:
        a = AI_VIEWS[sid]
        return f"### AI 觀點（白話重點）\n\n{a['text']}\n\n<small>由 {a['model']}（Groq）於 {a['date']} 預先產生；非投資建議。</small>"
    if key not in _VIEW_CACHE:
        r = _row(sid)
        page = PAGES.get(sid) or program_page(r)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"# 個股資料\n{page}\n\n請用 150–250 字整理這檔股票目前在 SEPA 篩選中的狀態："
                                            "通過與未通過的關鍵條件、評分的主要來源與扣分原因、接下來值得觀察的訊號。不要給投資建議。"}]
        out = groq(msgs, 2500)
        if not out.startswith("（"):
            _VIEW_CACHE[key] = out
        else:
            return out
    return "### AI 觀點\n\n" + _VIEW_CACHE[key] + f"\n\n<small>由 {GROQ_MODEL}（Groq）依程式資料產生，可能有誤；非投資建議。</small>"


def ask(question: str, history: list, label: str, count: int):
    question = (question or "").strip()[:500]
    if not question:
        return "", history, count
    if count >= MAX_QUESTIONS:
        return "", history + [{"role": "user", "content": question},
                              {"role": "assistant", "content": f"這次瀏覽已經問了 {MAX_QUESTIONS} 題，請重新整理頁面後再試。"}], count
    ctx = ""
    if label:
        sid = label.split()[0]
        r = _row(sid)
        if r is not None:
            ctx = f"# 個股資料（使用者正在看的股票）\n{PAGES.get(sid) or program_page(r)}"
    msgs = [{"role": "system", "content": SYSTEM + ("\n" + ctx if ctx else "")}]
    msgs += [{"role": h["role"], "content": h["content"]} for h in history[-6:]]
    msgs.append({"role": "user", "content": question})
    ans = groq(msgs)
    return "", history + [{"role": "user", "content": question}, {"role": "assistant", "content": ans}], count + 1


# ---------------------------------------------------------------- 介面
ABOUT = f"""
## 這個網站在做什麼

每個交易日早上，使用者電腦上的程式會：
1. 下載台股全部普通股的日 K 與財報資料（Yahoo Finance、證交所／櫃買中心 OpenAPI、FinMind）。
2. 依 SEPA 法則篩選：股票池 → 趨勢樣板與相對強度 → 基本面 → 底部與 VCP，分成「準備買進」「密切留意」「觀察」三級，並計算 0–100 的程式評分。
3. 為追蹤中的股票更新 Wiki 頁；之後由 Claude 整理新聞、撰寫分析與評分說明。
4. 只把衍生指標與整理後的文字上傳到這個網站。

網站上的 AI 問答與「AI 觀點」使用 Groq 上的開源模型（{GROQ_MODEL}），只根據網站上的資料回答。

## 公開資料的範圍

- 只公開衍生指標（均線條件、RS 評等、距高低點、評分等）與 Claude 用自己的話寫的新聞摘要（附原文連結）。
- 不公開歷史 K 線、完整財報、新聞原文、使用者的讀書筆記與任何持股資訊。

## 聲明

{DISCLAIMER}
篩選結果可能因資料延遲、錯誤或規則簡化而不正確，請以公開資訊觀測站等官方資料為準。
"""

with gr.Blocks(title="SEPA 選股助理") as demo:
    gr.Markdown(header_md())
    with gr.Tabs() as tabs:
        with gr.Tab("選股名單", id="list"):
            with gr.Row():
                q = gr.Textbox(label="搜尋代號或名稱", placeholder="例如 2395 或 研華", scale=2)
                view = gr.Dropdown(VIEW_CHOICES, value="fund", label="範圍（對應篩選漏斗）")
                mkt = gr.Dropdown(["全部", "上市", "上櫃"], value="全部", label="市場")
                ind = gr.Dropdown(INDUSTRIES, value="全部", label="產業")
                ms = gr.Slider(0, 100, value=0, step=5, label="最低評分")
            gr.Markdown("點選表格中的任一列，可到「個股」分頁查看詳細內容。📄 表示有 Wiki 頁（含新聞統整與分析）。")
            grid = gr.Dataframe(value=table("fund", "全部", "全部", 0, ""), interactive=False, wrap=True)
        with gr.Tab("個股", id="stock"):
            pick = gr.Dropdown(LABELS, value=None, label="選擇股票（可輸入代號或名稱搜尋）", filterable=True)
            with gr.Row():
                with gr.Column(scale=3):
                    page = gr.Markdown("請在上方選擇股票。")
                with gr.Column(scale=2):
                    with gr.Row():
                        btn = gr.Button("🤖 AI 觀點", variant="primary")
                        btn2 = gr.Button("🔄 即時重新產生")
                    view_md = gr.Markdown()
                    chat = gr.Chatbot(label="AI 問答（針對這檔股票與 SEPA 規則）", height=380)
                    ask_box = gr.Textbox(placeholder="例如：為什麼它是密切留意而不是準備買進？", label="提問")
                    count = gr.State(0)
        with gr.Tab("規則說明", id="rules"):
            gr.Markdown(RULES)
        with gr.Tab("關於", id="about"):
            gr.Markdown(ABOUT)

    inputs = [view, mkt, ind, ms, q]
    for c in inputs:
        c.change(table, inputs, grid)

    def _goto(evt: gr.SelectData):
        sid = str(evt.row_value[0])
        r = _row(sid)
        return gr.update(value=r["label"] if r is not None else None), gr.Tabs(selected="stock")

    grid.select(_goto, None, [pick, tabs])
    pick.change(stock_view, pick, [page, view_md, chat])
    btn.click(ai_view, pick, view_md)
    btn2.click(lambda l: ai_view(l, live=True), pick, view_md)
    ask_box.submit(ask, [ask_box, chat, pick, count], [ask_box, chat, count])

if __name__ == "__main__":
    port = os.environ.get("PORT")
    if port:  # Render：對外開放指定的連接埠
        demo.launch(theme=gr.themes.Soft(), server_name="0.0.0.0", server_port=int(port))
    else:
        demo.launch(theme=gr.themes.Soft(), share=True)
