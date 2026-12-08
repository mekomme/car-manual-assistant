"""Car Manual Diagnosis Assistant: one Streamlit page, Hebrew RTL."""
import html
import os
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import rag
from report_pdf import build_pdf

MAX_MB = 30
CSS = """<style>
.stApp { direction: rtl; }
.stApp, .stApp [data-testid='stMarkdownContainer'] { text-align: right; }
.block-container { max-width: 780px; padding-top: 2.5rem; }
[data-testid='stHeader'] { background: transparent; }

.hero { display: flex; align-items: center; gap: 16px; margin-bottom: 4px; }
.hero-icon { width: 58px; height: 58px; flex: none; border-radius: 16px; display: grid; place-items: center;
  font-size: 30px; background: linear-gradient(135deg, #14B8A6, #0E7490); box-shadow: 0 8px 28px rgba(20,184,166,.28); }
.hero-title { margin: 0; font-size: 1.85rem; font-weight: 750; line-height: 1.2; }
.hero-sub { margin: 4px 0 0; color: #94A3B8; font-size: 1rem; }

.st-key-inputs { background: #161D26; border: 1px solid #243041; border-radius: 16px; padding: 20px 22px; }
.st-key-diagnose button, .st-key-download button { min-height: 3.3rem; font-size: 1.15rem; font-weight: 700;
  box-shadow: 0 6px 20px rgba(20,184,166,.22); }

.section-title { font-size: 1.15rem; font-weight: 700; margin: 18px 0 2px; }
.card { background: #161D26; border: 1px solid #243041; border-radius: 14px; padding: 16px 20px; margin: 12px 0; }
.card-title { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.05rem; margin-bottom: 8px; }
.card-icon { width: 32px; height: 32px; border-radius: 10px; display: grid; place-items: center;
  background: rgba(20,184,166,.14); font-size: 17px; }
.card p { margin: 4px 0; line-height: 1.75; }
.card ul { margin: 0; padding: 0 1.25em 0 0; }
.card li { margin: 6px 0; line-height: 1.7; }
.card li::marker { color: #14B8A6; }
.cite { display: inline-block; white-space: nowrap; margin: 0 3px; padding: 0 9px; border-radius: 999px;
  font-size: .78rem; font-weight: 600; line-height: 1.6; vertical-align: 1px;
  color: #5EEAD4; background: rgba(20,184,166,.14); border: 1px solid rgba(20,184,166,.38); }
.note { color: #94A3B8; font-size: .9rem; text-align: center; margin: 6px 0 14px; }
.excerpt { margin: 8px 0; line-height: 1.7; }
</style>"""
SECTION_ICONS = {"סיכום": "🔎", "סיבות": "⚠️", "מוסך": "🔧", "מקורות": "📖"}


def get_api_key() -> str | None:
    """GEMINI_API_KEY from .env when running locally, or from st.secrets on Streamlit Cloud."""
    load_dotenv(Path(__file__).parent / ".env")
    if key := os.getenv("GEMINI_API_KEY"):
        return key
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no secrets.toml at all
        return None


# --- Display helpers (presentation only). Model and manual text is HTML-escaped before any markup is added. ---
def cite(page: str) -> str:
    return f"<span class='cite'>עמ' {page}</span>"


def with_badges(text: str) -> str:
    """Escaped text with (עמ' 12) / (עמ' 12, 14) citations and a leading "עמ' 12:" turned into badges.
    A quote after a leading page goes in <bdi>, so an English quote keeps its own direction inside the RTL line."""
    text = re.sub(r"\(עמ'[^()]*\)", lambda m: "".join(cite(p) for p in re.findall(r"\d+", m.group())), text)
    return re.sub(r"^עמ'\s*(\d+)\s*:\s*(.*)$", lambda m: f"{cite(m.group(1))} <bdi>{m.group(2)}</bdi>", text)


def body_html(body: str) -> str:
    out, items = [], []
    for raw in body.splitlines():
        line = html.escape(raw.strip(), quote=False)
        if line.startswith(("- ", "* ")):
            items.append(f"<li>{with_badges(line[2:].strip())}</li>")
            continue
        if items:
            out.append(f"<ul>{''.join(items)}</ul>")
            items = []
        if line:
            out.append(f"<p>{with_badges(line)}</p>")
    if items:
        out.append(f"<ul>{''.join(items)}</ul>")
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", "".join(out))


def report_cards(report: str) -> str:
    """One card per "## " section of the report."""
    parts = re.split(r"^#+\s*(.+?)\s*$", report.replace(rag.DISCLAIMER, "").strip(), flags=re.M)
    sections = ([("סיכום התקלה", parts[0])] if parts[0].strip() else []) + list(zip(parts[1::2], parts[2::2]))
    cards = []
    for title, body in sections:
        icon = next((icon for word, icon in SECTION_ICONS.items() if word in title), "📄")
        cards.append(
            f"<div class='card'><div class='card-title'><span class='card-icon'>{icon}</span>"
            f"{html.escape(title)}</div>{body_html(body)}</div>"
        )
    return "".join(cards)


st.set_page_config(page_title="עוזר אבחון לפי ספר הרכב", page_icon="🚗", layout="centered")
st.html(CSS)
st.html(
    "<div class='hero'><div class='hero-icon'>🚗</div><div>"
    "<p class='hero-title'>עוזר אבחון תקלות לפי ספר הרכב</p>"
    "<p class='hero-sub'>מעלים את ספר הרכב, מתארים את התקלה, ומקבלים כיוון ראשוני עם הפניות לעמודים בספר.</p>"
    "</div></div>"
)

api_key = get_api_key()
if not api_key:
    st.error("חסר מפתח API: הגדירו GEMINI_API_KEY בקובץ ‎.env (בהרצה מקומית) או ב-Secrets של Streamlit Cloud.")
    st.stop()

with st.container(key="inputs"):
    # 1. Car details and the manual (kept in memory only, never written to disk)
    col_make, col_model, col_year = st.columns(3)
    make = col_make.text_input("יצרן", placeholder="Toyota")
    car_model = col_model.text_input("דגם", placeholder="Corolla")
    year = col_year.text_input("שנה", placeholder="2018")
    manual = st.file_uploader(f"ספר הרכב (PDF, עד {MAX_MB}MB)", type="pdf", max_upload_size=MAX_MB)

    if manual and st.session_state.get("file_id") != manual.file_id:
        if manual.size > MAX_MB * 1024 * 1024:
            st.error(f"הקובץ גדול מ-{MAX_MB}MB.")
            st.stop()
        with st.spinner("קורא את ספר הרכב..."):
            try:
                chunks = rag.chunk_pages(rag.extract_pages(manual.getvalue()))
            except Exception:
                chunks = []
        if not chunks:
            st.error("לא הצלחתי לקרוא טקסט מהקובץ (ייתכן שהוא סרוק, פגום או מוגן בסיסמה).")
            st.stop()
        st.session_state.update(file_id=manual.file_id, chunks=chunks, index=rag.build_index(chunks), result=None)

    # 2. The problem
    problem = st.text_area("תארו את התקלה", placeholder="למשל: נורית הבלמים דולקת ונשמעת חריקה בזמן בלימה")

# 3-4. Translate the problem to English, retrieve the top excerpts, and ask Gemini about them only (report in Hebrew)
if st.button("אבחן", key="diagnose", type="primary", icon="🔍", width="stretch",
             disabled=not (manual and problem.strip())):
    with st.spinner("מאבחן: מתרגם את התיאור, מחפש בספר הרכב וכותב דוח..."):
        try:
            english = rag.translate_to_english(api_key, problem)
            query = rag.search_query(problem, english)
            hits = rag.search(st.session_state["index"], st.session_state["chunks"], query)
            if os.getenv("RAG_DEBUG") == "1":  # console only: keywords + chunk ids/pages/scores, no manual text
                print(rag.retrieval_log(english, hits), flush=True)
            report = rag.ask_gemini(api_key, problem, hits)
        except Exception as error:
            st.error(f"הפנייה ל-Gemini נכשלה: {str(error).replace(api_key, '***')}")
            st.stop()
    car = " ".join(part.strip() for part in (make, car_model, year) if part.strip()) or "לא צוין"
    st.session_state.result = {"english": english, "hits": hits, "report": report, "pdf": build_pdf(car, problem, report)}

# 5-6. Report cards, the PDF for the garage, and the excerpts behind them
result = st.session_state.get("result")
if manual and result:
    st.html("<div class='section-title'>תוצאות האבחון</div>")
    st.html(report_cards(result["report"]))
    st.html(f"<div class='note'>ℹ️ {rag.DISCLAIMER}</div>")
    st.download_button("הורד דוח PDF למוסך", result["pdf"], file_name="car-diagnosis.pdf", mime="application/pdf",
                       key="download", type="primary", icon="📄", width="stretch")
    with st.expander("קטעים מהספר", icon="📚"):
        st.caption(f"חיפוש באנגלית: {result['english']}")
        st.html("".join(
            f"<div class='excerpt'>{cite(hit['page'])} <bdi>{html.escape(hit['text'], quote=False)}</bdi></div>"
            for hit in result["hits"]
        ) or "<div class='excerpt'>לא נמצאו קטעים רלוונטיים.</div>")
