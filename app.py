"""Car Manual Diagnosis Assistant: one Streamlit page, Hebrew RTL."""
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import rag
from report_pdf import build_pdf

MAX_MB = 30
RTL_CSS = """<style>
.stApp, .stApp [data-testid='stMarkdownContainer'], .stApp [data-testid='stMarkdownContainer'] :is(ul, ol)
  { direction: rtl; text-align: right; }
.stApp [data-testid='stMarkdownContainer'] li { margin: 0.2em 1.15em 0.2em 0; padding: 0 0.3em 0 0; }
</style>"""


def get_api_key() -> str | None:
    """GEMINI_API_KEY from .env when running locally, or from st.secrets on Streamlit Cloud."""
    load_dotenv(Path(__file__).parent / ".env")
    if key := os.getenv("GEMINI_API_KEY"):
        return key
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no secrets.toml at all
        return None


st.set_page_config(page_title="עוזר אבחון לפי ספר הרכב", page_icon="🚗")
st.markdown(RTL_CSS, unsafe_allow_html=True)
st.title("🚗 עוזר אבחון תקלות לפי ספר הרכב")
st.caption("מעלים את ספר הרכב, מתארים את התקלה, ומקבלים כיוון ראשוני עם הפניות לעמודים בספר.")

api_key = get_api_key()
if not api_key:
    st.error("חסר מפתח API: הגדירו GEMINI_API_KEY בקובץ ‎.env (בהרצה מקומית) או ב-Secrets של Streamlit Cloud.")
    st.stop()

# 1. Car details and the manual (kept in memory only, never written to disk)
col_make, col_model, col_year = st.columns(3)
make = col_make.text_input("יצרן")
car_model = col_model.text_input("דגם")
year = col_year.text_input("שנה")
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
if st.button("אבחן", type="primary", disabled=not (manual and problem.strip())):
    with st.spinner("מנתח את הקטעים מהספר..."):
        try:
            english = rag.translate_to_english(api_key, problem)
            query = rag.search_query(problem, english)
            hits = rag.search(st.session_state["index"], st.session_state["chunks"], query)
            report = rag.ask_gemini(api_key, problem, hits)
        except Exception as error:
            st.error(f"הפנייה ל-Gemini נכשלה: {str(error).replace(api_key, '***')}")
            st.stop()
    car = " ".join(part.strip() for part in (make, car_model, year) if part.strip()) or "לא צוין"
    st.session_state.result = {"english": english, "hits": hits, "report": report, "pdf": build_pdf(car, problem, report)}

# 5-6. Excerpts, report and the PDF for the garage
result = st.session_state.get("result")
if manual and result:
    with st.expander("קטעים מהספר"):
        st.caption(f"חיפוש באנגלית: {result['english']}")
        for hit in result["hits"]:
            st.markdown(f"**עמ' {hit['page']}:** {hit['text']}")
        if not result["hits"]:
            st.write("לא נמצאו קטעים רלוונטיים.")
    st.markdown(result["report"])
    st.download_button("הורד דוח PDF למוסך", result["pdf"], file_name="car-diagnosis.pdf", mime="application/pdf")
