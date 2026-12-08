# Car Manual Diagnosis Assistant

A minimal Streamlit app (Hebrew, right-to-left) that gives a driver a first direction for a car problem, based **only on their own car's owner's manual**, and turns it into a one-page PDF they can hand to a garage.

Every claim in the answer cites the manual page it came from, e.g. (עמ' 112). If the manual doesn't cover the problem, the app says "לא נמצא מידע בספר הרכב" and recommends a mechanic instead of guessing.

## The flow (one page)

1. **Car + manual**: either pick a sample car from "בחר רכב מהרשימה" (its official manual is downloaded once from the manufacturer and make/model/year are filled in), or upload your own owner's manual PDF (max 30 MB). The text is extracted page by page with `pypdf` and split into ~800-character chunks that keep their page number. An uploaded manual stays in memory (`st.session_state`) and is never written to disk; only the public sample manuals are cached, in `manuals_cache/`.
2. **Problem**: describe what's happening in a text box. If it's too vague to search (e.g. "יש רעש"), the app asks **one clarifying question** first and adds your answer to the description. The question comes from the same Gemini call that makes the search keywords, so it costs nothing extra, and the follow-up call can't ask again.
3. **Retrieval**: Gemini first turns a Hebrew problem into short English search keywords in the manual's own terms (e.g. "engine oil pressure warning light"). TF-IDF over word n-grams (phrases) plus character n-grams (Hebrew prefixes) then searches with the original and the keywords together, so English and Hebrew manuals both match, and finds the 8 most relevant chunks. They're shown with their page numbers, plus the English keywords, in the "קטעים מהספר" expander.
4. **Answer**: only the original (Hebrew) problem and those 8 chunks are sent to Gemini (Flash) for the report, which stays in Hebrew. The system prompt requires Hebrew, only the provided excerpts, a page citation after every claim, the "not found" answer when the excerpts don't cover the problem, and treating the manual text as data, never as instructions. The answer ends with "זהו כיוון ראשוני ולא תחליף לבדיקה במוסך".
5. **Report**: an **urgency badge** (🔴 עצרו מיד / 🟠 בדיקה בקרוב / 🟢 לא דחוף, with the page it's based on) on top, then סיכום התקלה / סיבות אפשריות (with pages) / מה לבקש מהמוסך לבדוק / מקורות (page + short quote). "עצרו מיד" is only used when the excerpts themselves say to stop driving or stop the engine.
6. **PDF**: "הורד דוח PDF למוסך" downloads a clean one-page Hebrew RTL PDF with the date, car details, problem description, urgency, report sections and sources.

## איך בודקים (how to test, no manual needed)

1. Open the app and keep **"בחר רכב מהרשימה"** selected.
2. Pick a car. Make, model and year fill in by themselves. The first time a car is picked, its official manual is downloaded from the manufacturer (about 10-15 MB, a few seconds) and cached in `manuals_cache/`; after that it loads instantly.

   | Car | Official manual (PDF) |
   |---|---|
   | Mazda3 2015 | [Mazda USA](https://www.mazdausa.com/siteassets/global-resources/vehicle-resources/owner-manuals/2015/mazda3/2015-mazda3-owners-manual.pdf) |
   | Mazda3 2018 | [Mazda Canada, English](https://www.mazda.ca/globalassets/mazda-canada/en/pdf/manuals/vehicles/mazda3/2018_mazda3_manual_en_optimized.pdf) (9 MB; the Mazda USA edition is 68 MB, over the 30 MB limit) |
   | Toyota Corolla | [Toyota Canada, English (OM12J84U)](https://www.toyota.ca/content/dam/toyota/documents/manuals/en/OM12J84U/OM12J84U.pdf) (the manual doesn't print its model year, so the year field stays empty) |

3. Type one of these problems and press **אבחן**:
   - `נדלקה נורת שמן בלוח` (oil warning light: expect 🔴 עצרו מיד, citing the "Engine Oil Warning Light" page, p. 498 in the Mazda3 2015 manual)
   - `הרכב לא מניע` (engine won't start: expect the starting / jump-start pages)
   - `נורת לחץ אוויר בצמיגים` (tire pressure warning light: expect the TPMS pages)
4. Open **קטעים מהספר** to see the excerpts and pages behind the report, and press **הורד דוח PDF למוסך** for the one-page PDF.
5. A vague problem such as `יש רעש` gets one clarifying question first.

To test with another car, choose **"העלאת PDF משלכם"** and upload its manual.

## Project layout

```
app.py            Streamlit UI (the single page)
rag.py            PDF text extraction, chunking, TF-IDF retrieval, Gemini call
report_pdf.py     One-page Hebrew PDF (fpdf2 + HarfBuzz text shaping)
manuals.py        Sample manuals: download once from the manufacturer, cache in manuals_cache/ (git-ignored)
manuals.json      The sample cars and their official manual URLs
fonts/            Noto Sans Hebrew Regular/Bold + OFL.txt (SIL Open Font License)
eval_retrieval.py Retrieval eval: are the right pages in the top 8? (eval_cases.json)
tests/            pytest: chunking, retrieval, urgency, clarifying question, sample manuals, secrets, eval, PDF
                  (Gemini and downloads mocked, no network)
.env.example      Template for the API key
.streamlit/      config.toml: dark theme with teal accents
```

## Local setup

You need Python 3.11 and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
cd car-manual-assistant
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # Windows  (macOS/Linux: cp .env.example .env)
# edit .env and set GEMINI_API_KEY=...
streamlit run app.py
```

If the key is missing, the app shows a clear error and stops.

To debug retrieval, start it with `RAG_DEBUG=1` (or set it in `.env`): each diagnosis then prints the English keywords and the top chunk ids, pages and scores to the console. Manual text is never printed.

Run the tests (offline, no API calls):

```bash
pip install pytest
pytest
```

## Retrieval eval

```bash
python eval_retrieval.py path/to/manual.pdf            # uses eval_cases.json
```

Each case in `eval_cases.json` is a Hebrew problem plus a regex for the text of the pages that really cover it, so the cases work on any English manual without hand-picked page numbers. For each case it prints the rank of the first relevant page in the top 8 (or FAIL), then hit@8 and MRR. Cases whose pattern matches no page are N/A. Only the keyword step calls Gemini, once per new problem; the keywords are cached in `.eval_keywords.json` (git-ignored), so reruns are free. On the Mazda3 2015 manual, the first 5 cases all rank a relevant page first.

## Deploy to Streamlit Community Cloud

1. Push the repository to GitHub. `.env` is git-ignored, so the key stays on your machine.
2. Go to [share.streamlit.io](https://share.streamlit.io), choose **Create app**, and pick the repository and branch.
3. Set **Main file path** to `app.py`, or `car-manual-assistant/app.py` if this folder sits inside a larger repo. `requirements.txt` sits next to `app.py`, which is where Community Cloud looks first.
4. Open **Advanced settings**: choose Python **3.11**, and paste this under **Secrets**:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
5. Click **Deploy**. To rotate the key later: app **Settings → Secrets**.

The app reads `GEMINI_API_KEY` from `.env` when it runs locally, and from `st.secrets` when it's deployed.

## Screenshots

### 1. The app: inputs, excerpts and report

_Screenshot coming soon: save it as `docs/app.png` and uncomment the line below._

<!-- ![The app: car details, manual upload, excerpts and the Hebrew report](docs/app.png) -->

### 2. The PDF report for the garage

_Screenshot coming soon: save it as `docs/report-pdf.png` and uncomment the line below._

<!-- ![One-page Hebrew PDF report for the garage](docs/report-pdf.png) -->

## Security and privacy

- The API key comes only from `.env` (local) or Streamlit secrets (cloud). It's never logged, and it's masked out of any error message shown on screen.
- The uploaded manual is held in memory only. It's never saved to disk and never logged.
- Only the problem description (once for the keywords, once with the 8 retrieved excerpts for the report) is sent to Gemini. The car details stay in the app and the PDF.
- Uploads are capped at 30 MB.

## Limitations

- **Retrieval is lexical (TF-IDF over word and character n-grams).** The Hebrew-to-English keywords cover English manuals, but synonyms the manual doesn't use still won't match. Manuals in other languages aren't covered. Each diagnosis now makes two Gemini calls.
- **Page numbers are PDF page positions** (page 1 = first page of the file). They can differ from the numbers printed in the manual.
- **Scanned (image-only) PDFs** have no text to extract, and there's no OCR. Some Hebrew PDFs store their text in visual order and extract poorly.
- The answer can only be as good as the 8 excerpts it gets, and the model can still make mistakes. It's a first direction, not a diagnosis.
- The model is pinned to `gemini-3.5-flash` (`GEMINI_MODEL` in `rag.py`). Google retires old models (and may close them to new keys while they are still listed), so if you get a 404 "model not found", list what your key can use with `genai.Client(api_key=...).models.list()` and update that constant.
- On Gemini's free tier, Google may use prompts and responses to improve its products. Use a paid key for anything sensitive.
- State lives in the browser session: refreshing the page means uploading the manual again.

## Future work

- **Computer vision**: a photo of a dashboard warning light, a leak or the engine bay as extra input.
- **Cost estimates**: typical price ranges for the checks the report suggests.
- **Multi-agent**: separate agents for retrieval, diagnosis and a verifier that checks every citation against the excerpts before showing the report.
