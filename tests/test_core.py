"""Chunking, retrieval and PDF generation. No network and no API calls."""
from datetime import date
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fpdf import FPDF
from pypdf import PdfReader

import rag
from report_pdf import build_pdf


def test_chunking_keeps_page_numbers_and_size():
    pdf = FPDF()
    pdf.set_font("Helvetica", size=10)
    for word in ("brakes", "battery"):
        pdf.add_page()
        pdf.multi_cell(0, 5, f"{word} " * 300)

    pages = rag.extract_pages(bytes(pdf.output()))
    chunks = rag.chunk_pages(pages)

    assert [number for number, _ in pages] == [1, 2]
    assert [chunk["id"] for chunk in chunks] == list(range(len(chunks)))
    assert len(chunks) > 2 and all(len(chunk["text"]) <= rag.CHUNK_CHARS for chunk in chunks)
    assert all(chunk["page"] == (1 if "brakes" in chunk["text"] else 2) for chunk in chunks)
    assert sum(chunk["text"].split().count("brakes") for chunk in chunks) == 300  # no words lost


def test_retrieval_ranks_the_relevant_page_first():
    chunks = [
        {"page": 12, "text": "נורית אזהרת הבלמים דולקת: בדקו את מפלס נוזל הבלמים ואת בלם החניה."},
        {"page": 40, "text": "החלפת מגב השמשה הקדמית: הרימו את זרוע המגב ושחררו את התפס."},
        {"page": 77, "text": "המצבר חלש: הרכב לא מניע ונשמעים קליקים. יש להטעין את המצבר או להתניע בעזרת כבלים."},
        {"page": 90, "text": "לחץ האוויר המומלץ בצמיגים מופיע על מדבקה בפתח דלת הנהג."},
    ]
    index = rag.build_index(chunks)

    hits = rag.search(index, chunks, "הרכב לא מניע ושומעים קליקים")

    assert hits[0]["page"] == 77 and len(hits) <= rag.TOP_K
    assert '<excerpt page="77">' in rag.build_prompt("הרכב לא מניע", hits)
    assert rag.search(index, chunks, "zzzz qqqq") == []  # nothing relevant -> nothing sent to Gemini

    # Hebrew question + its English translation finds the page in an English manual
    english_manual = [
        {"page": 5, "text": "Wiper blades: lift the wiper arm and release the clip."},
        {"page": 63, "text": "If the engine does not start and you hear clicking, the battery may be discharged."},
    ]
    problem = "הרכב לא מניע ושומעים קליקים"
    query = rag.search_query(problem, "The car won't start and I hear clicking")
    assert rag.search(rag.build_index(english_manual), english_manual, query)[0]["page"] == 63
    assert rag.search_query("engine won't start", "engine won't start") == "engine won't start"
    assert rag.has_hebrew(problem) and not rag.has_hebrew("engine won't start")


def test_oil_warning_light_is_found_in_a_fake_manual():
    # Look-alikes that beat the real page in the Mazda3 2015 manual: dashboard lights, oil changes, other warning lights
    fake_manual = [
        (20, "Dashboard illumination: turn the dashboard lights and the instrument panel illumination up or down "
             "with the dial. The dashboard light dims when the headlights are on."),
        (31, "Engine oil: check the engine oil level with the dipstick and add engine oil if the level is low. "
             "Change the engine oil and the oil filter every 12 months."),
        (42, "Tire pressure warning light: if the tire pressure warning light comes on, check the pressure of all tires."),
        (55, "Engine Oil Warning Light: this warning light indicates low engine oil pressure. "
             "Stop the engine immediately and check the engine oil level."),
        (60, "Seat belt warning light: the warning light reminds the driver and the passenger to fasten the seat belts."),
        (70, "Brake system warning light: the brake warning light comes on when the parking brake is applied."),
        (80, "Interior lights: the overhead light and the map lights turn on when a door is opened."),
        (90, "Headlights: the light switch turns the headlights and the parking lights on and off."),
        (95, "Fuel: the low fuel warning light comes on when little fuel remains in the tank."),
        (99, "Washer fluid: open the hood and fill the washer fluid reservoir."),
    ]
    chunks = rag.chunk_pages(fake_manual)
    query = rag.search_query("נדלקה נורת שמן בלוח", "engine oil pressure warning light")  # keywords, as Gemini returns them

    hits = rag.search(rag.build_index(chunks), chunks, query)

    assert hits[0]["page"] == 55
    assert len(hits) == rag.TOP_K == 8
    assert all({"id", "page", "score"} <= hit.keys() for hit in hits)

    # Word n-grams reward the phrase: the same words scrambled must score lower (character n-grams alone tie them)
    phrase = rag.chunk_pages([(1, "low engine oil pressure warning light"), (2, "light warning pressure oil engine low")])
    ranked = rag.search(rag.build_index(phrase), phrase, "engine oil pressure warning light")
    assert ranked[0]["page"] == 1 and ranked[0]["score"] > ranked[1]["score"]

    # The debug line has the keywords and chunk ids/pages, never manual text
    log = rag.retrieval_log("engine oil pressure warning light", hits)
    assert "p55" in log and f"#{hits[0]['id']}" in log
    assert not any(text.split(":")[0] in log for _, text in fake_manual)


def test_gemini_client_stays_open_across_calls(monkeypatch):
    from google import genai

    class Transport:
        closed = False

    class FakeModels:
        def __init__(self, transport):
            self.transport = transport

        def generate_content(self, *, model, contents, config):
            if self.transport.closed:
                raise RuntimeError("Cannot send a request, as the client has been closed.")
            translating = "Translate" in config.system_instruction
            return SimpleNamespace(text="The car won't start" if translating else "## סיכום התקלה\nמצבר חלש (עמ' 2).")

    transports = []  # keep only the transports: a reference to the client itself would hide the bug

    class FakeClient:
        def __init__(self, api_key):
            self.transport = Transport()
            self.models = FakeModels(self.transport)
            transports.append(self.transport)

        def __del__(self):  # like genai.Client: closes its HTTP client when garbage-collected
            self.transport.closed = True

    monkeypatch.setattr(genai, "Client", FakeClient)
    rag._client.cache_clear()
    try:
        english, question = rag.keywords_or_question("test-key", "הרכב לא מניע")
        report = rag.ask_gemini("test-key", "הרכב לא מניע", [{"page": 2, "text": "battery"}])
    finally:
        rag._client.cache_clear()

    assert english == "The car won't start" and question is None
    assert report.startswith("## סיכום התקלה") and report.endswith(rag.DISCLAIMER)
    assert len(transports) == 1  # one client, reused for both calls


def test_urgency_level_is_read_from_the_report():
    assert rag.urgency("## דחיפות\nעצרו מיד (עמ' 498)\n\n## סיכום התקלה\nלחץ שמן נמוך") == "עצרו מיד"
    assert rag.urgency("## דחיפות\nבדיקה בקרוב\n## סיכום התקלה\nלא דחוף לפי ...") == "בדיקה בקרוב"  # only its section
    assert rag.urgency("## דחיפות\nלא דחוף (עמ' 12), ולא עצרו מיד") == "לא דחוף"  # the first level named wins
    assert rag.urgency("## סיכום התקלה\nעצרו מיד") is None  # no urgency section -> no badge


def _fake_gemini(monkeypatch, question=None):
    """Mock both Gemini steps. Records every (problem, allow_question) the keyword step gets."""
    calls = []

    def keywords_or_question(api_key, problem, allow_question=True):
        calls.append((problem, allow_question))
        return (None, question) if question and allow_question else ("engine oil pressure warning light", None)

    report = ("## דחיפות\nעצרו מיד (עמ' 2)\n\n## סיכום התקלה\nלחץ שמן נמוך (עמ' 2).\n\n"
              "## מקורות\n- עמ' 2: \"low engine oil pressure\"\n\n" + rag.DISCLAIMER)
    monkeypatch.setattr(rag, "keywords_or_question", keywords_or_question)
    monkeypatch.setattr(rag, "ask_gemini", lambda api_key, problem, hits: report)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return calls


def _app_with_manual(problem):
    from streamlit.testing.v1 import AppTest

    pdf = FPDF()
    pdf.set_font("Helvetica", size=10)
    for text in ("Wiper blades: lift the wiper arm.", "Engine oil warning light: low engine oil pressure."):
        pdf.add_page()
        pdf.multi_cell(0, 5, text)
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60).run()
    at.radio(key="source").set_value("העלאת PDF משלכם").run()
    at.text_area[0].input(problem)
    at.file_uploader[0].upload("manual.pdf", bytes(pdf.output()), "application/pdf").run()
    return at


def _tiny_pdf(text):
    pdf = FPDF()
    pdf.set_font("Helvetica", size=10)
    pdf.add_page()
    pdf.multi_cell(0, 5, text)
    return bytes(pdf.output())


def test_sample_manuals_are_official_https_pdfs():
    import manuals

    entries = manuals.catalog()
    assert [entry["label"] for entry in entries] == ["Mazda3 2015", "Mazda3 2018", "Toyota Corolla"]
    official = ("https://www.mazdausa.com/", "https://www.mazda.ca/", "https://www.toyota.ca/")
    for entry in entries:
        assert entry["url"].startswith(official) and entry["url"].endswith(".pdf")
        assert {"id", "make", "model", "year", "source"} <= entry.keys()


def test_sample_manual_is_downloaded_once_and_cached(tmp_path, monkeypatch):
    import manuals

    downloads = []

    class Response:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, limit):
            return self.data[:limit]

    def urlopen(request, timeout):
        downloads.append(request.full_url)
        return Response(body)

    monkeypatch.setattr(manuals.urllib.request, "urlopen", urlopen)
    entry = {"id": "test-car", "url": "https://example.com/manual.pdf"}

    body = _tiny_pdf("Engine oil warning light")
    assert manuals.fetch(entry, tmp_path) == body
    assert manuals.fetch(entry, tmp_path) == body  # second time from manuals_cache, no download
    assert downloads == ["https://example.com/manual.pdf"] and (tmp_path / "test-car.pdf").exists()

    body = b"<html>not found</html>"
    with pytest.raises(ValueError, match="PDF"):
        manuals.fetch({"id": "broken", "url": "https://example.com/x.pdf"}, tmp_path)
    assert not (tmp_path / "broken.pdf").exists()  # a bad download is never cached
    with pytest.raises(ValueError, match="https"):
        manuals.fetch({"id": "plain", "url": "http://example.com/x.pdf"}, tmp_path)


def test_choosing_a_sample_car_fills_details_and_diagnoses(monkeypatch):
    import manuals
    from streamlit.testing.v1 import AppTest

    calls = _fake_gemini(monkeypatch)
    fetched = []
    monkeypatch.setattr(manuals, "fetch", lambda entry: fetched.append(entry["id"]) or _tiny_pdf(
        "Engine oil warning light: low engine oil pressure."))

    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60).run()
    at.selectbox(key="sample").set_value("Mazda3 2015").run()

    assert not at.exception and fetched == ["mazda3-2015"]
    assert [at.text_input(key=k).value for k in ("make", "car_model", "year")] == ["Mazda", "Mazda3", "2015"]
    at.text_area[0].input("נדלקה נורת שמן בלוח").run()
    at.button(key="diagnose").click().run()
    assert not at.exception and at.session_state["result"]["report"].startswith("## דחיפות")
    assert fetched == ["mazda3-2015"] and len(calls) == 1  # no second download on rerun


def test_api_key_is_read_from_streamlit_secrets(monkeypatch):
    import dotenv
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)  # as on Streamlit Cloud: no .env
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    path = str(Path(__file__).parent.parent / "app.py")

    at = AppTest.from_file(path, default_timeout=60).run()
    assert at.error and "GEMINI_API_KEY" in at.error[0].value  # no key anywhere: clear error

    at = AppTest.from_file(path, default_timeout=60)
    at.secrets["GEMINI_API_KEY"] = "secret-from-cloud"
    at.run()
    assert not at.error and not at.exception and at.button(key="diagnose")


def test_report_shows_an_urgency_badge(monkeypatch):
    calls = _fake_gemini(monkeypatch)
    at = _app_with_manual("נדלקה נורת שמן בלוח").button(key="diagnose").click().run()

    html = "".join(str(element.proto) for element in at.get("html"))
    assert not at.exception and calls == [("נדלקה נורת שמן בלוח", True)]
    assert "u-high" in html and "עצרו מיד" in html
    assert "card-title'><span class='card-icon'>📄</span>דחיפות" not in html  # a badge, not its own card
    assert at.session_state["result"]["hits"][0]["page"] == 2


def test_vague_problem_gets_one_clarifying_question(monkeypatch):
    calls = _fake_gemini(monkeypatch, question="איזה רעש, ומתי הוא נשמע?")
    at = _app_with_manual("יש רעש").button(key="diagnose").click().run()

    assert not at.exception and at.session_state["clarify"]["question"] == "איזה רעש, ומתי הוא נשמע?"
    assert not at.session_state["result"]  # no report yet: the question comes first

    at.text_input(key="clarify_answer").input("חריקה בזמן בלימה").run()
    at.button(key="clarify_go").click().run()

    assert not at.exception and at.session_state["result"]["report"].startswith("## דחיפות")
    assert not at.session_state["clarify"]
    # The answer is added to the problem, and the second call may not ask again
    assert calls[1] == ("יש רעש\nאיזה רעש, ומתי הוא נשמע? חריקה בזמן בלימה", False) and len(calls) == 2


def test_eval_reports_rank_of_the_first_relevant_page():
    from eval_retrieval import evaluate

    pages = [(1, "Wiper blades: lift the wiper arm."), (2, "Dashboard lights dial."),
             (3, "Engine Oil Warning Light: low engine oil pressure, stop the engine.")]
    cases = [{"problem": "נדלקה נורת שמן", "pattern": "low engine oil pressure"},
             {"problem": "נורת כרית אוויר", "pattern": "air ?bag"}]  # not in this manual

    rows = evaluate(pages, cases, {"נדלקה נורת שמן": "engine oil pressure warning light",
                                   "נורת כרית אוויר": "airbag warning light"}.get)

    assert rows[0]["rank"] == 1 and rows[0]["found"] == [3] and rows[0]["relevant"] == 1
    assert rows[1]["rank"] is None and rows[1]["relevant"] == 0


def test_pdf_is_a_single_hebrew_page():
    report = "\n".join(
        ["## סיכום התקלה", "המצבר חלש (עמ' 77).", "## סיבות אפשריות"]
        + ["- מצבר ישן או ריק, או מגעים רופפים בקטבים (עמ' 77)"] * 40  # long enough to force the font to shrink
        + ["## מקורות", '- עמ\' 77: "יש להטעין את המצבר"', rag.DISCLAIMER]
    )

    data = build_pdf("Toyota Corolla 2018", "הרכב לא מניע בבוקר", report, date(2026, 12, 8))

    reader = PdfReader(BytesIO(data))
    text = reader.pages[0].extract_text()
    assert data.startswith(b"%PDF") and len(reader.pages) == 1
    assert "Corolla" in text and "2026" in text
    assert any("א" <= char <= "ת" for char in text)  # Hebrew glyphs are really embedded
