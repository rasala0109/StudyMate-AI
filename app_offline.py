"""
StudyMate AI - Your Personal AI Virtual Classroom
Edvinci AI Hackathon 2026 | PS-01: AI for Learning

Modes:  Theory | AI Teacher | Video Lesson | Ask Tutor | Practice Quiz |
        Mock Exam | Performance Analytics

Works fully offline; Gemini is optional.
Run with:  streamlit run app_offline.py
"""

import base64
import hashlib
import html
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from pypdf import PdfReader

try:
    from google import genai
except ImportError:  # optional
    genai = None

try:
    from gtts import gTTS
except ImportError:  # the app still works; the lesson uses the browser voice
    gTTS = None


# =====================================================================
# PAGE CONFIGURATION (must be the first Streamlit call)
# =====================================================================
st.set_page_config(
    page_title="StudyMate AI",
    page_icon="📚",
    layout="wide",
)


# =====================================================================
# CONSTANTS
# =====================================================================
DEFAULT_MODEL = "gemini-3.8-flash"   # override with GEMINI_MODEL in secrets.toml
MAX_CONTEXT_CHARS = 25000
CHUNK_SIZE = 2500
BATCH_SIZE = 15                       # questions requested from Gemini per call
WEAK_LIMIT = 60                       # below this % a topic is "weak"
STRONG_LIMIT = 75                     # at or above this % a topic is "strong"
LETTERS = ["A", "B", "C", "D"]

LANGUAGES = {"English": "en", "Hindi": "hi", "Telugu": "te"}
ACCENTS = {"Indian English": "co.in", "US English": "com", "UK English": "co.uk"}

P_HOME = "🏠 Home"
P_MATERIAL = "📖 Study Material"
P_THEORY = "📘 Theory Mode"
P_TEACHER = "👩‍🏫 AI Teacher Mode"
P_VIDEO = "🎬 Video Lesson Mode"
P_TUTOR = "🤖 Ask Tutor"
P_QUIZ = "📝 Practice Quiz"
P_EXAM = "🎓 Mock Exam"
P_STATS = "📊 Performance Analytics"
PAGES = [P_HOME, P_MATERIAL, P_THEORY, P_TEACHER, P_VIDEO,
         P_TUTOR, P_QUIZ, P_EXAM, P_STATS]

QUESTION_JSON_FORMAT = """{
  "questions": [
    {
      "question": "Question text",
      "options": {"A": "First option", "B": "Second option", "C": "Third option", "D": "Fourth option"},
      "correct_answer": "A",
      "explanation": "Explain why the correct answer is right.",
      "topic": "Short topic name",
      "difficulty": "Easy"
    }
  ]
}"""

CSS = """
<style>
.hero {background: linear-gradient(135deg, #1e3a8a 0%, #6d28d9 100%);
       padding: 26px 30px; border-radius: 18px; margin-bottom: 18px;}
.hero h1 {color: #ffffff; margin: 0; font-size: 2.1rem;}
.hero p {color: #e0e7ff; margin: 6px 0 0 0; font-size: 1.05rem;}
.card {background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.30);
       border-radius: 14px; padding: 16px 18px; min-height: 135px; margin-bottom: 8px;}
.card h4 {margin: 4px 0 6px 0;}
.card p {margin: 0; font-size: 0.93rem; opacity: 0.85;}
.card-icon {font-size: 1.8rem;}
.timer {font-size: 1.6rem; font-weight: 700; text-align: center; padding: 6px 10px;
        border-radius: 12px; background: rgba(99,102,241,0.12);
        border: 1px solid rgba(99,102,241,0.35);}
.timer.low {background: rgba(239,68,68,0.15); border-color: rgba(239,68,68,0.6); color: #ef4444;}
.stButton > button {border-radius: 10px;}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(99,102,241,0.25);}
</style>
"""


# =====================================================================
# SESSION STATE
# =====================================================================
def init_state():
    """Create every session-state variable the app needs (only once)."""
    defaults = {
        "nav": P_HOME,
        # study material
        "pdf_text": "",
        "pdf_name": "",
        "pdf_pages": 0,
        "topics": [],
        "pdf_hash": "",
        "pdf_page_texts": [],
        "pdf_outline": [],
        "teacher_cache": {},
        "video_cache": {},
        "tutor_cache": {},
        # learning modes
        "theory_cache": {},
        "theory_done": set(),
        "teacher": None,
        "teacher_chat": [],
        "teacher_done": set(),
        "video_lesson": None,
        "video_done": set(),
        # analytics
        "history": [],
        # exam
        "exam_phase": "setup",
        "exam_questions": [],
        "exam_answers": {},
        "exam_marked": set(),
        "exam_idx": 0,
        "exam_start": 0.0,
        "exam_end": 0.0,
        "exam_result": None,
        "exam_plan": "",
        "exam_confirm": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "history_loaded" not in st.session_state:
        st.session_state.history_loaded = True
        old = Path(__file__).parent / "studymate_data" / "history.json"  # read only
        new = SAVE_DIR / "history.json"
        st.session_state.history = read_json(new if new.exists() else old).get("history", [])
        last = read_json(SAVE_DIR / "last.json")
        try:
            if last:
                load_pdf((SAVE_DIR / f"{last['hash']}.pdf").read_bytes(), last["name"])
        except Exception as e:
            st.warning(f"Could not reopen your last PDF: {e}")


def clear_widget_keys(*prefixes):
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(prefixes):
            del st.session_state[key]


def reset_exam():
    clear_widget_keys("exam_radio_")
    st.session_state.exam_phase = "setup"
    st.session_state.exam_questions = []
    st.session_state.exam_answers = {}
    st.session_state.exam_marked = set()
    st.session_state.exam_idx = 0
    st.session_state.exam_start = 0.0
    st.session_state.exam_end = 0.0
    st.session_state.exam_result = None
    st.session_state.exam_plan = ""
    st.session_state.exam_confirm = False


def reset_for_new_pdf():
    """A new PDF was uploaded: clear everything that depended on the old one."""
    st.session_state.topics = []
    st.session_state.theory_cache = {}
    st.session_state.theory_done = set()
    st.session_state.teacher = None
    st.session_state.teacher_chat = []
    st.session_state.teacher_done = set()
    st.session_state.video_lesson = None
    st.session_state.video_done = set()
    st.session_state.teacher_cache = {}
    st.session_state.video_cache = {}
    st.session_state.tutor_cache = {}
    clear_widget_keys("quiz_", "t_check_")
    reset_exam()


def go(page):
    """Callback used by buttons to switch the sidebar page."""
    st.session_state.nav = page


# =====================================================================
# GEMINI
# =====================================================================
def get_secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return default


@st.cache_resource(show_spinner=False)
def get_client(api_key):
    return genai.Client(api_key=api_key)


def get_gemini_response(prompt):
    """Send a prompt to Gemini and return the text. The key stays in secrets.toml."""
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY was not found. Add it to .streamlit/secrets.toml."
        )
    client = get_client(api_key)
    model = get_secret("GEMINI_MODEL", DEFAULT_MODEL)

    last_error = None
    for _attempt in range(2):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            if response.text:
                return response.text
            raise RuntimeError("Gemini returned an empty response.")
        except Exception as e:
            last_error = e
            message = str(e)
            temporary = any(
                word in message
                for word in ("503", "UNAVAILABLE", "overloaded", "timed out")
            )
            if not temporary:
                break
            time.sleep(2)
    raise last_error


def parse_json(raw):
    """Turn Gemini's reply into a Python dict (handles ``` fences and extra text)."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("The AI reply did not contain valid JSON.")
    return json.loads(text[start:end + 1])


def parse_sections(raw, names):
    """Split a reply written with [[NAME]] markers into a dict."""
    parts = re.split(r"\[\[([A-Z_]+)\]\]", raw)
    sections = {name: "" for name in names}
    for i in range(1, len(parts) - 1, 2):
        name = parts[i].strip()
        if name in sections:
            sections[name] = parts[i + 1].strip()
    return sections


def show_ai_error(error, friendly="Something went wrong while contacting Gemini."):
    message = str(error)
    low = message.lower()
    st.error(friendly)
    if "api key" in low or "api_key" in low or "401" in message or "403" in message:
        st.info("Check that GEMINI_API_KEY in .streamlit/secrets.toml is correct.")
    elif "429" in message or "quota" in low or "resource_exhausted" in low:
        st.info("Your Gemini free quota is used up, so new AI content cannot be created right now. Topics and saved content still work. Daily limits reset at midnight Pacific time.")
    elif "404" in message or "not found" in low:
        st.info("The model name may be wrong. Set GEMINI_MODEL in secrets.toml.")
    with st.expander("Technical details"):
        st.code(message[:800])


# =====================================================================
# STUDY MATERIAL HELPERS
# =====================================================================
def split_chunks(text, size=CHUNK_SIZE):
    return [text[i:i + size] for i in range(0, len(text), size)]


def sample_text(limit=MAX_CONTEXT_CHARS):
    """Return up to `limit` characters spread evenly across the whole PDF."""
    text = st.session_state.pdf_text
    if len(text) <= limit:
        return text
    chunks = split_chunks(text)
    wanted = max(1, limit // CHUNK_SIZE)
    step = len(chunks) / wanted
    picked = [chunks[int(i * step)] for i in range(wanted)]
    return "\n...\n".join(picked)


def get_context(query, limit=MAX_CONTEXT_CHARS):
    """Return the parts of the PDF most related to `query` (simple keyword match)."""
    text = st.session_state.pdf_text
    if len(text) <= limit:
        return text
    words = set(re.findall(r"[a-zA-Z]{4,}", query.lower()))
    if not words:
        return sample_text(limit)
    chunks = split_chunks(text)
    scored = []
    for i, chunk in enumerate(chunks):
        low = chunk.lower()
        score = sum(min(low.count(w), 5) for w in words)
        scored.append((score, i))
    scored.sort(reverse=True)
    if scored[0][0] == 0:
        return sample_text(limit)
    wanted = max(1, limit // CHUNK_SIZE)
    best = sorted(i for _score, i in scored[:wanted])
    return "\n...\n".join(chunks[i] for i in best)


def topic_titles():
    return [t["title"] for t in st.session_state.topics]


def topic_summary(title):
    for t in st.session_state.topics:
        if t["title"] == title:
            return t.get("summary", "")
    return ""


CHAPTER_RE = re.compile(r"^(?:chapter|unit|module)\s*[-:]?\s*(\d{1,2}|[IVXLC]+)\b[\s:.\-–—]*(.*)$", re.I)
NUMBER_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})[.)]?\s+([A-Z][^=]{2,80})$")
SMALL_WORDS = {"a", "an", "and", "the", "of", "in", "on", "to", "for", "with", "vs", "or", "by"}
STOP_WORDS = set("this that with from which have will used using each into their there these "
                 "then than also when where such other more most some they been being only "
                 "example figure table page between about after before because while".split())


def looks_like_heading(line):
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", line)
    if not 1 <= len(words) <= 8 or not 4 <= len(line) <= 70 or line[-1] in ".,;?!=":
        return False
    if line.isupper():
        return True
    return (len(words) >= 2 and line[0].isupper()
            and all(w[0].isupper() or w.lower() in SMALL_WORDS for w in words))


def first_sentence(lines):
    text = " ".join(lines[:5])
    return re.split(r"(?<=[.!?])\s", text)[0][:180]


def extract_topics_offline(page_texts, outline):
    """Find chapters/topics with PDF bookmarks and heading patterns. No AI calls."""
    pages = [[" ".join(l.split()) for l in t.splitlines() if l.strip()] for t in page_texts]
    seen_on = {}
    for lines in pages:
        for line in set(lines):
            seen_on[line] = seen_on.get(line, 0) + 1
    repeated = {l for l, n in seen_on.items() if len(pages) > 3 and n > len(pages) * 0.4}
    lines = [l for p in pages for l in p if l not in repeated and not re.search(r"\.{4,}|(\. ){4,}", l)]

    numbered, plain, chapters = [], [], []
    chapter = "General"
    skip = False
    for i, line in enumerate(lines):
        if skip:
            skip = False
            continue
        following = lines[i + 1:i + 6]
        match = CHAPTER_RE.match(line)
        if match and len(line) <= 90:
            name = match.group(2).strip()
            if not name and following and looks_like_heading(following[0]):
                name, skip = following[0], True
            chapter = name or line
            chapters.append((chapter, chapter, first_sentence(following[int(skip):])))
            continue
        match = NUMBER_RE.match(line)
        if match:
            title = match.group(2).strip(" :-")
            # single numbers are often list items, so they must look like headings
            if len(title.split()) <= 10 and title[-1] not in ".,;?" and (
                    "." in match.group(1) or looks_like_heading(title)):
                numbered.append((chapter, title, first_sentence(following)))
                continue
        if looks_like_heading(line):
            plain.append((chapter, line.strip(" :-"), first_sentence(following)))

    bookmarks = [(c, t, "") for c, t in outline]
    if len(bookmarks) >= 3:
        found = bookmarks
    elif len(numbered) >= 3:
        found = numbered
    else:
        found = numbered + plain
        if len(found) < 3:
            found = chapters + found

    topics, used = [], set()
    for chap, title, summary in found:
        title = title[:80]
        if title.lower() not in used:
            used.add(title.lower())
            topics.append({"chapter": chap, "title": title, "summary": summary})
    if len(topics) >= 3:
        return topics[:40]
    return fallback_topics(page_texts)


def fallback_topics(page_texts):
    """No clear headings: split the PDF into sections named by their frequent words."""
    parts = [(f"page {i}", t) for i, t in enumerate(page_texts, start=1) if t.strip()]
    if len(parts) < 3:
        text = "\n".join(page_texts)
        parts = [(f"part {i + 1}", c) for i, c in enumerate(split_chunks(text, 3000)) if c.strip()]
    size = max(1, math.ceil(len(parts) / 10))
    topics = []
    for n, start in enumerate(range(0, len(parts), size), start=1):
        group = parts[start:start + size]
        text = " ".join(t for _, t in group)
        counts = {}
        for word in re.findall(r"[a-z]{4,}", text.lower()):
            if word not in STOP_WORDS:
                counts[word] = counts.get(word, 0) + 1
        keys = ", ".join(sorted(counts, key=counts.get, reverse=True)[:3]).title()
        where = group[0][0] if len(group) == 1 else f"{group[0][0]} to {group[-1][0]}"
        topics.append({"chapter": "General", "title": f"Section {n}: {keys or where}",
                       "summary": f"Covers {where} of the PDF."})
    return topics


def read_outline(reader):
    """Return (chapter, title) pairs from the PDF bookmarks, if it has any."""
    found = []

    def walk(items, chapter):
        last = chapter
        for item in items:
            if isinstance(item, list):
                walk(item, last)
            else:
                last = str(item.title).strip()
                if last:
                    found.append((chapter or last, last))

    try:
        walk(reader.outline, "")
    except Exception:
        return []
    return found


# ---------------- local saving (one JSON file per PDF) ----------------
SAVE_DIR = Path(__file__).parent / "studymate_offline_data"
SAVE_KEYS = ["topics", "theory_cache", "theory_done", "teacher", "teacher_chat",
             "teacher_done", "teacher_cache", "video_lesson", "video_cache", "video_done",
             "tutor_cache", "quiz_data", "quiz_submitted", "quiz_answers",
             "exam_result", "exam_questions", "exam_answers", "exam_difficulty"]


def int_keys(data):
    """JSON turns number keys into text; turn them back."""
    return {int(k) if k.isdigit() else k: v for k, v in data.items()}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_hook=int_keys)
    except (OSError, ValueError):
        return {}


def write_json(path, data):
    text = json.dumps(data, ensure_ascii=False)
    try:
        SAVE_DIR.mkdir(exist_ok=True)
        if path.exists() and path.read_text(encoding="utf-8") == text:
            return
        temp = path.with_suffix(".tmp")
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    except OSError as e:
        st.sidebar.warning(f"Could not save your progress: {e}")


def save_study():
    write_json(SAVE_DIR / "history.json", {"history": st.session_state.history})
    if not st.session_state.pdf_hash:
        return
    data = {}
    for key in SAVE_KEYS:
        if key in st.session_state:
            value = st.session_state[key]
            data[key] = sorted(value) if isinstance(value, set) else value
    if st.session_state.exam_phase != "finished":
        # keep the last finished exam while a new one is being set up or taken
        old = read_json(SAVE_DIR / f"{st.session_state.pdf_hash}.json")
        for key in [k for k in SAVE_KEYS if k.startswith("exam_")]:
            data[key] = old.get(key, data.get(key))
    write_json(SAVE_DIR / f"{st.session_state.pdf_hash}.json", data)


def load_study():
    data = read_json(SAVE_DIR / f"{st.session_state.pdf_hash}.json")
    for key in SAVE_KEYS:
        value = data.get(key)
        if value is not None:
            st.session_state[key] = set(value) if key.endswith("_done") else value
    if data.get("exam_result"):
        st.session_state.exam_phase = "finished"


def run_topic_extraction():
    """Extract topics from the PDF on this computer. Returns True on success."""
    topics = extract_topics_offline(st.session_state.pdf_page_texts,
                                    st.session_state.pdf_outline)
    if not topics:
        st.error("No readable text was found, so topics could not be extracted.")
        return False
    st.session_state.topics = topics
    return True


def load_pdf(raw, name):
    reader = PdfReader(BytesIO(raw))
    page_texts = [page.extract_text() or "" for page in reader.pages]
    digest = hashlib.sha256(raw).hexdigest()
    reset_for_new_pdf()
    st.session_state.pdf_text = "\n".join(page_texts)
    st.session_state.pdf_page_texts = page_texts
    st.session_state.pdf_outline = read_outline(reader)
    st.session_state.pdf_name = name
    st.session_state.pdf_pages = len(page_texts)
    st.session_state.pdf_hash = digest
    load_study()
    if not st.session_state.topics and st.session_state.pdf_text.strip():
        run_topic_extraction()
    SAVE_DIR.mkdir(exist_ok=True)
    (SAVE_DIR / f"{digest}.pdf").write_bytes(raw)
    write_json(SAVE_DIR / "last.json", {"hash": digest, "name": name})


def require_pdf():
    if not st.session_state.pdf_text:
        st.warning("Please upload a PDF first in the Study Material section.")
        st.button("📖 Go to Study Material", key="goto_material",
                  on_click=go, args=(P_MATERIAL,))
        return False
    st.caption(f"📄 Learning material: {st.session_state.pdf_name}")
    return True


def ensure_topics(key):
    if st.session_state.topics:
        return True
    st.info("Your AI teacher first needs to read the PDF and list its chapters and topics.")
    if st.button("🔍 Extract topics from my PDF", key=key, type="primary"):
        if run_topic_extraction():
            st.rerun()
    return False


# =====================================================================
# QUESTION GENERATION AND EVALUATION (quiz + mock exam)
# =====================================================================
def normalise_question(item):
    """Check one question from Gemini and clean it. Returns None if invalid."""
    try:
        question = str(item["question"]).strip()
        options = item["options"]
        if isinstance(options, list):
            options = dict(zip(LETTERS, options))
        options = {k: str(options[k]).strip() for k in LETTERS}
        correct = str(item["correct_answer"]).strip().upper()[:1]
        if not question or correct not in options:
            return None
        return {
            "question": question,
            "options": options,
            "correct_answer": correct,
            "explanation": str(item.get("explanation", "")).strip() or "No explanation provided.",
            "topic": str(item.get("topic", "General")).strip() or "General",
            "difficulty": str(item.get("difficulty", "Medium")).strip().title() or "Medium",
        }
    except Exception:
        return None


def difficulty_rule(difficulty):
    rules = {
        "Easy": "All questions must be EASY (definitions and direct recall).",
        "Medium": "All questions must be MEDIUM (understanding and application).",
        "Hard": "All questions must be HARD (analysis, comparison, tricky but fair distractors).",
        "Mixed": "Mix the levels: about 30% Easy, 40% Medium and 30% Hard.",
    }
    return rules.get(difficulty, rules["Mixed"])


def gemini_questions(total, difficulty="Mixed", focus_topics=None):
    """Generate `total` valid MCQs from the PDF (in batches for long exams)."""
    focus_topics = focus_topics or []
    if focus_topics:
        material = get_context(" ".join(focus_topics))
        focus_line = "Focus ONLY on these topics: " + ", ".join(focus_topics) + "."
    else:
        material = sample_text()
        focus_line = "Cover the whole material fairly across its different topics."

    known = topic_titles()
    if known:
        topic_hint = ("For the 'topic' field use one of these names whenever it fits: "
                      + "; ".join(known) + ".")
    else:
        topic_hint = "For the 'topic' field give a short topic name (2-4 words) from the material."

    questions = []
    seen = set()
    max_attempts = math.ceil(total / BATCH_SIZE) + 2
    attempts = 0

    while len(questions) < total and attempts < max_attempts:
        attempts += 1
        need = min(BATCH_SIZE, total - len(questions))
        avoid = ""
        if questions:
            avoid = "Do NOT repeat or rephrase these existing questions:\n" + "\n".join(
                "- " + q["question"][:120] for q in questions[-30:]
            )
        prompt = f"""
Create exactly {need} multiple-choice questions based ONLY on the following study material.

Return ONLY valid JSON. Do not use Markdown or code fences.

Use this exact structure:
{QUESTION_JSON_FORMAT}

Rules:
- Give exactly {need} questions.
- Give four options A, B, C and D. Only one option must be correct.
- {difficulty_rule(difficulty)}
- Set the "difficulty" field to Easy, Medium or Hard for each question.
- {focus_line}
- {topic_hint}
- Make questions clear and beginner-friendly. Spread the correct answers across A, B, C and D.
- The explanation must say why the correct option is right.
{avoid}

Study material:
{material}
"""
        try:
            data = parse_json(get_gemini_response(prompt))
        except ValueError:
            continue  # unreadable reply: try again
        for item in data.get("questions", []):
            q = normalise_question(item)
            if q and q["question"].lower() not in seen:
                seen.add(q["question"].lower())
                questions.append(q)
                if len(questions) == total:
                    break

    if len(questions) < total:
        raise ValueError(
            f"The AI produced only {len(questions)} valid questions out of {total}. "
            "Please try again."
        )
    return questions


def generate_questions(total, difficulty="Mixed", focus_topics=None):
    questions, source = smart(lambda: gemini_questions(total, difficulty, focus_topics),
                              lambda: local_questions(total, difficulty, focus_topics))
    st.session_state.question_source = source
    return questions


def letter_of(choice):
    """'B. some text' -> 'B'"""
    if not choice:
        return None
    return choice.split(".")[0].strip()


def evaluate(questions, picked):
    """picked = {question_index: 'A'/'B'/'C'/'D' or None}"""
    score = 0
    results = []
    topic_stats = {}
    for i, q in enumerate(questions):
        choice = picked.get(i)
        ok = choice == q["correct_answer"]
        score += 1 if ok else 0
        topic = q.get("topic") or "General"
        stats = topic_stats.setdefault(topic, [0, 0])
        stats[1] += 1
        stats[0] += 1 if ok else 0
        results.append({"index": i, "topic": topic, "picked": choice,
                        "correct": q["correct_answer"], "is_correct": ok})
    return score, results, topic_stats


def record_attempt(kind, score, total, topic_stats, difficulty="Mixed"):
    st.session_state.history.append({
        "type": kind,
        "when": datetime.now().strftime("%d %b %H:%M"),
        "score": score,
        "total": total,
        "percentage": round(score / total * 100, 1) if total else 0.0,
        "difficulty": difficulty,
        "topic_stats": {k: [v[0], v[1]] for k, v in topic_stats.items()},
        "pdf": st.session_state.pdf_name,
    })


def classify(percent):
    if percent >= STRONG_LIMIT:
        return "Strong"
    if percent >= WEAK_LIMIT:
        return "Average"
    return "Weak"


def topic_dataframe(topic_stats):
    rows = []
    for topic, (correct, total) in topic_stats.items():
        percent = round(correct / total * 100, 1) if total else 0.0
        rows.append({"Topic": topic, "Correct": correct, "Total": total,
                     "Accuracy (%)": percent, "Level": classify(percent)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Accuracy (%)").reset_index(drop=True)
    return df


def topic_bar_chart(df):
    fig = px.bar(
        df, x="Accuracy (%)", y="Topic", orientation="h", color="Level",
        color_discrete_map={"Strong": "#22c55e", "Average": "#f59e0b", "Weak": "#ef4444"},
        range_x=[0, 100], text="Accuracy (%)", hover_data=["Correct", "Total"],
    )
    fig.update_layout(height=max(280, 45 * len(df) + 80),
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def review_block(i, q, picked_letter):
    """Show one question with the student's answer, correct answer and explanation."""
    st.write(q["question"])
    if picked_letter == q["correct_answer"]:
        st.success("Correct! 🎉")
    elif picked_letter is None:
        st.warning("Not attempted.")
    else:
        st.error("Incorrect.")
    if picked_letter:
        st.write(f"Your answer: {picked_letter}. {q['options'][picked_letter]}")
    else:
        st.write("Your answer: Not attempted")
    st.write(f"Correct answer: {q['correct_answer']}. {q['options'][q['correct_answer']]}")
    st.info(f"Explanation: {q['explanation']}")


# =====================================================================
# VISUALS FOR VIDEO LESSONS (inline SVG, no extra libraries)
# =====================================================================
PALETTE = ["#6366f1", "#06b6d4", "#10b981", "#f59e0b", "#ec4899", "#8b5cf6", "#ef4444", "#14b8a6"]


def svg_text(text, x, y, width_chars, line_h, size, fill="#ffffff", max_lines=3, weight="600"):
    lines = textwrap.wrap(str(text), width=width_chars)[:max_lines] or [""]
    start = y - (len(lines) - 1) * line_h / 2
    out = []
    for i, line in enumerate(lines):
        out.append(
            f'<text x="{x:.1f}" y="{start + i * line_h:.1f}" text-anchor="middle" '
            f'dominant-baseline="middle" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}">{html.escape(line)}</text>'
        )
    return "".join(out)


def svg_flowchart(steps):
    steps = [str(s) for s in steps if str(s).strip()][:6]
    if len(steps) < 2:
        return ""
    n = len(steps)
    bw, bh, gap = 150, 84, 46
    width = n * bw + (n - 1) * gap + 20
    height = bh + 40
    parts = [
        f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
        f'style="width:100%;height:auto">',
        '<defs><marker id="arr" markerWidth="10" markerHeight="10" refX="8" refY="3" '
        'orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#facc15"/></marker></defs>',
    ]
    for i, step in enumerate(steps):
        x = 10 + i * (bw + gap)
        y = 20
        color = PALETTE[i % len(PALETTE)]
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="14" fill="{color}"/>')
        parts.append(svg_text(step, x + bw / 2, y + bh / 2, 16, 18, 15))
        if i < n - 1:
            ax1 = x + bw + 4
            ax2 = x + bw + gap - 4
            ay = y + bh / 2
            parts.append(f'<line x1="{ax1}" y1="{ay}" x2="{ax2}" y2="{ay}" '
                         f'stroke="#facc15" stroke-width="3" marker-end="url(#arr)"/>')
    parts.append("</svg>")
    return "".join(parts)


def svg_mindmap(center, branches):
    branches = [str(b) for b in branches if str(b).strip()][:8]
    if len(branches) < 2:
        return ""
    width, height = 700, 380
    cx, cy = width / 2, height / 2
    rx, ry = 255, 135
    n = len(branches)
    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
             f'style="width:100%;height:auto">']
    positions = []
    for i in range(n):
        angle = -math.pi / 2 + 2 * math.pi * i / n
        positions.append((cx + rx * math.cos(angle), cy + ry * math.sin(angle)))
    for x, y in positions:
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" '
                     f'stroke="#94a3b8" stroke-width="2"/>')
    parts.append(f'<ellipse cx="{cx}" cy="{cy}" rx="92" ry="44" fill="#6366f1" '
                 f'stroke="#c7d2fe" stroke-width="3"/>')
    parts.append(svg_text(center, cx, cy, 14, 18, 16, max_lines=3, weight="700"))
    for i, (x, y) in enumerate(positions):
        color = PALETTE[(i + 1) % len(PALETTE)]
        parts.append(f'<rect x="{x - 70:.1f}" y="{y - 24:.1f}" width="140" height="48" '
                     f'rx="12" fill="{color}"/>')
        parts.append(svg_text(branches[i], x, y, 16, 16, 13, max_lines=2))
    parts.append("</svg>")
    return "".join(parts)


def svg_bar_chart(title, labels, values):
    pairs = []
    for label, value in zip(labels, values):
        try:
            pairs.append((str(label), max(float(value), 0.0)))
        except (TypeError, ValueError):
            continue
    pairs = pairs[:8]
    if len(pairs) < 2:
        return ""
    width, height = 700, 360
    left, right, top, bottom = 50, 20, 56, 76
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_value = max(v for _l, v in pairs) or 1.0
    slot = plot_w / len(pairs)
    bar_w = min(80, slot * 0.6)
    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
             f'style="width:100%;height:auto">']
    parts.append(svg_text(title or "Chart", width / 2, 24, 50, 18, 18, "#fde68a", 1, "700"))
    base_y = top + plot_h
    parts.append(f'<line x1="{left}" y1="{base_y}" x2="{width - right}" y2="{base_y}" '
                 f'stroke="#94a3b8" stroke-width="2"/>')
    for i, (label, value) in enumerate(pairs):
        bar_h = value / max_value * plot_h
        x = left + i * slot + (slot - bar_w) / 2
        y = base_y - bar_h
        color = PALETTE[i % len(PALETTE)]
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
                     f'rx="6" fill="{color}"/>')
        shown = f"{value:g}"
        parts.append(svg_text(shown, x + bar_w / 2, y - 12, 10, 14, 14, "#ffffff", 1, "700"))
        parts.append(svg_text(label, x + bar_w / 2, base_y + 26, 12, 14, 12, "#e2e8f0", 2, "500"))
    parts.append("</svg>")
    return "".join(parts)


def render_visual(visual):
    """Turn the 'visual' spec from Gemini into SVG. Returns '' if not possible."""
    if not isinstance(visual, dict):
        return ""
    try:
        kind = str(visual.get("type", "none")).lower()
        if kind == "flowchart":
            return svg_flowchart(visual.get("steps", []))
        if kind == "mindmap":
            return svg_mindmap(visual.get("center", "Topic"), visual.get("branches", []))
        if kind == "bar_chart":
            return svg_bar_chart(visual.get("title", ""), visual.get("labels", []),
                                 visual.get("values", []))
    except Exception:
        return ""
    return ""


# =====================================================================
# VIDEO LESSON PLAYER (self-contained HTML with synchronized narration)
# =====================================================================
PLAYER_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>StudyMate AI Lesson</title>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:'Segoe UI',system-ui,Arial,sans-serif;background:transparent;color:#f8fafc}
.room{background:linear-gradient(160deg,#0f172a 0%,#1e1b4b 100%);border-radius:18px;padding:14px;border:1px solid #334155}
.top{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px}
.brand{font-weight:700;color:#c7d2fe}
.count{color:#94a3b8;font-size:.9rem}
.stage{display:grid;grid-template-columns:140px 1fr;gap:14px}
.teacher{background:rgba(255,255,255,.06);border-radius:14px;padding:10px;text-align:center;align-self:start}
.teacher small{color:#a5b4fc;display:block;margin-top:6px}
#mouth{transform-box:fill-box;transform-origin:center}
#avatar.talking #mouth{animation:talk .28s infinite alternate}
@keyframes talk{from{transform:scaleY(.5)}to{transform:scaleY(2.8)}}
.board{background:#0b3d2e;border:6px solid #8b5a2b;border-radius:12px;padding:16px 20px;min-height:360px;overflow:auto}
.board h2{margin:0 0 12px;color:#fde68a;font-size:1.45rem}
.content{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}
.content.single{grid-template-columns:1fr}
.board ul{margin:0 0 10px;padding-left:22px}
.board li{margin:8px 0;font-size:1.05rem;line-height:1.4;opacity:0;transform:translateX(-12px);transition:all .5s}
.board li.show{opacity:1;transform:none}
.example{background:rgba(250,204,21,.13);border-left:4px solid #facc15;padding:9px 12px;border-radius:6px;font-size:.97rem;opacity:0;transition:opacity .6s}
.example.show{opacity:1}
.visual{background:rgba(255,255,255,.07);border-radius:10px;padding:8px;opacity:0;transition:opacity .6s}
.visual.show{opacity:1}
.caption{margin:10px 0 6px;padding:8px 12px;background:rgba(0,0,0,.35);border-radius:8px;color:#e2e8f0;font-size:.92rem;line-height:1.45;max-height:92px;overflow:auto}
.progress{height:6px;background:#334155;border-radius:4px;overflow:hidden;margin:8px 0}
#bar{height:100%;width:0;background:linear-gradient(90deg,#6366f1,#22d3ee);transition:width .4s}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:center}
button{background:#334155;color:#fff;border:none;border-radius:10px;padding:9px 16px;font-size:.95rem;cursor:pointer}
button:hover:not(:disabled){background:#475569}
button:disabled{opacity:.4;cursor:default}
button.primary{background:#6366f1}
button.primary:hover{background:#4f46e5}
label{color:#cbd5e1;font-size:.9rem}
select{background:#1e293b;color:#fff;border:1px solid #475569;border-radius:6px;padding:4px}
@media(max-width:700px){.stage{grid-template-columns:1fr}.content{grid-template-columns:1fr}.teacher{display:none}}
</style></head><body>
<div class="room">
  <div class="top"><div class="brand">🏫 StudyMate AI Virtual Classroom</div><div class="count" id="count"></div></div>
  <div class="stage">
    <div class="teacher">
      <svg id="avatar" viewBox="0 0 120 170" width="110" xmlns="http://www.w3.org/2000/svg">
        <rect x="18" y="118" width="84" height="52" rx="22" fill="#6366f1"/>
        <polygon points="50,118 60,140 70,118" fill="#e0e7ff"/>
        <rect x="50" y="98" width="20" height="24" fill="#f1c9a5"/>
        <circle cx="60" cy="68" r="38" fill="#f6d3b3"/>
        <path d="M20 68 Q20 22 60 24 Q100 22 100 68 Q92 44 60 46 Q28 44 20 68Z" fill="#3b2a20"/>
        <circle cx="46" cy="70" r="4" fill="#1f2937"/><circle cx="74" cy="70" r="4" fill="#1f2937"/>
        <g fill="none" stroke="#1f2937" stroke-width="2"><circle cx="46" cy="70" r="10"/><circle cx="74" cy="70" r="10"/><path d="M56 70 H64"/></g>
        <ellipse id="mouth" cx="60" cy="92" rx="9" ry="3" fill="#9f1239"/>
      </svg>
      <small>Your AI Teacher</small>
    </div>
    <div class="board">
      <h2 id="title"></h2>
      <div class="content" id="content">
        <div><ul id="bullets"></ul><div class="example" id="example"></div></div>
        <div class="visual" id="visual"></div>
      </div>
    </div>
  </div>
  <div class="caption" id="caption"></div>
  <div class="progress"><div id="bar"></div></div>
  <div class="controls">
    <button id="prev">⏮ Prev</button>
    <button id="play" class="primary">▶ Start lesson</button>
    <button id="next">Next ⏭</button>
    <label>Speed <select id="speed"><option value="0.8">0.8x</option><option value="1" selected>1x</option><option value="1.25">1.25x</option><option value="1.5">1.5x</option></select></label>
    <label><input type="checkbox" id="cc" checked> Captions</label>
  </div>
</div>
<script>
const LESSON = __LESSON_JSON__;
const N = LESSON.slides.length;
let idx = 0, playing = false, finishedAll = false, speed = 1, timer = null, audio = new Audio();
const $ = id => document.getElementById(id);

function setTalking(on){ $('avatar').classList.toggle('talking', on); }
function updatePlayBtn(){ $('play').textContent = playing ? '⏸ Pause' : '▶ Play'; }

function renderSlide(i){
  idx = i;
  const s = LESSON.slides[i];
  $('title').textContent = s.title;
  const ul = $('bullets'); ul.innerHTML = '';
  s.bullets.forEach(b => { const li = document.createElement('li'); li.textContent = b; ul.appendChild(li); });
  const ex = $('example');
  ex.textContent = s.example ? '💡 Example: ' + s.example : '';
  ex.style.display = s.example ? 'block' : 'none';
  ex.classList.remove('show');
  const vis = $('visual');
  vis.innerHTML = s.svg || '';
  vis.style.display = s.svg ? 'block' : 'none';
  vis.classList.remove('show');
  $('content').classList.toggle('single', !s.svg);
  $('caption').textContent = s.narration;
  $('count').textContent = 'Slide ' + (i + 1) + ' of ' + N;
  $('bar').style.width = ((i + 1) / N * 100) + '%';
  $('prev').disabled = (i === 0);
  $('next').disabled = (i === N - 1);
}

function setReveal(f){
  if (f >= 0.05) $('visual').classList.add('show');
  const lis = document.querySelectorAll('#bullets li');
  lis.forEach((li, k) => { if (f >= 0.12 + 0.62 * k / Math.max(lis.length, 1)) li.classList.add('show'); });
  if (f >= 0.8) $('example').classList.add('show');
}
function revealAll(){ setReveal(1.01); }

function stopAll(){
  try { audio.pause(); } catch(e) {}
  if ('speechSynthesis' in window) speechSynthesis.cancel();
  clearInterval(timer);
  setTalking(false);
}

function finish(i){
  clearInterval(timer);
  revealAll();
  setTalking(false);
  if (playing && i < N - 1) {
    setTimeout(() => { if (playing) playSlide(i + 1); }, 700);
  } else {
    playing = false;
    finishedAll = (i === N - 1);
    updatePlayBtn();
  }
}

function playSlide(i){
  stopAll();
  renderSlide(i);
  setReveal(0);
  playing = true;
  finishedAll = false;
  updatePlayBtn();
  setTalking(true);
  const s = LESSON.slides[i];
  const words = s.narration.split(/\s+/).length;
  if (s.audio) {
    audio = new Audio(s.audio);
    audio.playbackRate = speed;
    audio.ontimeupdate = () => { if (audio.duration) setReveal(audio.currentTime / audio.duration); };
    audio.onended = () => finish(i);
    audio.play().catch(() => { playing = false; updatePlayBtn(); setTalking(false); revealAll(); });
  } else if ('speechSynthesis' in window) {
    const u = new SpeechSynthesisUtterance(s.narration);
    u.rate = speed; u.lang = LESSON.lang;
    const est = Math.max(4, words / 2.4 / speed);
    const t0 = Date.now();
    timer = setInterval(() => setReveal(Math.min(1, (Date.now() - t0) / 1000 / est)), 200);
    u.onend = () => finish(i);
    speechSynthesis.speak(u);
  } else {
    const est = Math.max(6, words / 2.4 / speed);
    const t0 = Date.now();
    timer = setInterval(() => {
      const f = (Date.now() - t0) / 1000 / est;
      setReveal(Math.min(1, f));
      if (f >= 1) finish(i);
    }, 200);
  }
}

function canResume(){
  const s = LESSON.slides[idx];
  return !!(s.audio && audio.src && audio.currentTime > 0 && !audio.ended);
}

function togglePlay(){
  if (playing) {
    playing = false;
    if (LESSON.slides[idx].audio) { audio.pause(); setTalking(false); } else { stopAll(); }
    updatePlayBtn();
  } else if (canResume()) {
    playing = true; audio.play(); setTalking(true); updatePlayBtn();
  } else if (finishedAll) {
    playSlide(0);
  } else {
    playSlide(idx);
  }
}

function goTo(n){
  if (n < 0 || n >= N) return;
  const wasPlaying = playing;
  stopAll();
  audio = new Audio();
  if (wasPlaying) { playSlide(n); }
  else { playing = false; finishedAll = false; updatePlayBtn(); renderSlide(n); revealAll(); }
}

$('play').onclick = togglePlay;
$('prev').onclick = () => goTo(idx - 1);
$('next').onclick = () => goTo(idx + 1);
$('speed').onchange = e => { speed = parseFloat(e.target.value); audio.playbackRate = speed; };
$('cc').onchange = e => { $('caption').style.display = e.target.checked ? 'block' : 'none'; };

renderSlide(0);
revealAll();
</script></body></html>"""


def build_player_html(slides, lang_code):
    payload = {
        "lang": lang_code,
        "slides": [
            {key: s[key] for key in ("title", "bullets", "example", "svg", "narration", "audio")}
            for s in slides
        ],
    }
    data = json.dumps(payload, ensure_ascii=False)
    data = data.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return PLAYER_TEMPLATE.replace("__LESSON_JSON__", data)


def clean_for_speech(text):
    text = re.sub(r"[*_`#>]", "", str(text))
    return re.sub(r"\s+", " ", text).strip()


def make_audio(text, lang_code, tld):
    """Text-to-speech with gTTS. Returns a base64 data URL."""
    if gTTS is None:
        raise RuntimeError("gTTS is not installed.")
    buffer = BytesIO()
    accent = tld if lang_code == "en" else "com"
    gTTS(text=clean_for_speech(text), lang=lang_code, tld=accent).write_to_fp(buffer)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:audio/mpeg;base64," + encoded


VIDEO_JSON_FORMAT = """{
  "slides": [
    {
      "title": "Slide title",
      "bullets": ["Short point 1", "Short point 2", "Short point 3"],
      "example": "One short real-life example (or empty string)",
      "narration": "60 to 90 words spoken by the teacher, natural and friendly, no Markdown",
      "visual": {"type": "flowchart", "steps": ["Step 1", "Step 2", "Step 3"]}
    }
  ]
}"""


def build_video_lesson(topic, n_slides, language, accent, voice):
    """Create slides with Gemini, record narration, and build the player."""
    context = get_context(topic + " " + topic_summary(topic))
    prompt = f"""
You are a friendly teacher creating a narrated visual lesson on the topic "{topic}"
using ONLY the study material below.

Write all slide text and narration in {language}.
Return ONLY valid JSON (no Markdown, no code fences). Keep the JSON keys in English.

Structure:
{VIDEO_JSON_FORMAT}

Rules:
- Create exactly {n_slides} slides. Slide 1 introduces the topic and should use a mindmap visual.
  The last slide is a short summary/recap.
- Each slide has 3 to 4 short bullets (maximum 12 words each).
- "visual" must be ONE of:
    {{"type": "flowchart", "steps": ["...", "..."]}}   (3 to 6 steps, max 4 words each; for processes)
    {{"type": "mindmap", "center": "...", "branches": ["...", "..."]}}   (3 to 7 branches, max 4 words each)
    {{"type": "bar_chart", "title": "...", "labels": ["..."], "values": [1, 2]}}   (ONLY if the material contains numbers to compare)
    {{"type": "none"}}
- Use a flowchart wherever the material describes steps or a process.
- Never invent facts or numbers that are not in the material.
- Narration must explain the slide in simple words and must not read the bullets word for word.

STUDY MATERIAL:
{context}
"""
    with st.spinner("Designing the slides..."):
        data, source = smart(lambda: parse_json(get_gemini_response(prompt)),
                             lambda: local_video_data(topic, n_slides))
    if source == LOCAL:
        language = "English"

    slides = []
    for item in data.get("slides", [])[:n_slides]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip() or topic
        bullets = [str(b).strip() for b in item.get("bullets", []) if str(b).strip()][:5]
        narration = str(item.get("narration", "")).strip() or (title + ". " + " ".join(bullets))
        slides.append({
            "title": title,
            "bullets": bullets,
            "example": str(item.get("example", "") or "").strip(),
            "narration": narration,
            "svg": render_visual(item.get("visual")),
            "audio": "",
        })
    if not slides:
        raise ValueError("The AI did not return any slides. Please try again.")

    failures = 0
    lang_code = LANGUAGES[language]
    if voice != "Browser voice":
        progress = st.progress(0.0, text="Recording the AI teacher's voice...")
        for i, slide in enumerate(slides):
            for _try in range(2):
                try:
                    slide["audio"] = (offline_audio(slide["narration"]) if voice.startswith("Offline")
                                      else make_audio(slide["narration"], lang_code, ACCENTS[accent]))
                    break
                except Exception:
                    slide["audio"] = ""
            if not slide["audio"]:
                failures += 1
            progress.progress((i + 1) / len(slides), text=f"Recorded voice for slide {i + 1} of {len(slides)}")
        progress.empty()

    return {
        "topic": topic,
        "slides": slides,
        "html": build_player_html(slides, lang_code),
        "voice_failures": failures,
        "used_gtts": voice != "Browser voice",
        "source": source,
    }


# =====================================================================
# LOCAL (OFFLINE) ENGINE: rules + keyword retrieval. This is NOT a language model.
# =====================================================================
LOCAL, GEMINI = "local", "gemini"
STOP = STOP_WORDS | set(
    "a an the of in on to for is are was were be am do does did what why how who when which "
    "explain define describe tell me about give please it its and or as at by can could would "
    "should between difference simple words meaning concept topic briefly detail you your we our "
    "they he she his her not no if so but has had may might must will shall there here".split())


def use_gemini():
    return bool(genai and st.session_state.get("use_gemini") and get_secret("GEMINI_API_KEY"))


def mode():
    return GEMINI if use_gemini() else LOCAL


def badge(source):
    if source == GEMINI:
        st.caption("✨ Generated by Gemini (optional online AI)")
    else:
        st.caption("💻 Made on this computer from your PDF using rules and keyword search (not an AI language model)")


def smart(online, offline):
    """Use Gemini only if switched on; otherwise, or if it fails, work locally."""
    if use_gemini():
        try:
            return online(), GEMINI
        except Exception as e:
            st.toast(f"Gemini unavailable, using local mode. ({str(e)[:80]})")
    return offline(), LOCAL


def stem(word):
    for end in ("ing", "es", "ed", "s"):
        if word.endswith(end) and len(word) - len(end) >= 3:
            return word[:-len(end)]
    return word


def terms(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in STOP]


def sentences(text):
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.sub(r"[•●▪◦➢❖\uf0b7\uf0d8]", "\n• ", text)
    blocks, current = [], ""
    for line in (" ".join(l.split()) for l in text.splitlines()):
        if not line or line.startswith("•") or looks_like_heading(line) or CHAPTER_RE.match(line) or (
                len(line.split()) <= 3 and line[0].isupper() and line[-1] not in ".,;:!?"):
            blocks.append(current)
            current = line.lstrip("• ") if line.startswith("•") else ""
        else:
            current += " " + line
    blocks.append(current)
    found, seen = [], set()
    for block in blocks:
        for s in re.split(r"(?<=[.!?])\s+", block.strip()):
            if 30 <= len(s) <= 400 and len(s.split()) >= 5 and s.lower() not in seen:
                seen.add(s.lower())
                found.append(s)
    return found


def section_text(title):
    """Text under the topic's heading; otherwise the passages that best match it."""
    lines = [" ".join(l.split()) for l in st.session_state.pdf_text.splitlines() if l.strip()]
    others = {t.lower() for t in topic_titles() if t != title}
    best = ""
    for i, line in enumerate(lines):
        low = line.lower()
        if title.lower() in low and len(low) <= len(title) + 20:
            body = []
            for nxt in lines[i + 1:i + 150]:
                if any(o in nxt.lower() and len(nxt) <= len(o) + 12 for o in others):
                    break
                body.append(nxt)
            if len("\n".join(body)) > len(best):
                best = "\n".join(body)
    if len(best) >= 200:
        return best
    query = set(terms(title + " " + topic_summary(title)))
    chunks = split_chunks(st.session_state.pdf_text, 1500)
    order = sorted(range(len(chunks)), key=lambda i: -sum(t in query for t in terms(chunks[i])))
    return "\n".join(chunks[i] for i in sorted(order[:3]))


def key_terms(text, limit=30):
    counts, shown = {}, {}
    for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", text):
        low = w.lower()
        if low not in STOP:
            counts[low] = counts.get(low, 0) + 1
            shown.setdefault(low, w)
    return [shown[w] for w in sorted(counts, key=counts.get, reverse=True)[:limit]]


DEF_RE = re.compile(r"\b(is|are) (a|an|the)\b|\bis defined as\b|\brefers to\b|\bknown as\b|\bmeans\b", re.I)
EX_RE = re.compile(r"for example|for instance|e\.g\.|such as|consider ", re.I)


def study_pack(title):
    sents = sentences(section_text(title))
    if not sents:
        raise ValueError("No readable sentences were found for this topic.")
    keys = key_terms(" ".join(sents), 8)
    ranked = sorted(sents, key=lambda s: -sum(k.lower() in s.lower() for k in keys) / math.sqrt(len(s.split())))
    top = set(ranked[:12])
    name = set(terms(title))
    defs = sorted((s for s in sents if DEF_RE.search(s)), key=lambda s: -len(name & set(terms(s))))
    return {"all": sents, "keys": keys or [title], "points": [s for s in sents if s in top],
            "defs": defs[:3] or sents[:1], "examples": [s for s in sents if EX_RE.search(s)][:3]}


def bullets(items):
    return "\n".join(f"- {s}" for s in items)


def shorten(text, words=14):
    parts = text.split()
    return " ".join(parts[:words]) + ("..." if len(parts) > words else "")


def local_theory(topic):
    p = study_pack(topic)
    theory = (f"## Definition\n{bullets(p['defs'])}\n\n## Explanation\n{' '.join(p['points'][:6])}\n\n"
              f"## Key Concepts\n{bullets(p['keys'])}\n\n## Example\n"
              + (bullets(p["examples"]) if p["examples"] else
                 "The PDF gives no explicit example here. Try writing your own for: " + p["keys"][0]))
    for heading, word in (("Advantages", r"\badvantages?\b|\bbenefits?\b"),
                          ("Disadvantages", r"disadvantage|drawback|limitation"),
                          ("Applications", r"application|used (in|for)")):
        hits = [s for s in p["all"] if re.search(word, s, re.I)][:5]
        if hits:
            theory += f"\n\n## {heading}\n{bullets(hits)}"
    theory += f"\n\n## Important Points\n{bullets(p['points'][:6])}"
    exam = (f"**Likely questions**\n- 2 marks: Define {topic}.\n- 5 marks: Explain {topic} with an example.\n"
            f"- 10 marks: Discuss {topic} in detail.\n\n**Keywords to use:** {', '.join(p['keys'])}\n\n"
            "**Answer outline:** definition → explanation → key points → example/diagram → conclusion.")
    return {"THEORY": theory, "SUMMARY": " ".join(p["points"][:5]),
            "REVISION": bullets(shorten(s, 22) for s in p["points"][:10]), "EXAM": exam}


def local_questions(total, difficulty="Mixed", focus=None):
    """Fill-in-the-blank and definition MCQs made from real PDF sentences."""
    rng = random.Random()
    titles = focus or topic_titles()
    vocabulary = key_terms(st.session_state.pdf_text, 80)
    pools = []
    for title in (titles or ["General"]):
        text = section_text(title) if titles else st.session_state.pdf_text
        found = sentences(text)
        rng.shuffle(found)
        pools.append((title, found))
    rng.shuffle(pools)
    questions, seen = [], set()
    while len(questions) < total and any(found for _, found in pools):
        for title, found in pools:
            if not found or len(questions) >= total:
                continue
            s = found.pop()
            level = difficulty if difficulty != "Mixed" else ["Easy", "Medium", "Hard"][len(questions) % 3]
            present = [w for w in vocabulary if re.search(rf"\b{re.escape(w)}\b", s)]
            if s in seen or not present:
                continue
            # Easy blanks the commonest word; Hard blanks a rarer one with look-alike options
            answer = present[0] if level == "Easy" else present[-1] if level == "Hard" else rng.choice(present)
            others = [w for w in vocabulary if stem(w.lower()) != stem(answer.lower())
                      and w.lower() not in s.lower()]
            if len(others) < 3:
                continue
            if level == "Hard":
                others = sorted(others, key=lambda w: abs(len(w) - len(answer)))[:8]
            choices = rng.sample(others, 3) + [answer]
            rng.shuffle(choices)
            blanked = re.sub(rf"\b{re.escape(answer)}\b", "_____", s)
            lead = "Which term is being described?" if DEF_RE.search(s) else "Fill in the blank:"
            seen.add(s)
            questions.append({
                "question": f"{lead} {blanked}", "options": dict(zip(LETTERS, choices)),
                "correct_answer": LETTERS[choices.index(answer)], "topic": title, "difficulty": level,
                "explanation": f"The PDF says: \"{s}\""})
    if not questions:
        raise ValueError("This PDF does not have enough readable text to make questions.")
    return questions


def local_lesson(topic):
    p = study_pack(topic)
    try:
        checks = local_questions(12, "Easy", [topic])
    except ValueError:
        checks = []
    points = p["points"] or p["all"]
    size = max(1, math.ceil(len(points) / 4))
    steps = []
    for n, start in enumerate(range(0, len(points), size)):
        check = None
        if n < len(checks):
            q = checks[n]
            right = q["options"][q["correct_answer"]]
            options = [v for v in q["options"].values() if v != right][:2] + [right]
            random.shuffle(options)
            check = {"question": q["question"], "options": dict(zip("ABC", options)),
                     "correct_answer": "ABC"[options.index(right)],
                     "hint": f"The word starts with '{right[0]}'.", "explanation": q["explanation"]}
        steps.append({"title": f"Step {n + 1}: {p['keys'][n % len(p['keys'])].title()}",
                      "explanation": bullets(points[start:start + size]),
                      "example": p["examples"][n] if n < len(p["examples"]) else "", "check": check})
    return {"intro": f"Let's learn **{topic}**.\n\n**Learning objectives:** define it, explain its main "
                     f"points, and use these words: {', '.join(p['keys'][:4])}.",
            "steps": steps, "recap": bullets(shorten(s) for s in points[:4]),
            "encouragement": "Well done! Now try the Practice Quiz."}


def simpler(text):
    swaps = {"utilize": "use", "utilizes": "uses", "approximately": "about", "therefore": "so",
             "however": "but", "demonstrate": "show", "numerous": "many", "facilitate": "help"}
    for hard, easy in swaps.items():
        text = re.sub(rf"\b{hard}\b", easy, text, flags=re.I)
    parts = [x.strip(" -•") for x in re.split(r"[;\n]|(?<=[.!?])\s|, which |, and ", text)]
    return "In short points:\n\n" + bullets(x for x in parts if len(x) > 8)


def local_answer(question, chosen="Entire study material"):
    """Keyword retrieval. Says 'not found' when the PDF does not cover the question."""
    missing = ("I could not find the answer to this in your PDF, so I will not guess. "
               "Try different keywords from your material.")
    query = set(terms(question))
    topic_chosen = chosen != "Entire study material"
    if not query and topic_chosen:
        query = set(terms(chosen))
    sents = sentences(section_text(chosen) if topic_chosen else st.session_state.pdf_text)
    if not query or not sents:
        return missing
    sets = [set(terms(s)) for s in sents]
    rare = {w: math.log(1 + len(sents) / (1 + sum(w in s for s in sets))) for w in query}
    best_score, best_i = 0, None
    for i in range(len(sents)):
        window = set().union(*sets[i:i + 3])
        if len(query & window) / len(query) < 0.6:
            continue
        score = sum(rare[w] for w in query & sets[i]) * 2 + sum(rare[w] for w in query & window)
        score += 2 if DEF_RE.search(sents[i]) and query & sets[i] else 0
        if score > best_score:
            best_score, best_i = score, i
    if best_i is None:
        return missing
    found = sents[best_i:best_i + 4]
    return (f"**Simple answer (from your PDF):** {found[0]}\n\n**More detail:**\n{bullets(found[1:])}\n\n"
            "*These are the most relevant sentences found by keyword search.*")


def local_video_data(topic, n_slides):
    p = study_pack(topic)
    keys = p["keys"][:6]
    mind = {"type": "mindmap", "center": topic, "branches": keys}
    flow = {"type": "flowchart", "steps": keys[:5]}

    def slide(title, items, visual, example=""):
        return {"title": title, "bullets": [shorten(s, 12) for s in items], "example": example,
                "narration": f"{title}. " + " ".join(items), "visual": visual}

    example = p["examples"][0] if p["examples"] else ""
    slides = [slide(f"Introduction to {topic}", p["defs"][:2], mind)]
    middle = [s for s in p["points"] if s not in p["defs"][:2]] or p["all"]
    for n in range(n_slides - 2):
        chunk = middle[n * 2:n * 2 + 2]
        if not chunk:
            break
        slides.append(slide(f"Key idea {n + 1}", chunk, flow if n % 2 else mind, example if n == 0 else ""))
    slides.append(slide("Recap", p["points"][:3], {"type": "flowchart", "steps": ["Define", "Explain", "Example", "Revise"]}))
    return {"slides": slides}


def offline_audio(text):
    """Windows/system voice via pyttsx3, run in a separate process so Streamlit never freezes."""
    code = ("import sys,pyttsx3;e=pyttsx3.init();"
            "e.save_to_file(open(sys.argv[1],encoding='utf-8').read(),sys.argv[2]);e.runAndWait()")
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "text.txt", Path(folder) / "voice.wav"
        source.write_text(clean_for_speech(text), encoding="utf-8")
        subprocess.run([sys.executable, "-c", code, str(source), str(target)],
                       check=True, timeout=90, capture_output=True)
        return "data:audio/wav;base64," + base64.b64encode(target.read_bytes()).decode("ascii")


def local_plan(result):
    weak, average = revision_recommendations(result["topic_stats"])
    names = [t for t, _c, _n in weak + average]
    lines = [f"**Day {d}:** revise {', '.join(names[d - 1::3]) or 'your notes'}, then take a 5-question quiz."
             for d in (1, 2, 3)]
    return "### 3-day revision plan\n" + bullets(lines) + "\n\nExam day: read all questions first, answer easy ones first."


# =====================================================================
# PAGE: HOME
# =====================================================================
def feature_card(icon, title, text):
    return (f'<div class="card"><div class="card-icon">{icon}</div>'
            f'<h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>')


def page_home():
    st.markdown(
        '<div class="hero"><h1>🏫 Welcome to StudyMate AI</h1>'
        "<p>Your AI-powered virtual classroom: read, listen, watch, practise and track your progress.</p></div>",
        unsafe_allow_html=True,
    )

    if st.session_state.pdf_text:
        st.success(f"📄 Study material loaded: {st.session_state.pdf_name}")
    else:
        st.info("Step 1: upload your study PDF to begin learning with your AI teacher.")
        st.button("📖 Upload study material", key="home_upload", type="primary",
                  on_click=go, args=(P_MATERIAL,))

    st.markdown("### 🎓 Choose how you want to learn")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(feature_card("📘", "Theory Mode", "Read detailed, topic-wise notes with summaries, revision notes and exam points."), unsafe_allow_html=True)
        st.button("Open Theory Mode", key="home_theory", on_click=go, args=(P_THEORY,))
    with c2:
        st.markdown(feature_card("👩‍🏫", "AI Teacher Mode", "Learn step by step with examples, quick checks and doubts answered any time."), unsafe_allow_html=True)
        st.button("Open AI Teacher", key="home_teacher", on_click=go, args=(P_TEACHER,))
    with c3:
        st.markdown(feature_card("🎬", "Video Lesson Mode", "Watch narrated slides with diagrams, flowcharts and mind maps."), unsafe_allow_html=True)
        st.button("Open Video Lesson", key="home_video", on_click=go, args=(P_VIDEO,))

    st.markdown("### 🏆 Practise and measure")
    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown(feature_card("📝", "Practice Quiz", "5, 10 or 15 questions with instant explanations after submission."), unsafe_allow_html=True)
        st.button("Open Practice Quiz", key="home_quiz", on_click=go, args=(P_QUIZ,))
    with c5:
        st.markdown(feature_card("🎓", "Mock Exam", "A timed full-length exam with navigation, review marks and weak-area analysis."), unsafe_allow_html=True)
        st.button("Open Mock Exam", key="home_exam", on_click=go, args=(P_EXAM,))
    with c6:
        st.markdown(feature_card("📊", "Performance Analytics", "Charts of scores, strong and weak topics and what to revise next."), unsafe_allow_html=True)
        st.button("Open Analytics", key="home_stats", on_click=go, args=(P_STATS,))

    st.caption("Tip: you can still use 🤖 Ask Tutor from the sidebar to ask any question about your PDF.")


# =====================================================================
# PAGE: STUDY MATERIAL
# =====================================================================
def page_material():
    st.header("📖 Upload Study Material")

    uploaded_file = st.file_uploader("Choose your study PDF", type=["pdf"])

    if uploaded_file:
        digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
        if digest != st.session_state.pdf_hash:
            with st.spinner("Reading your PDF..."):
                try:
                    load_pdf(uploaded_file.getvalue(), uploaded_file.name)
                except Exception as e:
                    st.error(f"Could not read the PDF: {e}")

        if not st.session_state.pdf_text.strip():
            st.warning("No readable text was found. This may be a scanned PDF.")

    if st.session_state.pdf_text.strip():
        st.success("Your PDF has been uploaded and read successfully!")
        m1, m2, m3 = st.columns(3)
        m1.metric("File", st.session_state.pdf_name[:28])
        m2.metric("Pages", st.session_state.pdf_pages)
        m3.metric("Extracted characters", f"{len(st.session_state.pdf_text):,}")
        st.info("Your AI teacher can now answer questions, teach and test you from this study material.")

        with st.expander("Preview extracted text"):
            st.text(st.session_state.pdf_text[:2000])

        st.subheader("🗂️ Chapters and topics")
        label = "🔄 Re-extract topics" if st.session_state.topics else "🔍 Extract chapters and topics"
        if st.button(label, key="material_extract", type="primary"):
            run_topic_extraction()

        if st.session_state.topics:
            for i, topic in enumerate(st.session_state.topics, start=1):
                st.markdown(f"**{i}. {topic['title']}**  \n"
                            f"<small>{html.escape(topic['chapter'])} - {html.escape(topic['summary'])}</small>",
                            unsafe_allow_html=True)
            st.success("Topics are ready! Choose a learning mode from the sidebar.")
        else:
            st.caption("Extract topics once. Theory, Teacher, Video and Analytics use them.")


# =====================================================================
# PAGE: THEORY MODE
# =====================================================================
def generate_theory(topic):
    context = get_context(topic + " " + topic_summary(topic))
    prompt = f"""
You are an expert teacher. Write beginner-friendly study notes on the topic "{topic}"
using the study material below as the main source.

Write the answer in four parts. Start each part with its marker on its own line,
exactly as shown: [[THEORY]], [[SUMMARY]], [[REVISION]], [[EXAM]].

[[THEORY]]
Detailed Markdown notes with these headings (## level):
## Definition
## Explanation
## Key Concepts
## Example
Then add these only where they are relevant to the topic:
## Advantages
## Disadvantages
## Applications
## Important Points

[[SUMMARY]]
A short summary of 4 to 6 sentences.

[[REVISION]]
Quick revision notes as 8 to 12 bullet points (one line each).

[[EXAM]]
Exam-oriented points: likely questions, keywords to include in answers,
common mistakes and a 2-mark / 5-mark / 10-mark answer outline.

Rules:
- Stay grounded in the study material. If something is not in it, say
  "(general knowledge)" instead of pretending it came from the PDF.
- Use simple language, short paragraphs and Markdown formatting.

STUDY MATERIAL:
{context}
"""
    raw = get_gemini_response(prompt)
    sections = parse_sections(raw, ["THEORY", "SUMMARY", "REVISION", "EXAM"])
    if not sections["THEORY"]:
        sections["THEORY"] = raw
    return sections


def page_theory():
    st.header("📘 Theory Mode - Read and Learn")
    st.caption("Detailed topic-wise notes from your PDF, with summaries, revision notes and exam points.")
    if not require_pdf():
        return
    if not ensure_topics("theory_extract"):
        return

    titles = topic_titles()
    topic = st.selectbox("Choose a topic", titles, key="theory_topic")
    summary = topic_summary(topic)
    if summary:
        st.caption(summary)

    if st.button("📘 Generate theory notes", key="theory_generate", type="primary"):
        try:
            if st.session_state.theory_cache.get(topic, {}).get("source") == mode():
                st.toast("Opened your saved notes.")
            else:
              with st.spinner("Writing your notes..."):
                notes, source = smart(lambda: generate_theory(topic), lambda: local_theory(topic))
                st.session_state.theory_cache[topic] = {**notes, "source": source}
            st.session_state.theory_done.add(topic)
        except Exception as e:
            show_ai_error(e, "Could not generate the theory notes.")

    notes = st.session_state.theory_cache.get(topic)
    if not notes:
        st.info("Press the button to generate notes for this topic.")
        return

    badge(notes.get("source", LOCAL))
    tab1, tab2, tab3, tab4 = st.tabs(["📘 Theory", "🧾 Summary", "📝 Revision Notes", "🎯 Exam Points"])
    with tab1:
        st.markdown(notes["THEORY"])
    with tab2:
        st.markdown(notes["SUMMARY"] or "No summary was generated.")
    with tab3:
        st.markdown(notes["REVISION"] or "No revision notes were generated.")
    with tab4:
        st.markdown(notes["EXAM"] or "No exam points were generated.")

    combined = (f"# {topic}\n\n{notes['THEORY']}\n\n## Summary\n{notes['SUMMARY']}\n\n"
                f"## Revision Notes\n{notes['REVISION']}\n\n## Exam Points\n{notes['EXAM']}\n")
    st.download_button("⬇️ Download notes (Markdown)", data=combined.encode("utf-8"),
                       file_name=f"{re.sub(r'[^A-Za-z0-9]+', '_', topic)}_notes.md",
                       mime="text/markdown", key="theory_download")


# =====================================================================
# PAGE: AI TEACHER MODE
# =====================================================================
TEACHER_JSON_FORMAT = """{
  "intro": "A warm 2-3 sentence welcome that says what the student will learn",
  "steps": [
    {
      "title": "Step title",
      "explanation": "Clear step-by-step explanation in simple language (Markdown allowed)",
      "real_life_example": "A relatable real-life example",
      "check": {
        "question": "A small question to check understanding",
        "options": {"A": "Option", "B": "Option", "C": "Option"},
        "correct_answer": "A",
        "hint": "A gentle hint",
        "explanation": "Why the answer is correct"
      }
    }
  ],
  "recap": "A short recap of the whole lesson in 3-5 bullet points (Markdown)",
  "encouragement": "A short encouraging closing message"
}"""


def generate_lesson(topic):
    context = get_context(topic + " " + topic_summary(topic))
    prompt = f"""
You are StudyMate AI, a friendly, patient and encouraging personal teacher.
Teach the topic "{topic}" to a beginner using the study material below.

Return ONLY valid JSON (no Markdown fences) in this structure:
{TEACHER_JSON_FORMAT}

Rules:
- Create 4 to 6 steps that build on each other from basics to the full idea.
- Use simple language and a real-life example in every step.
- Every step needs a "check" question with exactly 3 options (A, B, C).
- Stay grounded in the study material. Do not invent facts.
- Keep a warm, encouraging tone.

STUDY MATERIAL:
{context}
"""
    data = parse_json(get_gemini_response(prompt))
    steps = []
    for item in data.get("steps", []):
        if not isinstance(item, dict):
            continue
        step = {
            "title": str(item.get("title", "")).strip() or "Let's learn",
            "explanation": str(item.get("explanation", "")).strip(),
            "example": str(item.get("real_life_example", "")).strip(),
            "check": None,
        }
        if not step["explanation"]:
            continue
        check = item.get("check")
        if isinstance(check, dict):
            try:
                options = {k: str(check["options"][k]).strip() for k in ("A", "B", "C")}
                answer = str(check["correct_answer"]).strip().upper()[:1]
                if answer in options and str(check.get("question", "")).strip():
                    step["check"] = {
                        "question": str(check["question"]).strip(),
                        "options": options,
                        "correct_answer": answer,
                        "hint": str(check.get("hint", "")).strip(),
                        "explanation": str(check.get("explanation", "")).strip(),
                    }
            except Exception:
                step["check"] = None
        steps.append(step)
    if not steps:
        raise ValueError("The AI did not return a usable lesson. Please try again.")
    return {
        "intro": str(data.get("intro", "")).strip(),
        "steps": steps,
        "recap": str(data.get("recap", "")).strip(),
        "encouragement": str(data.get("encouragement", "")).strip(),
    }


def teacher_next():
    ts = st.session_state.teacher
    if ts:
        ts["idx"] = min(ts["idx"] + 1, len(ts["lesson"]["steps"]))


def teacher_back():
    ts = st.session_state.teacher
    if ts:
        ts["idx"] = max(ts["idx"] - 1, 0)


def teacher_restart():
    ts = st.session_state.teacher
    if ts:
        ts["idx"] = 0
        ts["results"] = {}
        ts["first_try"] = {}
        ts["alt"] = {}
        clear_widget_keys("t_check_")


def teacher_reexplain(ts, idx):
    styles = [
        "using a simple real-life analogy",
        "in even simpler words, as if explaining to a 12-year-old",
        "as a very short story",
        "step by step with a tiny worked example",
    ]
    already = ts["alt"].get(idx, [])
    style = styles[len(already) % len(styles)]
    step = ts["lesson"]["steps"][idx]
    prompt = f"""
You are a friendly teacher. The student found this explanation difficult.

Topic: {ts['topic']}
Step: {step['title']}
Original explanation: {step['explanation']}

Explain the same idea again {style}. Keep it under 120 words.
Do not repeat the original wording. Use the study material's meaning only.
"""
    with st.spinner("Let me explain it another way..."):
        text, _source = smart(lambda: get_gemini_response(prompt),
                              lambda: simpler(step["explanation"]))
    ts["alt"].setdefault(idx, []).append(text.strip())


def render_teacher_check(ts, idx, check):
    st.markdown("#### 🧠 Quick check")
    st.write(check["question"])
    options = [f"{k}. {v}" for k, v in check["options"].items()]
    choice = st.radio("Your answer", options, index=None, key=f"t_check_{idx}")

    if st.button("✅ Check my answer", key=f"t_check_btn_{idx}"):
        if choice is None:
            st.warning("Please choose an option first.")
        else:
            picked = letter_of(choice)
            ok = picked == check["correct_answer"]
            ts["results"][idx] = {"picked": picked, "correct": ok}
            ts["first_try"].setdefault(idx, ok)

    result = ts["results"].get(idx)
    if result:
        if result["correct"]:
            st.success("🎉 Correct! Well done. " + check["explanation"])
        else:
            st.warning("Not quite, and that is okay - mistakes are part of learning! "
                       + (f"Hint: {check['hint']}" if check["hint"] else ""))
            st.caption("Tap 'Explain it differently' below, then try again.")
            with st.expander("Show the answer"):
                st.write(f"Correct answer: {check['correct_answer']}. "
                         f"{check['options'][check['correct_answer']]}")
                st.write(check["explanation"])


def render_teacher_recap(ts):
    lesson = ts["lesson"]
    total = len(lesson["steps"])
    st.session_state.teacher_done.add(ts["topic"])
    st.progress(1.0, text="Lesson complete!")
    with st.chat_message("assistant", avatar="👩‍🏫"):
        st.markdown(f"### 🏁 Lesson complete: {ts['topic']}")
        st.markdown(lesson["recap"] or "Great job finishing the lesson!")
        checks = [i for i, s in enumerate(lesson["steps"]) if s["check"]]
        if checks:
            right = sum(1 for i in checks if ts["first_try"].get(i))
            st.write(f"You answered **{right} of {len(checks)}** quick checks correctly on the first try.")
        st.success(lesson["encouragement"] or "Keep going - you are doing great! 🌟")
    c1, c2 = st.columns(2)
    c1.button("🔄 Restart this lesson", key="t_restart", on_click=teacher_restart)
    c2.button("📝 Test myself with a quiz", key="t_to_quiz", on_click=go, args=(P_QUIZ,))


def render_teacher_lesson(ts):
    lesson = ts["lesson"]
    steps = lesson["steps"]
    total = len(steps)
    idx = ts["idx"]

    if idx >= total:
        render_teacher_recap(ts)
        return

    step = steps[idx]
    st.progress(idx / total, text=f"Step {idx + 1} of {total}")

    if idx == 0 and lesson["intro"]:
        with st.chat_message("assistant", avatar="👩‍🏫"):
            st.markdown(lesson["intro"])

    with st.chat_message("assistant", avatar="👩‍🏫"):
        st.markdown(f"### {step['title']}")
        st.markdown(step["explanation"])
        if step["example"]:
            st.info(f"🌍 **Real-life example:** {step['example']}")
        for alt in ts["alt"].get(idx, []):
            st.success(f"🔁 **Another way to understand it:** {alt}")

    if step["check"]:
        render_teacher_check(ts, idx, step["check"])

    if st.button("🔁 Explain it differently", key=f"t_alt_{idx}"):
        try:
            teacher_reexplain(ts, idx)
            st.rerun()
        except Exception as e:
            show_ai_error(e, "Could not re-explain this step.")

    c1, c2, _c3 = st.columns([1, 1, 2])
    c1.button("⬅️ Back", key=f"t_back_{idx}", on_click=teacher_back, disabled=(idx == 0))
    last = idx == total - 1
    c2.button("🏁 Finish lesson" if last else "Next ➡️", key=f"t_next_{idx}",
              on_click=teacher_next, type="primary")


def answer_doubt(ts, question):
    chat = st.session_state.teacher_chat
    history = "\n".join(f"{m['role'].title()}: {m['content']}" for m in chat[-6:])
    steps = ts["lesson"]["steps"]
    current = steps[ts["idx"]]["title"] if ts["idx"] < len(steps) else "end of the lesson"
    prompt = f"""
You are StudyMate AI, a friendly and patient personal teacher.
The student is learning "{ts['topic']}" and is currently at: {current}.

STUDY MATERIAL:
{get_context(ts['topic'] + ' ' + question)}

RECENT CONVERSATION:
{history}

STUDENT DOUBT:
{question}

Answer in simple language with a small example if helpful.
Give priority to the study material. If the answer is not in it, say so clearly.
Keep it under 200 words and end with a short encouraging line.
"""
    return smart(lambda: get_gemini_response(prompt), lambda: local_answer(question, ts["topic"]))[0]


def page_teacher():
    st.header("👩‍🏫 AI Teacher Mode - Learn Interactively")
    st.caption("A friendly teacher explains step by step, checks your understanding and answers your doubts.")
    if not require_pdf():
        return
    if not ensure_topics("teacher_extract"):
        return

    topic = st.selectbox("What would you like to learn today?", topic_titles(), key="teacher_topic")
    if st.button("🎒 Start lesson", key="teacher_start", type="primary"):
        try:
            lesson = st.session_state.teacher_cache.get(topic)
            if not lesson or lesson.get("source") != mode():
                with st.spinner("Your teacher is preparing the lesson..."):
                    lesson, source = smart(lambda: generate_lesson(topic), lambda: local_lesson(topic))
                    lesson["source"] = source
                st.session_state.teacher_cache[topic] = lesson
            st.session_state.teacher = {
                "topic": topic, "lesson": lesson, "idx": 0,
                "results": {}, "first_try": {}, "alt": {},
            }
            st.session_state.teacher_chat = []
            clear_widget_keys("t_check_")
        except Exception as e:
            show_ai_error(e, "Could not prepare the lesson.")

    ts = st.session_state.teacher
    if not ts:
        st.info("Choose a topic and press **Start lesson**.")
        return

    # Doubts are handled first so the new answer appears in this same run.
    doubt = st.chat_input("Ask your teacher a doubt about this topic...")
    if doubt:
        st.session_state.teacher_chat.append({"role": "student", "content": doubt})
        try:
            with st.spinner("Your teacher is thinking..."):
                reply = answer_doubt(ts, doubt)
            st.session_state.teacher_chat.append({"role": "teacher", "content": reply})
        except Exception as e:
            st.session_state.teacher_chat.pop()
            show_ai_error(e, "Could not answer your doubt.")

    st.markdown(f"#### 🎓 Lesson: {ts['topic']}")
    badge(ts["lesson"].get("source", LOCAL))
    render_teacher_lesson(ts)

    st.divider()
    st.markdown("#### 🙋 Your doubts and your teacher's answers")
    if not st.session_state.teacher_chat:
        st.caption("Type a doubt in the box at the bottom of the screen at any time.")
    for message in st.session_state.teacher_chat:
        if message["role"] == "student":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant", avatar="👩‍🏫"):
                st.markdown(message["content"])


# =====================================================================
# PAGE: VIDEO LESSON MODE
# =====================================================================
def page_video():
    st.header("🎬 Video Lesson Mode - Watch and Listen")
    st.caption("Narrated slides with diagrams. The voice, slides and bullet points play in sync, "
               "and the AI teacher's mouth moves while speaking.")
    if not require_pdf():
        return
    if not ensure_topics("video_extract"):
        return

    c1, c2 = st.columns([2, 1])
    topic = c1.selectbox("Choose a topic", topic_titles(), key="video_topic")
    n_slides = c2.slider("Number of slides", 4, 8, 6, key="video_slides")

    c3, c4, c5 = st.columns(3)
    language = c3.selectbox("Lesson language", list(LANGUAGES.keys()), key="video_language")
    accent = c4.selectbox("English accent", list(ACCENTS.keys()), key="video_accent")
    voices = ["Offline computer voice", "Browser voice"] + (["Google voice (internet)"] if gTTS else [])
    voice = c5.selectbox("Voice", voices, key="video_voice")
    if not use_gemini():
        st.caption("Local mode makes English lessons. Hindi and Telugu need the optional Gemini switch.")

    if st.button("🎬 Create narrated lesson", key="video_create", type="primary"):
        try:
            video_key = f"{topic}|{n_slides}|{language}|{accent}|{voice}|{mode()}"
            lesson = st.session_state.video_cache.get(video_key)
            if not lesson:
                lesson = build_video_lesson(topic, n_slides, language, accent, voice)
                st.session_state.video_cache[video_key] = lesson
            st.session_state.video_lesson = lesson
            st.session_state.video_done.add(topic)
        except Exception as e:
            show_ai_error(e, "Could not create the video lesson.")

    lesson = st.session_state.video_lesson
    if not lesson:
        st.info("Choose a topic and press **Create narrated lesson**. It takes about a minute.")
        return

    st.subheader(f"▶️ {lesson['topic']}")
    if lesson["used_gtts"] and lesson["voice_failures"]:
        st.warning(f"The AI voice could not be recorded for {lesson['voice_failures']} slide(s) "
                   "(voice not available). Those slides use your browser's voice.")
    st.caption("Press **Start lesson**. Slides advance automatically after each narration. "
               "Use Prev/Next to move yourself.")

    badge(lesson.get("source", LOCAL))
    components.html(lesson["html"], height=720, scrolling=True)

    st.download_button("⬇️ Download lesson (opens offline in any browser)",
                       data=lesson["html"].encode("utf-8"),
                       file_name="studymate_lesson.html", mime="text/html",
                       key="video_download")

    with st.expander("📜 Lesson transcript"):
        for i, slide in enumerate(lesson["slides"], start=1):
            st.markdown(f"**Slide {i}: {slide['title']}**")
            st.write(slide["narration"])


# =====================================================================
# PAGE: ASK TUTOR (original feature, preserved)
# =====================================================================
def page_tutor():
    st.header("🤖 Ask Your AI Tutor")

    if not st.session_state.pdf_text:
        st.warning("Please upload a PDF first in the Study Material section.")
        return

    st.success(f"Learning material loaded: {st.session_state.pdf_name}")

    chosen = "Entire study material"
    if st.session_state.topics:
        chosen = st.selectbox("Topic", [chosen] + topic_titles(), key="tutor_topic")

    question = st.text_area(
        "What would you like to learn today?",
        placeholder="Example: Explain Artificial Intelligence in simple words.",
    )

    if st.button("Ask AI Teacher"):
        if question.strip():
            prompt = f"""
You are StudyMate AI, a friendly and patient personal AI teacher.

Your task is to teach the student using the uploaded study material.

STUDY MATERIAL:
{get_context(question if chosen == 'Entire study material' else chosen + ' ' + question, 30000)}

SELECTED TOPIC: {chosen}

STUDENT QUESTION:
{question}

INSTRUCTIONS:
1. Give priority to the uploaded study material.
2. Explain concepts in simple beginner-friendly language.
3. Use headings and bullet points where helpful.
4. Give examples to make difficult concepts easier.
5. If the answer is not available in the uploaded material,
   clearly tell the student.
6. Do not invent information and claim it came from the PDF.
7. Help the student understand, not just memorize.

Now answer the student's question.
"""
            try:
                cache_key = f"{mode()}|{chosen}|{question.strip()}"
                answer = st.session_state.tutor_cache.get(cache_key)
                if not answer:
                    with st.spinner("Your AI teacher is preparing an explanation..."):
                        answer, source = smart(lambda: get_gemini_response(prompt),
                                               lambda: local_answer(question, chosen))
                    if source == mode():
                        st.session_state.tutor_cache[cache_key] = answer
                else:
                    source = mode()
                badge(source)
                st.markdown("### 📚 Your AI Teacher's Explanation")
                st.write(answer)
            except Exception as e:
                show_ai_error(e)
        else:
            st.warning("Please enter a question first.")


# =====================================================================
# PAGE: PRACTICE QUIZ
# =====================================================================
def page_quiz():
    st.header("📝 AI Quiz Generator")
    badge(st.session_state.get("question_source", mode()))

    if not require_pdf():
        return

    st.write("Generate a quiz from your uploaded study material.")

    c1, c2 = st.columns(2)
    num_questions = c1.selectbox("Choose number of questions", [5, 10, 15])
    focus_topics = []
    if st.session_state.topics:
        chosen = c2.selectbox("Focus topic", ["Entire study material"] + topic_titles(),
                              key="quiz_focus")
        if chosen != "Entire study material":
            focus_topics = [chosen]

    if st.button("Generate Quiz", type="primary"):
        try:
            with st.spinner("Your AI teacher is preparing your quiz..."):
                questions = generate_questions(num_questions, "Mixed", focus_topics)
            clear_widget_keys("quiz_answer_")
            st.session_state.quiz_data = questions
            st.session_state.quiz_submitted = False
            st.session_state.quiz_answers = {}
            st.success("Your quiz is ready!")
            if len(questions) < num_questions:
                st.warning(f"This PDF only supported {len(questions)} good questions.")
        except Exception as e:
            show_ai_error(e, "Unable to prepare the quiz.")

    if "quiz_data" not in st.session_state:
        return

    questions = st.session_state.quiz_data

    if not st.session_state.get("quiz_submitted", False):
        st.subheader("Your Quiz")
        st.info("Each answer is checked as soon as you choose it. Click Finish Quiz to save your score.")

        for i, question in enumerate(questions):
            st.markdown(f"### Question {i + 1}")
            st.write(question["question"])
            options = [f"{key}. {value}" for key, value in question["options"].items()]
            key = f"quiz_answer_{i}"
            choice = st.radio("Choose your answer:", options, index=None, key=key,
                              disabled=st.session_state.get(key) is not None)
            if choice:
                right = question["correct_answer"]
                if letter_of(choice) == right:
                    st.success("Correct! 🎉")
                else:
                    st.error(f"Incorrect. Correct answer: {right}. {question['options'][right]}")
                st.info(f"Explanation: {question['explanation']}")
        finish = st.button("Finish Quiz", key="quiz_finish", type="primary")

        if finish:
            # Save answers now: widget values disappear once the form is hidden.
            picked = {i: letter_of(st.session_state.get(f"quiz_answer_{i}"))
                      for i in range(len(questions))}
            score, _results, topic_stats = evaluate(questions, picked)
            record_attempt("Quiz", score, len(questions), topic_stats, "Mixed")
            st.session_state.quiz_answers = picked
            st.session_state.quiz_submitted = True
            st.rerun()
        return

    # ---- results ----
    st.subheader("🏆 Your Quiz Results")
    picked = st.session_state.get("quiz_answers", {})
    score, _results, topic_stats = evaluate(questions, picked)
    total = len(questions)

    for i, question in enumerate(questions):
        st.markdown(f"### Question {i + 1}")
        review_block(i, question, picked.get(i))
        st.divider()

    st.subheader(f"Final Score: {score} / {total}")
    st.write(f"Percentage: {(score / total) * 100:.1f}%")

    if score == total:
        st.balloons()
        st.success("Excellent! You answered every question correctly!")
    elif score >= total / 2:
        st.success("Good work! Keep practising.")
    else:
        st.warning("Keep learning! Review the explanations and try again.")

    if len(topic_stats) > 1 or any(v[1] > 1 for v in topic_stats.values()):
        st.markdown("#### Topic-wise result")
        st.dataframe(topic_dataframe(topic_stats), hide_index=True)

    b1, b2 = st.columns(2)
    if b1.button("Generate Another Quiz"):
        del st.session_state.quiz_data
        st.session_state.quiz_submitted = False
        st.session_state.quiz_answers = {}
        st.rerun()
    b2.button("📊 View my analytics", key="quiz_to_stats", on_click=go, args=(P_STATS,))


# =====================================================================
# PAGE: MOCK EXAM
# =====================================================================
def finish_exam(auto=False):
    """Mark the exam and store the result. Safe to call only once."""
    if st.session_state.exam_phase != "running":
        return
    questions = st.session_state.exam_questions
    picked = {i: st.session_state.exam_answers.get(i) for i in range(len(questions))}
    score, results, topic_stats = evaluate(questions, picked)
    end_time = min(time.time(), st.session_state.exam_end)
    taken = max(0, int(end_time - st.session_state.exam_start))
    difficulty = st.session_state.get("exam_difficulty", "Mixed")

    st.session_state.exam_result = {
        "score": score,
        "total": len(questions),
        "results": results,
        "topic_stats": topic_stats,
        "picked": picked,
        "seconds": taken,
        "auto": auto,
    }
    record_attempt("Mock Exam", score, len(questions), topic_stats, difficulty)
    st.session_state.exam_phase = "finished"
    st.session_state.exam_confirm = False


def exam_goto(i):
    n = len(st.session_state.exam_questions)
    st.session_state.exam_idx = max(0, min(i, n - 1))
    st.session_state.exam_confirm = False


def exam_toggle_mark(i):
    marked = st.session_state.exam_marked
    if i in marked:
        marked.discard(i)
    else:
        marked.add(i)


def save_exam_answer(i):
    choice = st.session_state.get(f"exam_radio_{i}")
    if choice:
        st.session_state.exam_answers[i] = letter_of(choice)


def clear_exam_answer(i):
    st.session_state.exam_answers.pop(i, None)
    st.session_state.pop(f"exam_radio_{i}", None)


def ask_submit():
    st.session_state.exam_confirm = True


def cancel_submit():
    st.session_state.exam_confirm = False


@st.fragment(run_every=1)
def exam_timer():
    """Countdown that refreshes every second without redrawing the whole page."""
    remaining = int(st.session_state.exam_end - time.time())
    if remaining <= 0:
        finish_exam(auto=True)
        st.rerun()
    minutes, seconds = divmod(remaining, 60)
    css_class = "timer low" if remaining <= 60 else "timer"
    st.markdown(f'<div class="{css_class}">⏱ {minutes:02d}:{seconds:02d}</div>',
                unsafe_allow_html=True)


def exam_setup_view():
    st.write("Take a full-length, timed exam built from your study material.")
    with st.expander("📋 Exam rules", expanded=False):
        st.markdown(
            "- The timer starts as soon as the paper is ready.\n"
            "- You can move between questions and mark questions for review.\n"
            "- The exam is submitted automatically when the time ends.\n"
            "- Answers and explanations are shown only after submission."
        )

    c1, c2, c3 = st.columns(3)
    n = int(c1.number_input("Number of questions", min_value=5, max_value=40, value=10, step=5))
    difficulty = c2.selectbox("Difficulty", ["Easy", "Medium", "Hard", "Mixed"], index=3)
    minutes = int(c3.number_input("Time limit (minutes)", min_value=1, max_value=180, value=15, step=1))
    st.caption("Suggestion: about 1 minute per question.")

    focus = []
    if st.session_state.topics:
        focus = st.multiselect("Limit the exam to these topics (optional)", topic_titles())

    if st.button("🚀 Generate paper and start exam", type="primary", key="exam_start_btn"):
        try:
            with st.spinner("Setting your question paper... this can take up to a minute."):
                questions = generate_questions(n, difficulty, focus)
        except Exception as e:
            show_ai_error(e, "Could not prepare the exam.")
            return
        reset_exam()
        now = time.time()
        st.session_state.exam_questions = questions
        st.session_state.exam_difficulty = difficulty
        st.session_state.exam_start = now
        st.session_state.exam_end = now + minutes * 60
        st.session_state.exam_phase = "running"
        st.rerun()


def exam_running_view():
    questions = st.session_state.exam_questions
    badge(st.session_state.get("question_source", LOCAL))
    total = len(questions)
    idx = st.session_state.exam_idx
    q = questions[idx]
    answers = st.session_state.exam_answers
    marked = st.session_state.exam_marked

    head_left, head_right = st.columns([3, 1])
    head_left.subheader(f"Question {idx + 1} of {total}")
    with head_right:
        exam_timer()

    main, side = st.columns([3, 1])

    with main:
        st.markdown(f"#### {q['question']}")
        st.caption(f"Topic: {q['topic']}  |  Difficulty: {q['difficulty']}")

        options = [f"{k}. {v}" for k, v in q["options"].items()]
        saved = answers.get(idx)
        default_index = LETTERS.index(saved) if saved in LETTERS else None
        st.radio("Choose your answer", options, index=default_index,
                 key=f"exam_radio_{idx}", on_change=save_exam_answer, args=(idx,))

        b1, b2, b3, b4 = st.columns(4)
        b1.button("⬅️ Previous", key="exam_prev", on_click=exam_goto,
                  args=(idx - 1,), disabled=(idx == 0))
        b2.button("🚩 Unmark" if idx in marked else "🚩 Mark for review", key="exam_mark",
                  on_click=exam_toggle_mark, args=(idx,))
        b3.button("Next ➡️", key="exam_next", on_click=exam_goto,
                  args=(idx + 1,), disabled=(idx == total - 1))
        b4.button("🧹 Clear answer", key="exam_clear", on_click=clear_exam_answer, args=(idx,))

        st.button("📤 Submit exam", key="exam_submit", type="primary", on_click=ask_submit)

        if st.session_state.exam_confirm:
            unanswered = total - len(answers)
            st.warning(f"Submit now? You have {unanswered} unanswered and {len(marked)} "
                       "marked question(s). You cannot change answers after submitting.")
            y1, y2 = st.columns(2)
            y1.button("✅ Yes, submit now", key="exam_yes", type="primary", on_click=finish_exam)
            y2.button("↩️ Continue exam", key="exam_no", on_click=cancel_submit)

    with side:
        st.markdown("**Question palette**")
        st.caption("✅ answered · 🚩 marked · plain = not answered")
        per_row = 4
        for start in range(0, total, per_row):
            cols = st.columns(per_row)
            for offset, col in enumerate(cols):
                i = start + offset
                if i >= total:
                    break
                mark = "🚩" if i in marked else ("✅" if i in answers else "")
                col.button(f"{i + 1}{mark}", key=f"pal_{i}", on_click=exam_goto, args=(i,),
                           type="primary" if i == idx else "secondary")
        st.write(f"Answered: **{len(answers)}** / {total}")
        st.write(f"Marked: **{len(marked)}**")


def revision_recommendations(topic_stats):
    weak, average = [], []
    for topic, (correct, total) in topic_stats.items():
        percent = correct / total * 100 if total else 0
        level = classify(percent)
        if level == "Weak":
            weak.append((topic, correct, total))
        elif level == "Average":
            average.append((topic, correct, total))
    return weak, average


def exam_results_view():
    result = st.session_state.exam_result
    questions = st.session_state.exam_questions
    score, total = result["score"], result["total"]
    percent = score / total * 100 if total else 0
    attempted = sum(1 for r in result["results"] if r["picked"])

    st.subheader("🏆 Exam Results")
    if result["auto"]:
        st.warning("⏰ Time is up! Your exam was submitted automatically.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Score", f"{score} / {total}")
    m2.metric("Percentage", f"{percent:.1f}%")
    m3.metric("Attempted", f"{attempted} / {total}")
    minutes, seconds = divmod(result["seconds"], 60)
    m4.metric("Time used", f"{minutes}m {seconds}s")

    if percent >= 75:
        st.success("Excellent performance! 🌟")
    elif percent >= 50:
        st.info("Good effort. Revise the weak topics below and try again.")
    else:
        st.warning("You need more practice. Follow the revision plan below.")

    st.markdown("### 📊 Topic-wise performance")
    df = topic_dataframe(result["topic_stats"])
    if not df.empty:
        st.plotly_chart(topic_bar_chart(df))
        st.dataframe(df, hide_index=True)

    weak, average = revision_recommendations(result["topic_stats"])
    st.markdown("### 🎯 Weak areas and revision plan")
    if not weak and not average:
        st.success("No weak areas found. Great job! Try a harder exam next.")
    for topic, correct, count in weak:
        st.error(f"**{topic}** - {correct}/{count} correct. Re-read it in 📘 Theory Mode "
                 "or learn it again with the 👩‍🏫 AI Teacher.")
    for topic, correct, count in average:
        st.warning(f"**{topic}** - {correct}/{count} correct. A quick revision will make it strong.")

    if weak or average:
        if st.button("🧭 Create my personalised revision plan", key="exam_plan_btn"):
            wrong = [questions[r["index"]] for r in result["results"] if not r["is_correct"]][:10]
            wrong_text = "\n".join(
                f"- [{q['topic']}] {q['question']} (Correct: {q['options'][q['correct_answer']]})"
                for q in wrong
            )
            weak_text = ", ".join(t for t, _c, _n in weak) or "none"
            avg_text = ", ".join(t for t, _c, _n in average) or "none"
            prompt = f"""
You are a supportive study coach. A student scored {score}/{total} in a mock exam.
Weak topics: {weak_text}
Average topics: {avg_text}
Questions they got wrong or skipped:
{wrong_text}

Write a short, practical revision plan in Markdown:
1. A priority list of topics to revise first.
2. For each weak topic: 2-3 concrete actions (what to re-read, what to practise).
3. A simple 3-day schedule with short study blocks.
4. Two exam-day tips. End with one encouraging sentence.
Keep it under 300 words and use simple language.
"""
            try:
                with st.spinner("Your coach is preparing the plan..."):
                    st.session_state.exam_plan = smart(lambda: get_gemini_response(prompt),
                                                       lambda: local_plan(result))[0]
            except Exception as e:
                show_ai_error(e, "Could not create the revision plan.")
        if st.session_state.exam_plan:
            st.markdown(st.session_state.exam_plan)

    st.markdown("### ✅ Answers and explanations")
    view = st.radio("Show", ["All", "Incorrect", "Unattempted", "Marked for review"],
                    horizontal=True, key="exam_review_filter")
    shown = 0
    for r in result["results"]:
        i = r["index"]
        if view == "Incorrect" and (r["is_correct"] or not r["picked"]):
            continue
        if view == "Unattempted" and r["picked"]:
            continue
        if view == "Marked for review" and i not in st.session_state.exam_marked:
            continue
        shown += 1
        icon = "✅" if r["is_correct"] else ("⚪" if not r["picked"] else "❌")
        flag = " 🚩" if i in st.session_state.exam_marked else ""
        with st.expander(f"{icon} Question {i + 1}: {questions[i]['topic']}{flag}"):
            review_block(i, questions[i], r["picked"])
    if shown == 0:
        st.caption("No questions in this view.")

    c1, c2 = st.columns(2)
    c1.button("🔄 Take another exam", key="exam_again", on_click=reset_exam)
    c2.button("📊 View analytics", key="exam_to_stats", on_click=go, args=(P_STATS,))


def page_exam():
    st.header("🎓 Final Full-Length Mock Examination")

    if not require_pdf():
        return

    if (st.session_state.exam_phase == "running"
            and time.time() >= st.session_state.exam_end):
        finish_exam(auto=True)

    phase = st.session_state.exam_phase
    if phase == "running":
        exam_running_view()
    elif phase == "finished":
        exam_results_view()
    else:
        exam_setup_view()


# =====================================================================
# PAGE: PERFORMANCE ANALYTICS
# =====================================================================
def aggregate_topics():
    totals = {}
    for attempt in st.session_state.history:
        for topic, stats in attempt.get("topic_stats", {}).items():
            entry = totals.setdefault(topic, [0, 0])
            entry[0] += stats[0]
            entry[1] += stats[1]
    return totals


def progress_backup():
    return json.dumps({
        "history": st.session_state.history,
        "theory_done": sorted(st.session_state.theory_done),
        "teacher_done": sorted(st.session_state.teacher_done),
        "video_done": sorted(st.session_state.video_done),
    }, indent=2)


def restore_progress(raw):
    data = json.loads(raw)
    history = data.get("history", [])
    if not isinstance(history, list):
        raise ValueError("Invalid progress file.")
    st.session_state.history = [h for h in history if isinstance(h, dict)]
    st.session_state.theory_done = set(data.get("theory_done", []))
    st.session_state.teacher_done = set(data.get("teacher_done", []))
    st.session_state.video_done = set(data.get("video_done", []))


def page_stats():
    st.header("📊 Performance Analytics")
    history = st.session_state.history
    titles = topic_titles()

    # ---- learning progress ----
    st.subheader("📚 Learning progress")
    if titles:
        theory = st.session_state.theory_done
        teacher = st.session_state.teacher_done
        video = st.session_state.video_done
        covered = theory | teacher | video
        st.progress(min(len(covered) / len(titles), 1.0),
                    text=f"Topics studied: {len(covered)} of {len(titles)}")
        p1, p2, p3 = st.columns(3)
        p1.metric("📘 Theory", f"{len(theory)} / {len(titles)}")
        p2.metric("👩‍🏫 Teacher", f"{len(teacher)} / {len(titles)}")
        p3.metric("🎬 Video", f"{len(video)} / {len(titles)}")
    else:
        covered = set()
        st.info("Upload a PDF and extract its topics to track your learning progress.")

    if not history:
        st.info("No quiz or exam results yet. Take a Practice Quiz or Mock Exam to see your analytics.")
        _backup_section()
        return

    # ---- overall numbers ----
    st.subheader("🎯 Scores and accuracy")
    total_correct = sum(h["score"] for h in history)
    total_questions = sum(h["total"] for h in history)
    accuracy = total_correct / total_questions * 100 if total_questions else 0
    average = sum(h["percentage"] for h in history) / len(history)
    best = max(h["percentage"] for h in history)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Attempts", len(history))
    k2.metric("Average score", f"{average:.1f}%")
    k3.metric("Overall accuracy", f"{accuracy:.1f}%")
    k4.metric("Best score", f"{best:.1f}%")

    df = pd.DataFrame(history)
    df["Attempt"] = range(1, len(df) + 1)
    fig = px.line(df, x="Attempt", y="percentage", color="type", markers=True,
                  range_y=[0, 100], hover_data=["when", "score", "total"],
                  labels={"percentage": "Score (%)", "type": "Type"})
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig)

    # ---- topics ----
    totals = aggregate_topics()
    st.subheader("🧩 Topic-wise performance")
    topic_df = topic_dataframe(totals)
    if not topic_df.empty:
        st.plotly_chart(topic_bar_chart(topic_df))
        strong = topic_df[topic_df["Level"] == "Strong"]["Topic"].tolist()
        weak = topic_df[topic_df["Level"] == "Weak"]["Topic"].tolist()
        s1, s2 = st.columns(2)
        with s1:
            st.markdown("#### 💪 Strong topics")
            if strong:
                for t in strong:
                    st.success(t)
            else:
                st.caption("None yet. Keep practising!")
        with s2:
            st.markdown("#### ⚠️ Weak topics")
            if weak:
                for t in weak:
                    st.error(t)
            else:
                st.caption("No weak topics. Great!")

        # ---- recommendations ----
        st.subheader("🧭 Recommended for revision")
        recommendations = []
        for _i, row in topic_df.iterrows():
            if row["Level"] == "Weak":
                recommendations.append(f"**{row['Topic']}** - accuracy only {row['Accuracy (%)']}%. Revise first.")
        for _i, row in topic_df.iterrows():
            if row["Level"] == "Average":
                recommendations.append(f"**{row['Topic']}** - accuracy {row['Accuracy (%)']}%. A quick review will help.")
        practised = {t.lower() for t in totals}
        for title in titles:
            if title not in covered and title.lower() not in practised:
                recommendations.append(f"**{title}** - not studied or practised yet.")
        if recommendations:
            for number, text in enumerate(recommendations[:8], start=1):
                st.markdown(f"{number}. {text}")
        else:
            st.success("You are doing great on every topic. Try a Hard mock exam!")

    # ---- history table ----
    st.subheader("🗂️ Attempt history")
    table = df[["Attempt", "type", "when", "score", "total", "percentage", "difficulty"]].rename(columns={
        "type": "Type", "when": "When", "score": "Score", "total": "Out of",
        "percentage": "Percentage", "difficulty": "Difficulty"})
    st.dataframe(table, hide_index=True)

    _backup_section()


def _backup_section():
    with st.expander("💾 Save or restore my progress"):
        st.caption("Progress is saved automatically on this computer. You can also download a backup.")
        st.download_button("⬇️ Download progress (JSON)", data=progress_backup().encode("utf-8"),
                           file_name="studymate_progress.json", mime="application/json",
                           key="progress_download")
        uploaded = st.file_uploader("Restore a saved progress file", type=["json"], key="progress_upload")
        if uploaded and st.button("♻️ Restore progress", key="progress_restore"):
            try:
                restore_progress(uploaded.getvalue().decode("utf-8"))
                st.success("Progress restored!")
                st.rerun()
            except Exception as e:
                st.error(f"Could not restore the file: {e}")


# =====================================================================
# SIDEBAR AND MAIN ROUTER
# =====================================================================
def render_sidebar():
    st.sidebar.title("🏫 StudyMate AI")
    st.sidebar.caption("Your virtual classroom")
    st.sidebar.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
    ready = bool(genai and get_secret("GEMINI_API_KEY"))
    st.sidebar.toggle("Use Gemini (optional, online)", key="use_gemini", disabled=not ready)
    st.sidebar.caption("✨ Gemini mode" if use_gemini() else "💻 Local offline mode")
    st.sidebar.divider()

    if st.session_state.pdf_text:
        st.sidebar.success(f"📄 {st.session_state.pdf_name[:30]}")
        st.sidebar.caption(f"Topics found: {len(st.session_state.topics)}  |  "
                           f"Attempts: {len(st.session_state.history)}")
    else:
        st.sidebar.warning("No study material yet")

    if st.session_state.exam_phase == "running":
        left = int(st.session_state.exam_end - time.time())
        if left > 0:
            st.sidebar.error(f"⏱ Exam in progress: about {max(left // 60, 1)} min left")

    st.sidebar.divider()
    st.sidebar.caption("Edvinci AI Hackathon 2026\n\nPS-01: AI for Learning")


def main():
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    render_sidebar()

    routes = {
        P_HOME: page_home,
        P_MATERIAL: page_material,
        P_THEORY: page_theory,
        P_TEACHER: page_teacher,
        P_VIDEO: page_video,
        P_TUTOR: page_tutor,
        P_QUIZ: page_quiz,
        P_EXAM: page_exam,
        P_STATS: page_stats,
    }
    try:
        routes.get(st.session_state.nav, page_home)()
    finally:
        save_study()


main()
