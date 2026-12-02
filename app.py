import re
import io
import math
import html
import base64
import streamlit as st
from pypdf import PdfReader
from docx import Document

# Maximum size of the uploaded resume
MAX_MB = 10
MAX_BYTES = MAX_MB * 1024 * 1024
MAX_PREVIEW_PAGES = 5   # show at most this many pages in the preview

# Common words that carry no meaning, we will remove them
STOPWORDS = {
    "a", "an", "the", "and", "or", "is", "are", "was", "were", "to", "of",
    "in", "on", "for", "with", "as", "by", "at", "from", "this", "that",
    "it", "be", "i", "we", "you", "our", "your", "have", "has", "will",
    "can", "should",
    # generic job-post words that are not skills
    "fresher", "freshers", "experience", "basic", "exploring", "technologies",
    "knowledge", "strong", "passion", "looking", "join", "team", "growing",
    "opportunity", "excellent", "career", "apply", "candidates", "encouraged",
    "relevant", "interested", "latest", "skills", "qualifications", "position",
    "location", "work", "mode", "year", "years", "understanding", "familiarity",
    "abilities", "added", "advantage", "hiring", "enthusiastic", "passionate",
    "graduates", "fresh", "kick", "start", "site", "hands", "who",
    "re", "ll", "ve", "pvt", "ltd",
}

# Skill name -> the different ways it can be written in a resume or JD
SKILLS = {
    "Python": ["python"],
    "Machine Learning": ["machine learning", "ml"],
    "Artificial Intelligence": ["artificial intelligence", "ai"],
    "Deep Learning": ["deep learning"],
    "Generative AI": ["generative ai", "genai", "gen ai"],
    "LLMs": ["llm", "llms", "large language model", "large language models"],
    "Prompt Engineering": ["prompt engineering", "prompting"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision", "opencv"],
    "Neural Networks": ["neural network", "neural networks"],
    "Transformers": ["transformer", "transformers"],
    "RAG": ["rag", "retrieval augmented generation"],
    "scikit-learn": ["scikit learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Keras": ["keras"],
    "Hugging Face": ["hugging face", "huggingface"],
    "LangChain": ["langchain"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "SQL": ["sql", "mysql"],
    "Git/GitHub": ["git", "github"],
    "REST APIs": ["api", "apis", "rest api"],
    "Data Structures": ["data structures"],
    "OOP": ["oop", "object oriented"],
    "Statistics": ["statistics"],
    "Docker": ["docker"],
    "Cloud": ["aws", "azure", "gcp", "cloud"],
}

# Common tools for AI roles, we suggest these if they are missing from the resume
RECOMMENDED = [
    "scikit-learn", "Pandas", "NumPy", "Neural Networks", "TensorFlow",
    "PyTorch", "Transformers", "Hugging Face", "LangChain", "RAG",
]


def extract_text(name, data):
    """Read text from PDF or Word (.docx) file bytes."""
    name = name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    return ""


def pdf_to_images(data):
    """Turn every PDF page into a PNG image so we can show it on the page."""
    try:
        import fitz  # this is the PyMuPDF library
    except ImportError:
        return None
    doc = fitz.open(stream=data, filetype="pdf")
    images = []
    for page in doc:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))   # zoom 2x for a sharp image
        images.append(pix.tobytes("png"))
    return images


def normalize(text):
    """Lowercase, remove punctuation and pad with spaces so whole-word search is easy."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#\s]", " ", text)
    return " " + " ".join(text.split()) + " "


def find_skills(text):
    """Return the set of known skills that appear in the text."""
    norm = normalize(text)
    found = set()
    for skill, aliases in SKILLS.items():
        if any(f" {alias} " in norm for alias in aliases):
            found.add(skill)
    return found


def clean_text(text):
    """Clean the text and return a list of meaningful words."""
    text = text.lower()                              # make everything lowercase (Python = python)
    text = re.sub(r"[^a-z0-9+#\s]", " ", text)       # remove punctuation (keep + and # for C++, C#)
    words = text.split()                             # split the text into words
    return [w for w in words if w not in STOPWORDS]  # remove stopwords


def compute_tf(words):
    """Term Frequency: how often a word appears divided by total words."""
    tf = {}
    for w in words:
        tf[w] = tf.get(w, 0) + 1          # count each word
    total = len(words)
    for w in tf:
        tf[w] = tf[w] / total             # convert the count into a fraction
    return tf


def compute_idf(documents):
    """Inverse Document Frequency: rare words get a higher score."""
    n_docs = len(documents)
    all_words = set(w for doc in documents for w in doc)   # every unique word
    idf = {}
    for w in all_words:
        docs_with_word = sum(1 for doc in documents if w in doc)
        idf[w] = math.log((1 + n_docs) / (1 + docs_with_word)) + 1   # smoothed formula
    return idf


def compute_tfidf(words, idf):
    """TF-IDF score of every word in one document."""
    tf = compute_tf(words)
    return {w: tf[w] * idf[w] for w in tf}


def cosine_similarity(vec1, vec2):
    """Measure how similar two TF-IDF vectors are (0 = different, 1 = same)."""
    dot = sum(vec1[w] * vec2[w] for w in vec1 if w in vec2)    # multiply common words
    norm1 = math.sqrt(sum(v * v for v in vec1.values()))       # length of vector 1
    norm2 = math.sqrt(sum(v * v for v in vec2.values()))       # length of vector 2
    if norm1 == 0 or norm2 == 0:
        return 0.0                                             # avoid dividing by zero
    return dot / (norm1 * norm2)


def analyze(resume_text, jd_text, top_n=10):
    """Compare the resume with the JD and return skill match, text similarity and gaps."""
    # 1) Text similarity using our own TF-IDF + cosine similarity
    resume_words = clean_text(resume_text)
    jd_words = clean_text(jd_text)
    idf = compute_idf([resume_words, jd_words])
    resume_vec = compute_tfidf(resume_words, idf)
    jd_vec = compute_tfidf(jd_words, idf)
    text_score = round(cosine_similarity(resume_vec, jd_vec) * 100, 2)

    # 2) Other important JD keywords that are not in the resume
    other = [(w, s) for w, s in jd_vec.items() if w not in resume_vec]
    other.sort(key=lambda x: x[1], reverse=True)
    other_keywords = [w for w, s in other[:top_n]]

    # 3) Skill based matching
    jd_skills = find_skills(jd_text)
    resume_skills = find_skills(resume_text)
    matched = sorted(jd_skills & resume_skills)
    missing = sorted(jd_skills - resume_skills)
    skill_score = round(len(matched) / len(jd_skills) * 100, 2) if jd_skills else 0.0

    # 4) Useful AI skills that the resume does not mention
    suggestions = [s for s in RECOMMENDED if s not in resume_skills]

    return {
        "skill_score": skill_score,
        "text_score": text_score,
        "matched": matched,
        "missing": missing,
        "suggestions": suggestions,
        "other_keywords": other_keywords,
    }


# ---------- Look and feel: white background, navy blue text and buttons ----------
NAVY = "#14304f"
NAVY_LIGHT = "#1e4a7a"

CSS = """
<style>
/* Force a white page with navy text, even if the browser is in dark mode */
:root, html, body {color-scheme: light !important;}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: #ffffff !important; color: #14304f !important;}
[data-testid="stHeader"] {background: #ffffff !important;}
[data-testid="stToolbar"] * {color: #14304f !important;}
.stApp label, .stApp label p, [data-testid="stWidgetLabel"] p {color: #14304f !important;}

/* Top banner */
.hero {background: linear-gradient(120deg, #14304f 0%, #1e4a7a 100%);
       padding: 30px 34px; border-radius: 16px; margin-bottom: 26px;
       box-shadow: 0 6px 20px rgba(20,48,79,0.25);}
.hero h1 {color: #ffffff !important; margin: 0; padding: 0; font-size: 2.2rem;}
.hero p {color: #dbe7f3 !important; margin: 8px 0 0 0; font-size: 1.05rem;}

/* Step headings */
.step {color: #14304f !important; font-weight: 700; font-size: 1.15rem; margin-bottom: 8px;}
.step .num {display: inline-block; background: #14304f; color: #ffffff !important;
            width: 28px; height: 28px; line-height: 28px; text-align: center;
            border-radius: 50%; margin-right: 10px; font-size: 0.95rem;}
.hint {color: #64748b !important; font-size: 0.85rem; margin-top: 4px;}

/* Job description box */
.stApp textarea {background: #f8fafc !important; color: #14304f !important;
                 -webkit-text-fill-color: #14304f !important;}
.stApp textarea::placeholder {color: #64748b !important; -webkit-text-fill-color: #64748b !important;}
.stApp div[data-baseweb="textarea"], .stApp div[data-baseweb="base-input"] {background: #f8fafc !important;}
.stApp div[data-baseweb="textarea"] {border: 1.5px solid #14304f !important; border-radius: 12px !important;}

/* Upload box */
[data-testid="stFileUploaderDropzone"] {background: #f1f5f9 !important;
    border: 2px dashed #14304f !important; border-radius: 12px !important;}
[data-testid="stFileUploaderDropzone"] * {color: #14304f !important;}
[data-testid="stFileUploaderDropzone"] button {background: #14304f !important; color: #ffffff !important;
    border: none !important; border-radius: 10px !important;}
[data-testid="stFileUploaderDropzone"] button * {color: #ffffff !important;}
[data-testid="stFileUploaderFile"] {background: #e2e8f0 !important; border-radius: 10px !important;}
[data-testid="stFileUploaderFile"] * {color: #14304f !important;}
[data-testid="stFileUploader"] * {color: #14304f !important;}
[data-testid="stFileUploader"] button, [data-testid="stFileUploader"] button * {color: #ffffff !important;}

/* Buttons: navy with white text */
div.stButton > button {background: #14304f !important; color: #ffffff !important; border: none !important;
       border-radius: 10px !important; padding: 0.6rem 2rem !important; font-weight: 700 !important;
       box-shadow: 0 3px 10px rgba(20,48,79,0.25);}
div.stButton > button * {color: #ffffff !important;}
div.stButton > button:hover {background: #1e4a7a !important;}

/* Score cards */
.card {background: #ffffff; border-radius: 14px; padding: 18px 20px; text-align: center;
       box-shadow: 0 4px 16px rgba(20,48,79,0.12); border: 1px solid #dbe3ec;}
.card .label {color: #64748b !important; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em;}
.card .value {font-size: 2.4rem; font-weight: 800; line-height: 1.3;}
.bar-bg {background: #e2e8f0; border-radius: 999px; height: 12px; margin: 20px 0 10px 0; overflow: hidden;}
.bar-fill {height: 100%; border-radius: 999px;}

/* Message boxes */
.note {padding: 14px 18px; border-radius: 12px; margin: 14px 0; font-weight: 600; border-left: 6px solid;}
.note-green {background: #dcfce7; color: #14532d !important; border-color: #16a34a;}
.note-blue {background: #dbeafe; color: #1e3a8a !important; border-color: #2563eb;}
.note-amber {background: #fef3c7; color: #78350f !important; border-color: #d97706;}
.note-red {background: #fee2e2; color: #7f1d1d !important; border-color: #dc2626;}

/* Skill chips */
.section-title {color: #14304f !important; font-size: 1.1rem; font-weight: 700; margin: 20px 0 8px 0;}
.chip {display: inline-block; padding: 6px 14px; margin: 4px 6px 4px 0; border-radius: 999px;
       font-size: 0.9rem; font-weight: 600;}
.chip-green {background: #dcfce7; color: #166534 !important; border: 1px solid #86efac;}
.chip-red {background: #fee2e2; color: #991b1b !important; border: 1px solid #fca5a5;}
.chip-blue {background: #dbeafe; color: #1e40af !important; border: 1px solid #93c5fd;}
.chip-gray {background: #f1f5f9; color: #334155 !important; border: 1px solid #cbd5e1;}
.muted {color: #64748b !important;}

/* Tabs */
button[data-baseweb="tab"], button[data-baseweb="tab"] * {color: #14304f !important;}
div[data-baseweb="tab-highlight"] {background: #14304f !important;}
div[data-baseweb="tab-border"] {background: #e2e8f0 !important;}
[data-testid="stText"] {color: #14304f !important;}

/* Resume preview popup (our own, pure HTML + CSS) */
.pv {margin: 10px 0 0 0;}
.pv > summary {list-style: none; cursor: pointer; display: inline-block; user-select: none;
       background: #14304f; color: #ffffff; font-weight: 700; padding: 0.6rem 2rem;
       border-radius: 10px; box-shadow: 0 3px 10px rgba(20,48,79,0.25);}
.pv > summary::-webkit-details-marker {display: none;}
.pv > summary::marker {content: "";}
.pv > summary:hover {background: #1e4a7a;}
.pv .pv-close {display: none;}
.pv[open] .pv-open {display: none;}
.pv[open] .pv-close {display: inline;}
/* when the popup is open, the same button becomes a Close button in the top right corner */
.pv[open] > summary {position: fixed; top: 16px; right: 28px; z-index: 1000002; padding: 0.5rem 1.3rem;}
.pv[open] .pv-overlay {position: fixed; top: 0; left: 0; right: 0; bottom: 0; z-index: 1000001;
       background: rgba(15,23,42,0.62); display: flex; justify-content: center; align-items: center;
       padding: 20px; box-sizing: border-box;}
.pv-card {background: #ffffff; padding: 14px; border-radius: 14px; box-shadow: 0 20px 60px rgba(0,0,0,0.45);
       max-height: 92vh; overflow: auto; box-sizing: border-box;}
.pv-card img {display: block; margin: 0 auto 12px auto; width: auto; height: auto;
       max-height: 84vh; max-width: 88vw;}
.pv-card img:last-child {margin-bottom: 0;}
.pv-text {max-width: 700px; max-height: 84vh; overflow: auto; color: #14304f !important; font-size: 0.95rem;}
</style>
"""


def score_color(score):
    """Green for a strong match, orange for medium, red for low."""
    if score >= 70:
        return "#16a34a"
    if score >= 40:
        return "#d97706"
    return "#dc2626"


def card(label, value_text, color):
    """HTML for one score card with a colored top border."""
    return (f'<div class="card" style="border-top: 5px solid {color}">'
            f'<div class="label">{label}</div>'
            f'<div class="value" style="color:{color}">{value_text}</div></div>')


def chips(items, css_class, empty_text):
    """Turn a list of words into colored chips."""
    if not items:
        return f'<span class="muted">{empty_text}</span>'
    return "".join(f'<span class="chip {css_class}">{item}</span>' for item in items)


def show_section(title, items, css_class, empty_text):
    """Show a section heading followed by colored chips."""
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(chips(items, css_class, empty_text), unsafe_allow_html=True)


def note(text, kind):
    """Show a colored message box (kind: green, blue, amber or red)."""
    st.markdown(f'<div class="note note-{kind}">{text}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def build_preview(name, data):
    """Build the HTML of the resume popup. Returns None if PyMuPDF is missing."""
    if name.lower().endswith(".pdf"):
        pages = pdf_to_images(data)
        if pages is None:
            return None
        body = "".join(
            f'<img src="data:image/png;base64,{base64.b64encode(p).decode()}" alt="Resume page {i + 1}">'
            for i, p in enumerate(pages[:MAX_PREVIEW_PAGES])
        )
    else:
        text = html.escape(extract_text(name, data)).replace("\n", "<br>")
        body = f'<div class="pv-text">{text}</div>'
    # Everything stays on ONE line: a blank line would break the HTML inside st.markdown
    return ('<details class="pv"><summary>'
            '<span class="pv-open">👀 Preview resume</span><span class="pv-close">✕ Close</span></summary>'
            f'<div class="pv-overlay"><div class="pv-card">{body}</div></div></details>')


def show_results(r, resume_text):
    """Draw the score cards, the progress bar and the skill tabs."""
    total_skills = len(r["matched"]) + len(r["missing"])

    c1, c2, c3 = st.columns(3)
    c1.markdown(card("Skill Match", f"{r['skill_score']}%", score_color(r["skill_score"])),
                unsafe_allow_html=True)
    c2.markdown(card("Text Similarity", f"{r['text_score']}%", NAVY), unsafe_allow_html=True)
    c3.markdown(card("Skills Matched", f"{len(r['matched'])} / {total_skills}", NAVY_LIGHT),
                unsafe_allow_html=True)

    color = score_color(r["skill_score"])
    st.markdown(
        f'<div class="bar-bg"><div class="bar-fill" '
        f'style="width:{min(r["skill_score"], 100)}%; background:{color};"></div></div>',
        unsafe_allow_html=True,
    )

    if r["skill_score"] >= 70:
        note("Strong match! Your resume covers most of the skills in this JD.", "green")
    elif r["skill_score"] >= 40:
        note("Decent match. Work on the missing skills in the Skills tab.", "blue")
    else:
        note("Low match. Focus on the missing skills in the Skills tab.", "amber")

    tab1, tab2, tab3 = st.tabs(["📊 Skills", "🔑 Other keywords", "📝 Extracted text"])
    with tab1:
        show_section("✅ Skills in the JD that you have", r["matched"], "chip-green", "None found.")
        show_section("❌ Skills in the JD missing from your resume", r["missing"], "chip-red",
                     "Nothing missing. 🎉")
        show_section("💡 Skills worth learning for AI roles", r["suggestions"], "chip-blue",
                     "You already cover these.")
    with tab2:
        show_section("JD keywords not found in your resume", r["other_keywords"], "chip-gray", "None.")
    with tab3:
        st.text(resume_text)


# ---------- Streamlit web page ----------
st.set_page_config(page_title="Resume vs JD Matcher", page_icon="📄", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>📄 Resume vs JD Matcher</h1>'
    '<p>Upload your resume, paste a job description and instantly see your skill gap. '
    'Built with Python, TF-IDF and Cosine Similarity.</p></div>',
    unsafe_allow_html=True,
)

left, right = st.columns(2, gap="large")
with left:
    st.markdown('<div class="step"><span class="num">1</span>Upload your resume</div>',
                unsafe_allow_html=True)
    resume_file = st.file_uploader("Resume (PDF or DOCX)", type=["pdf", "docx"],
                                   label_visibility="collapsed")
    st.markdown(f'<div class="hint">PDF or DOCX · Maximum file size: {MAX_MB} MB</div>',
                unsafe_allow_html=True)

    # Reject files bigger than the limit
    if resume_file is not None and resume_file.size > MAX_BYTES:
        note(f"This file is {resume_file.size / (1024 * 1024):.1f} MB. "
             f"Please upload a resume up to {MAX_MB} MB.", "red")
        resume_file = None

    # A popup that shows the uploaded resume
    if resume_file is not None:
        preview = build_preview(resume_file.name, resume_file.getvalue())
        if preview is None:
            note("Preview needs PyMuPDF. Run: python -m pip install pymupdf", "amber")
        else:
            st.markdown(preview, unsafe_allow_html=True)
with right:
    st.markdown('<div class="step"><span class="num">2</span>Paste the job description</div>',
                unsafe_allow_html=True)
    jd_text = st.text_area("Job Description", height=190, label_visibility="collapsed",
                           placeholder="Paste the job description here...")

if st.button("🚀 Analyze my resume"):
    if resume_file is None or not jd_text.strip():
        note("Please upload your resume (up to 10 MB) and paste the job description.", "amber")
    else:
        resume_text = extract_text(resume_file.name, resume_file.getvalue())
        if not resume_text.strip():
            note("Could not read text from this file. It may be a scanned image.", "red")
        else:
            # Save the result so it stays on screen when the preview popup opens
            st.session_state["result"] = analyze(resume_text, jd_text)
            st.session_state["resume_text"] = resume_text

if "result" in st.session_state:
    show_results(st.session_state["result"], st.session_state["resume_text"])