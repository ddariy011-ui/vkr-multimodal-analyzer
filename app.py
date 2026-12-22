import streamlit as st
import fitz  # PyMuPDF
import docx
import spacy
import nltk
import re
import os
import pickle
import urllib.request
import zipfile
import pandas as pd
import numpy as np
import plotly.express as px
from io import BytesIO
from PIL import Image as PILImage
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from lexicalrichness import LexicalRichness
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.drawing.image import Image as XLImage
from openpyxl.utils import get_column_letter

st.set_page_config(page_title="Multimodal Discourse Analyzer", layout="wide", page_icon="🎓")

BASE_DIR = "VKR_Corpus_Storage"
DB_FILE = os.path.join(BASE_DIR, "corpus_db.pkl")
IMG_DIR = os.path.join(BASE_DIR, "slides_img")
os.makedirs(IMG_DIR, exist_ok=True)

def load_db():
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    return {"slides": pd.DataFrame(), "summary": pd.DataFrame()}

def save_db(slides_df, summary_df):
    os.makedirs(BASE_DIR, exist_ok=True)
    with open(DB_FILE, "wb") as f:
        pickle.dump({"slides": slides_df, "summary": summary_df}, f)

if "db_loaded" not in st.session_state:
    db = load_db()
    st.session_state.slides_corpus = db["slides"]
    st.session_state.pres_summary = db["summary"]
    st.session_state.db_loaded = True

if "selected_pair_view" not in st.session_state:
    st.session_state.selected_pair_view = None
if "edit_target" not in st.session_state:
    st.session_state.edit_target = None

@st.cache_resource
def load_nlp():
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    from nltk.corpus import wordnet as wn

    model_dir = "/tmp/en_core_web_sm-3.8.0/en_core_web_sm/en_core_web_sm-3.8.0"
    if not os.path.exists(model_dir):
        host = "https://" + "github.com"
        path = "/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
        whl_path = "/tmp/en_model.whl"
        urllib.request.urlretrieve(host + path, whl_path)
        with zipfile.ZipFile(whl_path, "r") as z:
            z.extractall("/tmp/en_core_web_sm-3.8.0")
    nlp = spacy.load(model_dir)
    return nlp, wn

with st.spinner("Инициализация лингвистических модулей (spaCy + WordNet)..."):
    nlp, wn = load_nlp()

HEDGING_WORDS = {
    "might", "may", "could", "would", "suggest", "suggests", "suggested", "appear", "appears",
    "likely", "unlikely", "possibly", "perhaps", "presumably", "indicate", "indicates", "indicated",
    "hypothesis", "hypothesize", "estimate", "estimated", "potential", "potentially", "seem", "seems",
    "apparently", "arguably", "roughly", "approximately"
}
CONNECTORS = {
    "however", "therefore", "consequently", "moreover", "furthermore", "whereas", "although",
    "nevertheless", "nonetheless", "thus", "hence", "besides", "meanwhile", "conversely", "instead",
    "because", "since", "while", "despite", "yet"
}
GENRE_CLICHES = [
    r"key takeaways?", r"call to action", r"next steps?", r"welcome to", r"thank you for your attention",
    r"in conclusion", r"summary", r"overview", r"introduction", r"спасибо за внимание"
]
INTENSIFIERS = {
    "crucial", "profound", "groundbreaking", "urgent", "astonishing", "dramatic", "drastically",
    "fundamental", "fundamentally", "massive", "vast", "critical", "vital", "unprecedented", "escalating",
    "severe", "serious", "major", "primary", "significant"
}

def extract_source_text(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    elif name.endswith(".docx"):
        doc = docx.Document(uploaded_file)
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    elif name.endswith(".pdf"):
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        return "\n".join([page.get_text("text") for page in doc])
    return ""

def get_wordnet_rel(w1, w2):
    w1, w2 = w1.lower(), w2.lower()
    if w1 == w2:
        return None
    s1, s2 = wn.synsets(w1), wn.synsets(w2)
    if not s1 or not s2:
        return None
    if set(s1) & set(s2):
        return "synonym"
    h1 = set(h for s in s1 for h in s.closure(lambda x: x.hypernyms(), depth=2))
    h2 = set(h for s in s2 for h in s.closure(lambda x: x.hypernyms(), depth=2))
    if set(s2) & h1:
        return "generalization"
    if set(s1) & h2:
        return "specification"
    for syn1 in s1[:2]:
        for syn2 in s2[:2]:
            if syn1.pos() == syn2.pos():
                sim = syn1.wup_similarity(syn2)
                if sim and sim >= 0.82:
                    return "synonym"
    return None

def analyze_slide_transformations(matched_src_sents, slide_sents, full_src_lower, src_nums):
    if not matched_src_sents or not slide_sents:
        return {}
    vec = TfidfVectorizer(stop_words="english")
    try:
        tfidf = vec.fit_transform(matched_src_sents + slide_sents)
        src_m = tfidf[:len(matched_src_sents)]
        sld_m = tfidf[len(matched_src_sents):]
        sim_mat = cosine_similarity(sld_m, src_m)
    except Exception:
        sim_mat = np.zeros((len(slide_sents), len(matched_src_sents)))

    syns, gens, specs, noms, comps, conns, dehedges, genres, halls, lex_d = [], [], [], [], [], [], [], [], [], []

    for i, s_sent in enumerate(slide_sents):
        s_doc = nlp(s_sent)
        s_alpha = [t for t in s_doc if t.is_alpha]
        if len(s_alpha) < 2:
            continue

        for c in GENRE_CLICHES:
            if re.search(c, s_sent, re.IGNORECASE):
                genres.append(f"Презентационное клише: «{s_sent}»")
        for t in s_alpha:
            if t.lemma_.lower() in INTENSIFIERS and t.lemma_.lower() not in full_src_lower:
                genres.append(f"Добавлен оценочный интенсификатор «{t.text}» в «{s_sent[:55]}...»")

        best_idx = int(np.argmax(sim_mat[i])) if sim_mat.shape[1] > 0 else 0
        best_sim = sim_mat[i][best_idx] if sim_mat.shape[1] > 0 else 0.0
        o_sent = matched_src_sents[best_idx]

        sld_nums = set(re.findall(r"\b\d+(?:[\.,]\d+)?\b", s_sent)) - src_nums
        new_nouns = [t.text for t in s_alpha if t.pos_ in ("NOUN", "PROPN") and len(t.text) > 4 and t.lemma_.lower() not in full_src_lower]
        if best_sim < 0.12 and len(s_alpha) >= 5 and not any(re.search(c, s_sent, re.IGNORECASE) for c in GENRE_CLICHES):
            reason = f"новые цифры: {sld_nums}" if sld_nums else f"новые понятия: {', '.join(new_nouns[:3])}"
            halls.append(f"Неподтвержденный тезис ({reason}): «{s_sent}»")

        if best_sim < 0.15:
            continue

        o_doc = nlp(o_sent)
        o_alpha = [t for t in o_doc if t.is_alpha]
        o_lemmas = {t.lemma_.lower(): t for t in o_alpha if not t.is_stop and len(t.text) > 3}
        s_lemmas = {t.lemma_.lower(): t for t in s_alpha if not t.is_stop and len(t.text) > 3}

        for nk in set(s_lemmas.keys()) - set(o_lemmas.keys()):
            st_tok = s_lemmas[nk]
            for ok in set(o_lemmas.keys()) - set(s_lemmas.keys()):
                ot_tok = o_lemmas[ok]
                if ot_tok.pos_ in ("VERB", "ADJ") and st_tok.pos_ == "NOUN" and nk[:4] == ok[:4]:
                    noms.append(f"«{ot_tok.text}» ({ot_tok.pos_}) → «{st_tok.text}» (NOUN)")
                elif ot_tok.pos_ == st_tok.pos_:
                    rel = get_wordnet_rel(ok, nk)
                    if rel == "synonym":
                        syns.append(f"«{ot_tok.text}» → «{st_tok.text}»")
                    elif rel == "generalization":
                        gens.append(f"«{ot_tok.text}» → «{st_tok.text}» (родовое)")
                    elif rel == "specification":
                        specs.append(f"«{ot_tok.text}» → «{st_tok.text}» (видовое)")

        o_terms = [t.text for t in o_alpha if t.pos_ in ("NOUN", "PROPN")]
        s_terms = [t.text for t in s_alpha if t.pos_ in ("NOUN", "PROPN")]
        o_d = round(len(o_terms) / max(len(o_alpha), 1) * 100)
        s_d = round(len(s_terms) / max(len(s_alpha), 1) * 100)
        if abs(s_d - o_d) >= 12:
            lex_d.append(f"Плотность терминов: {o_d}% → {s_d}% ({', '.join(s_terms[:3])})")

        is_ellip = not any(t.pos_ in ("VERB", "AUX") for t in s_doc)
        if is_ellip:
            comps.append(f"[Эллипсис/Назывное]: «{o_sent[:50]}...» → «{s_sent}»")
        elif len(o_alpha) - len(s_alpha) >= 6:
            comps.append(f"[Сжатие -{len(o_alpha)-len(s_alpha)} сл.]: «{o_sent[:55]}...» → «{s_sent[:55]}...»")

        dropped_c = {t.text.lower() for t in o_alpha if t.text.lower() in CONNECTORS} - {t.text.lower() for t in s_alpha if t.text.lower() in CONNECTORS}
        if dropped_c:
            conns.append(f"Опущен коннектор «{', '.join(dropped_c)}» в «{s_sent[:50]}...»")

        dropped_h = {t.text.lower() for t in o_alpha if t.lemma_.lower() in HEDGING_WORDS} - {t.text.lower() for t in s_alpha if t.lemma_.lower() in HEDGING_WORDS}
        if dropped_h:
            dehedges.append(f"Удалена неуверенность «{', '.join(dropped_h)}»: «{o_sent[:50]}...» → «{s_sent[:50]}...»")

    def fmt(lst):
        uniq = list(dict.fromkeys(lst))
        return "\n".join([f"{idx+1}. {item}" for idx, item in enumerate(uniq)]) if uniq else "не выявлено"

    return {
        "synonyms": fmt(syns), "generalization": fmt(gens), "specification": fmt(specs),
        "lex_density": fmt(lex_d), "nominalization": fmt(noms), "compression": fmt(comps),
        "connectors": fmt(conns), "dehedging": fmt(dehedges), "genre": fmt(genres),
        "hallucinations": fmt(halls)
    }

def analyze_visuals_light(page, doc_pdf, slide_text, has_conn_loss):
    blocks = page.get_text("blocks")
    text_blocks = [b for b in blocks if b[6] == 0 and len(b[4].strip()) > 10]
    text_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in text_blocks)
    y_coords = [round(b[1], -1) for b in text_blocks]

    has_columns = any(c >= 2 for c in Counter(y_coords).values())
    has_bullets = bool(re.search(r"(^|\n)\s*([•\-\*]|\d+\.)\s+", slide_text))
    has_arrows = "→" in slide_text or "->" in slide_text
    has_table = len(page.find_tables().tables) > 0 or "[TABLE]" in slide_text
    has_diagram = len(page.get_drawings()) > 25 or "[GRAPHIC]" in slide_text

    spat = []
    if has_table: spat.append("Табличная матрица")
    if has_diagram: spat.append("Схема / Диаграмма / Инфографика")
    if has_columns: spat.append("Многоколоночная верстка")
    if has_bullets: spat.append("Маркированный/нумерованный список")
    if has_arrows: spat.append("Векторная схема со стрелками")

    spat_desc = "; ".join(spat) if spat else "Сплошной линейный текст"
    if spat and has_conn_loss:
        spat_desc += " [Замена утраченных союзов версткой]"

    images = page.get_images(full=True)
    img_cnt, total_img_area = 0, 0
    for img_info in images:
        base_img = doc_pdf.extract_image(img_info[0])
        img = PILImage.open(BytesIO(base_img["image"]))
        if img.width > 110 and img.height > 110:
            img_cnt += 1
            total_img_area += img.width * img.height

    if img_cnt > 0:
        vis_desc = f"Растровых иллюстраций: {img_cnt} шт." + (f" + Верстка: {'; '.join(spat)}" if spat else "")
        vis_func = "Иллюстративно-декоративная / тематическая визуализация"
        coh = "Требует визуальной верификации (растровое изображение)"
    elif has_table or has_diagram:
        vis_desc = f"Графический модус: {'; '.join(spat)}"
        vis_func = "Компенсаторно-структурирующая (перенос данных в схему/таблицу)"
        coh = "Межсемиотическая компенсация"
    elif spat:
        vis_desc = f"Текстово-композиционный модус: {'; '.join(spat)}"
        vis_func = "Композиционно-структурирующая"
        coh = "Визуальное членение текста"
    else:
        vis_desc = "Только текстовые блоки"
        vis_func = "Отсутствует"
        coh = "Мономодальный слайд"

    if (has_table or has_diagram) and len(slide_text) < 350:
        dom = "Визуально-графическая"
    elif img_cnt > 0 and total_img_area > text_area * 1.3 and len(slide_text) < 250:
        dom = "Визуальная"
    elif img_cnt > 0 or spat:
        dom = "Вербально-визуальная"
    else:
        dom = "Вербальная"

    comp_note = "Перенос данных/связей в схему или таблицу" if (has_table or has_diagram) else "не выявлено"
    return vis_desc, vis_func, dom, coh, spat_desc, comp_note

def build_styled_excel(df_slides, df_summary):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    header_groups = [
        ("Метаданные", "D9E1F2", ["ID_презентации", "Метаданные_статьи", "ИИ_сервис", "Номер_слайда", "Скриншот_слайда"]),
        ("Текстовый компонент", "EDEDED", ["Текст_исходный", "Текст_со_слайда"]),
        ("Макросемантика", "FCE4D6", ["Полнота_и_опущения", "Искажения_и_галлюцинации", "Сбои_локализации"]),
        ("Лексические трансформации", "DDEBF7", ["Синонимическое_перефразирование", "Генерализация", "Конкретизация", "Лексическое_разнообразие_и_плотность"]),
        ("Грамматические трансформации", "B4C6E7", ["Номинализация", "Синтаксическая_компрессия_и_сегментация", "Утрата_дискурсивных_коннекторов"]),
        ("Стилистические / прагматические", "E2EFDA", ["Де_хеджирование", "Жанровая_интерференция_и_оценочность"]),
        ("Мультимодальные особенности", "F4CCCC", ["Описание_визуального_модуса", "Функция_визуала", "Доминанта", "Когерентность_модусов", "Пространственный_синтаксис", "Межсемиотическая_компенсация"])
    ]

    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for srv in df_slides["ИИ_сервис"].unique():
        sub_df = df_slides[df_slides["ИИ_сервис"] == srv].reset_index(drop=True)
        ws = wb.create_sheet(title=str(srv))

        col_idx = 1
        ordered_cols = []
        for group_title, color, cols in header_groups:
            fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
            ws.merge_cells(start_row=1, start_column=col_idx, end_row=1, end_column=col_idx + len(cols) - 1)
            top_cell = ws.cell(row=1, column=col_idx, value=group_title)
            top_cell.fill = fill
            top_cell.font = Font(bold=True, size=11)
            top_cell.alignment = Alignment(horizontal="center", vertical="center")

            for c_name in cols:
                sub_cell = ws.cell(row=2, column=col_idx, value=c_name.replace("_", " "))
                sub_cell.fill = fill
                sub_cell.font = Font(bold=True, size=10)
                sub_cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                sub_cell.border = border
                ws.cell(row=1, column=col_idx).border = border
                ordered_cols.append(c_name)
                col_idx += 1

        ws.row_dimensions[1].height = 25
        ws.row_dimensions[2].height = 35

        for r_idx, row in sub_df.iterrows():
            excel_row = r_idx + 3
            ws.row_dimensions[excel_row].height = 100
            for c_i, col_name in enumerate(ordered_cols, start=1):
                cell = ws.cell(row=excel_row, column=c_i)
                cell.border = border
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                if col_name == "Скриншот_слайда":
                    img_path = os.path.join(IMG_DIR, f"{row['ID_презентации']}_{srv}_{row['Номер_слайда']}.png")
                    if os.path.exists(img_path):
                        xl_img = XLImage(img_path)
                        xl_img.width = 160
                        xl_img.height = 90
                        ws.add_image(xl_img, f"{get_column_letter(c_i)}{excel_row}")
                else:
                    cell.value = row.get(col_name, "")

        for c_i, col_name in enumerate(ordered_cols, start=1):
            ws.column_dimensions[get_column_letter(c_i)].width = 24 if col_name == "Скриншот_слайда" else 32

    ws_sum = wb.create_sheet(title="Сводная_статистика")
    for c_i, col_name in enumerate(df_summary.columns, start=1):
        c = ws_sum.cell(row=1, column=c_i, value=col_name.replace("_", " "))
        c.font = Font(bold=True)
    for r_i, row in df_summary.iterrows():
        for c_i, col_name in enumerate(df_summary.columns, start=1):
            ws_sum.cell(row=r_i + 2, column=c_i, value=row[col_name])

    out = BytesIO()
    wb.save(out)
    return out.getvalue()

# --- БОКОВАЯ ПАНЕЛЬ ---
st.sidebar.title("⚙️ Загрузка материалов")
art_id = st.sidebar.text_input("ID статьи (одинаковый для пары)", value="ART_01")
service_name = st.sidebar.selectbox("ИИ-сервис", ["Gamma", "Presentacium"])
source_file = st.sidebar.file_uploader("1. Исходная статья (.txt, .docx, .pdf)", type=["txt", "docx", "pdf"])
pdf_file = st.sidebar.file_uploader("2. Презентация (.pdf)", type=["pdf"])
run_btn = st.sidebar.button("🚀 Запустить анализ и сохранить", type="primary", use_container_width=True)

if not st.session_state.pres_summary.empty:
    st.sidebar.success(f"📊 В корпусе: {len(st.session_state.pres_summary)} през. ({len(st.session_state.slides_corpus)} сл.)")

st.title("🎓 Цифровой анализатор мультимодальных вторичных текстов")

tab_names = ["🔬 Послайдовый разбор", "⚖️ Сравнение сервисов", "📈 Статистика и графики", "🗂️ Реестр корпуса и Excel"]
active_tab = st.radio("Разделы:", tab_names, horizontal=True, label_visibility="collapsed", key="nav_radio")

if run_btn:
    if not source_file or not pdf_file:
        st.error("⚠️ Загрузите исходную статью и PDF-презентацию.")
    else:
        prog = st.progress(0, text="Анализ исходного текста...")
        source_text = extract_source_text(source_file)
        src_paragraphs = [p.strip() for p in source_text.split("\n") if len(p.strip()) > 25]
        src_sents = [s.text.strip() for s in nlp(source_text).sents if len(s.text.strip()) > 12]
        src_nums = set(re.findall(r"\b\d+(?:[\.,]\d+)?\b", source_text))

        src_doc = nlp(source_text)
        src_alpha = [t for t in src_doc if t.is_alpha]
        src_mtld = round(LexicalRichness(source_text).mtld(), 2) if len(src_alpha) > 15 else 0.0
        src_hedges = [t.text for t in src_alpha if t.lemma_.lower() in HEDGING_WORDS]
        src_conns = [t.text for t in src_alpha if t.lemma_.lower() in CONNECTORS]

        doc_pdf = fitz.open(stream=pdf_file.read(), filetype="pdf")
        total_pages = len(doc_pdf)
        records, all_pres_text = [], []

        vec_para = TfidfVectorizer(stop_words="english")
        para_matrix = vec_para.fit_transform(src_paragraphs)

        for idx in range(total_pages):
            prog.progress(int((idx + 1) / total_pages * 90), text=f"Анализ слайда {idx + 1} из {total_pages}...")
            page = doc_pdf[idx]
            slide_text = page.get_text("text").strip()
            all_pres_text.append(slide_text)

            pix = page.get_pixmap(dpi=95)
            pix.save(os.path.join(IMG_DIR, f"{art_id}_{service_name}_{idx + 1}.png"))

            s_vec = vec_para.transform([slide_text])
            sims = cosine_similarity(s_vec, para_matrix)[0]
            top_idx = np.argsort(sims)[::-1][:2]
            matched_src = "\n\n".join([f"[Абзац {i+1} | сходство {round(sims[i], 2)}]: {src_paragraphs[i]}" for i in top_idx])
            best_context = " ".join([src_paragraphs[i] for i in top_idx])

            matched_src_sents = [s.text.strip() for s in nlp(best_context).sents if len(s.text.strip()) > 12]
            slide_sents = [s.text.strip() for s in nlp(slide_text).sents if len(s.text.strip()) > 10]

            shifts = analyze_slide_transformations(matched_src_sents, slide_sents, source_text.lower(), src_nums)

            omitted = []
            if matched_src_sents and slide_sents:
                v_om = TfidfVectorizer(stop_words="english")
                try:
                    m_om = v_om.fit_transform(matched_src_sents + slide_sents)
                    sim_om = cosine_similarity(m_om[:len(matched_src_sents)], m_om[len(matched_src_sents):])
                    for r_i, ms in enumerate(matched_src_sents):
                        if np.max(sim_om[r_i]) < 0.15:
                            omitted.append(f"{len(omitted)+1}. «{ms}»")
                except Exception:
                    pass
            omissions_str = "\n".join(omitted) if omitted else "не выявлено"

            cyr = re.findall(r"[а-яА-ЯёЁ]+", slide_text)
            loc_err = f"Сбой локализации (кириллица): «{' '.join(cyr[:8])}»" if cyr else "не выявлено"

            has_conn_loss = shifts.get("connectors", "не выявлено") != "не выявлено"
            vis_desc, vis_func, dom, coh, spat_desc, comp_note = analyze_visuals_light(page, doc_pdf, slide_text, has_conn_loss)

            records.append({
                "ID_презентации": art_id,
                "Метаданные_статьи": source_file.name,
                "ИИ_сервис": service_name,
                "Номер_слайда": idx + 1,
                "Скриншот_слайда": "[Изображение в Excel]",
                "Текст_исходный": matched_src,
                "Текст_со_слайда": slide_text,
                "Полнота_и_опущения": omissions_str,
                "Искажения_и_галлюцинации": shifts.get("hallucinations", "не выявлено"),
                "Сбои_локализации": loc_err,
                "Синонимическое_перефразирование": shifts.get("synonyms", "не выявлено"),
                "Генерализация": shifts.get("generalization", "не выявлено"),
                "Конкретизация": shifts.get("specification", "не выявлено"),
                "Лексическое_разнообразие_и_плотность": shifts.get("lex_density", "не выявлено"),
                "Номинализация": shifts.get("nominalization", "не выявлено"),
                "Синтаксическая_компрессия_и_сегментация": shifts.get("compression", "не выявлено"),
                "Утрата_дискурсивных_коннекторов": shifts.get("connectors", "не выявлено"),
                "Де_хеджирование": shifts.get("dehedging", "не выявлено"),
                "Жанровая_интерференция_и_оценочность": shifts.get("genre", "не выявлено"),
                "Описание_визуального_модуса": vis_desc,
                "Функция_визуала": vis_func,
                "Доминанта": dom,
                "Когерентность_модусов": coh,
                "Пространственный_синтаксис": spat_desc,
                "Межсемиотическая_компенсация": comp_note
            })

        full_pres = "\n".join(all_pres_text)
        pres_doc = nlp(full_pres)
        pres_alpha = [t for t in pres_doc if t.is_alpha]
        pres_sents = [s.text.strip() for s in pres_doc.sents if len(s.text.strip()) > 12]

        comp_pct = round((1 - len(pres_alpha) / max(len(src_alpha), 1)) * 100, 1)
        pres_mtld = round(LexicalRichness(full_pres).mtld(), 2) if len(pres_alpha) > 15 else 0.0
        pres_hedges = [t.text for t in pres_alpha if t.lemma_.lower() in HEDGING_WORDS]
        pres_conns = [t.text for t in pres_alpha if t.lemma_.lower() in CONNECTORS]

        if pres_sents and src_sents:
            v_all = TfidfVectorizer(stop_words="english")
            m_all = v_all.fit_transform(src_sents + pres_sents)
            sim_all = cosine_similarity(m_all[:len(src_sents)], m_all[len(src_sents):])
            completeness = round((np.sum(np.max(sim_all, axis=1) >= 0.18) / len(src_sents)) * 100, 1)
        else:
            completeness = 0.0

        sum_row = {
            "ID_презентации": art_id,
            "Метаданные_статьи": source_file.name,
            "ИИ_сервис": service_name,
            "Слайдов": total_pages,
            "Сжатие_объема_%": comp_pct,
            "Сохранение_смысла_%": completeness,
            "MTLD_оригинал": src_mtld,
            "MTLD_слайды": pres_mtld,
            "Утрата_хеджирования_%": round((1 - len(pres_hedges) / max(len(src_hedges), 1)) * 100, 1) if src_hedges else 0.0,
            "Утрата_коннекторов_%": round((1 - len(pres_conns) / max(len(src_conns), 1)) * 100, 1) if src_conns else 0.0
        }

        df_new = pd.DataFrame(records)
        df_sum_new = pd.DataFrame([sum_row])

        if not st.session_state.slides_corpus.empty:
            st.session_state.slides_corpus = st.session_state.slides_corpus[
                ~((st.session_state.slides_corpus["ID_презентации"] == art_id) & (st.session_state.slides_corpus["ИИ_сервис"] == service_name))
            ]
        st.session_state.slides_corpus = pd.concat([st.session_state.slides_corpus, df_new], ignore_index=True)

        if not st.session_state.pres_summary.empty:
            st.session_state.pres_summary = st.session_state.pres_summary[
                ~((st.session_state.pres_summary["ID_презентации"] == art_id) & (st.session_state.pres_summary["ИИ_сервис"] == service_name))
            ]
        st.session_state.pres_summary = pd.concat([st.session_state.pres_summary, df_sum_new], ignore_index=True)

        save_db(st.session_state.slides_corpus, st.session_state.pres_summary)
        st.session_state.selected_pair_view = f"{art_id} — {service_name}"
        prog.progress(100, text="✅ Готово! Данные сохранены.")

# --- ВКЛАДКИ ---
if active_tab == "🔬 Послайдовый разбор":
    if st.session_state.slides_corpus.empty:
        st.info("👈 Загрузите статью и PDF-презентацию в меню слева.")
    else:
        pairs = st.session_state.pres_summary.apply(lambda r: f"{r['ID_презентации']} — {r['ИИ_сервис']}", axis=1).tolist()
        def_idx = pairs.index(st.session_state.selected_pair_view) if st.session_state.selected_pair_view in pairs else len(pairs) - 1
        sel = st.selectbox("Выберите презентацию:", pairs, index=def_idx)
        st.session_state.selected_pair_view = sel
        s_id, s_srv = sel.split(" — ")

        cur_sum = st.session_state.pres_summary[(st.session_state.pres_summary["ID_презентации"] == s_id) & (st.session_state.pres_summary["ИИ_сервис"] == s_srv)].iloc[0]
        cur_sld = st.session_state.slides_corpus[(st.session_state.slides_corpus["ID_презентации"] == s_id) & (st.session_state.slides_corpus["ИИ_сервис"] == s_srv)]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Сжатие текста", f"{cur_sum['Сжатие_объема_%']}%")
        c2.metric("Сохранение смысла", f"{cur_sum['Сохранение_смысла_%']}%")
        c3.metric("Утрата Hedging", f"{cur_sum['Утрата_хеджирования_%']}%")
        c4.metric("Утрата коннекторов", f"{cur_sum['Утрата_коннекторов_%']}%")

        for _, r in cur_sld.iterrows():
            with st.expander(f"Слайд {r['Номер_слайда']} | Доминанта: {r['Доминанта']}", expanded=True):
                col_i, col_t = st.columns([1, 3])
                with col_i:
                    img_p = os.path.join(IMG_DIR, f"{s_id}_{s_srv}_{r['Номер_слайда']}.png")
                    if os.path.exists(img_p):
                        st.image(img_p, caption=f"Слайд {r['Номер_слайда']}", use_container_width=True)
                with col_t:
                    st.dataframe(pd.DataFrame([r]).drop(columns=["Скриншот_слайда"]).T.rename(columns={0: "Выявленные трансформации"}), use_container_width=True)

elif active_tab == "⚖️ Сравнение сервисов":
    if st.session_state.pres_summary.empty:
        st.info("Нет данных.")
    else:
        cnt = st.session_state.pres_summary.groupby("ID_презентации")["ИИ_сервис"].nunique()
        paired = cnt[cnt >= 2].index.tolist()
        if not paired:
            st.warning("Загрузите вторую презентацию с тем же ID статьи для сравнения.")
        else:
            c_art = st.selectbox("Статья:", paired)
            c_df = st.session_state.pres_summary[st.session_state.pres_summary["ID_презентации"] == c_art]
            st.dataframe(c_df.set_index("ИИ_сервис").T, use_container_width=True)
            melted = c_df.melt(id_vars=["ИИ_сервис"], value_vars=["Сжатие_объема_%", "Сохранение_смысла_%", "Утрата_хеджирования_%", "Утрата_коннекторов_%"], var_name="Метрика", value_name="Процент")
            st.plotly_chart(px.bar(melted, x="Метрика", y="Процент", color="ИИ_сервис", barmode="group", text_auto=True), use_container_width=True)

elif active_tab == "📈 Статистика и графики":
    if st.session_state.pres_summary.empty:
        st.info("Нет данных.")
    else:
        agg = st.session_state.pres_summary.groupby("ИИ_сервис")[["Сжатие_объема_%", "Сохранение_смысла_%", "Утрата_хеджирования_%", "Утрата_коннекторов_%"]].mean().round(2).reset_index()
        st.dataframe(agg, use_container_width=True)
        trans_cols = [
            "Полнота_и_опущения", "Искажения_и_галлюцинации", "Сбои_локализации",
            "Синонимическое_перефразирование", "Генерализация", "Конкретизация",
            "Лексическое_разнообразие_и_плотность", "Номинализация",
            "Синтаксическая_компрессия_и_сегментация", "Утрата_дискурсивных_коннекторов",
            "Де_хеджирование", "Жанровая_интерференция_и_оценочность", "Межсемиотическая_компенсация"
        ]
        freq_rows = []
        for srv in st.session_state.slides_corpus["ИИ_сервис"].unique():
            sub = st.session_state.slides_corpus[st.session_state.slides_corpus["ИИ_сервис"] == srv]
            for col in trans_cols:
                cnt_d = sum(1 for v in sub[col] if str(v).strip().lower() != "не выявлено")
                freq_rows.append({"Сервис": srv, "Трансформация": col.replace("_", " "), "Доля_слайдов_%": round(cnt_d / max(len(sub), 1) * 100, 1)})
        st.plotly_chart(px.bar(pd.DataFrame(freq_rows), x="Доля_слайдов_%", y="Трансформация", color="Сервис", barmode="group", orientation="h"), use_container_width=True)

elif active_tab == "🗂️ Реестр корпуса и Excel":
    if st.session_state.pres_summary.empty:
        st.info("Реестр пуст.")
    else:
        for idx, row in st.session_state.pres_summary.iterrows():
            pair_key = f"{row['ID_презентации']} — {row['ИИ_сервис']}"
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([4, 1.3, 1.3, 1])
                with c1:
                    st.markdown(f"**{row['ID_презентации']} | `{row['ИИ_сервис']}`** ({row['Метаданные_статьи']})")
                    st.caption(f"Слайдов: {row['Слайдов']} | Сжатие: {row['Сжатие_объема_%']}% | Смысл: {row['Сохранение_смысла_%']}%")
                with c2:
                    if st.button("👁️ Открыть", key=f"op_{idx}", use_container_width=True):
                        st.session_state.selected_pair_view = pair_key
                        st.session_state.nav_radio = "🔬 Послайдовый разбор"
                        st.rerun()
                with c3:
                    if st.button("✏️ Изменить", key=f"ed_{idx}", use_container_width=True):
                        st.session_state.edit_target = (row['ID_презентации'], row['ИИ_сервис'])
                with c4:
                    if st.button("🗑️ Удалить", key=f"dl_{idx}", use_container_width=True):
                        st.session_state.pres_summary = st.session_state.pres_summary[~((st.session_state.pres_summary["ID_презентации"] == row['ID_презентации']) & (st.session_state.pres_summary["ИИ_сервис"] == row['ИИ_сервис']))].reset_index(drop=True)
                        st.session_state.slides_corpus = st.session_state.slides_corpus[~((st.session_state.slides_corpus["ID_презентации"] == row['ID_презентации']) & (st.session_state.slides_corpus["ИИ_сервис"] == row['ИИ_сервис']))].reset_index(drop=True)
                        save_db(st.session_state.slides_corpus, st.session_state.pres_summary)
                        st.rerun()

                if st.session_state.edit_target == (row['ID_презентации'], row['ИИ_сервис']):
                    with st.form(key=f"fe_{idx}"):
                        nid = st.text_input("Новый ID", value=row['ID_презентации'])
                        nsrv = st.selectbox("Сервис", ["Gamma", "Presentacium"], index=0 if row['ИИ_сервис'] == "Gamma" else 1)
                        if st.form_submit_button("💾 Сохранить"):
                            oid, osrv = st.session_state.edit_target
                            for s_num in range(1, int(row['Слайдов']) + 1):
                                op = os.path.join(IMG_DIR, f"{oid}_{osrv}_{s_num}.png")
                                np_p = os.path.join(IMG_DIR, f"{nid}_{nsrv}_{s_num}.png")
                                if os.path.exists(op): os.rename(op, np_p)
                            st.session_state.pres_summary.loc[(st.session_state.pres_summary["ID_презентации"] == oid) & (st.session_state.pres_summary["ИИ_сервис"] == osrv), ["ID_презентации", "ИИ_сервис"]] = [nid, nsrv]
                            st.session_state.slides_corpus.loc[(st.session_state.slides_corpus["ID_презентации"] == oid) & (st.session_state.slides_corpus["ИИ_сервис"] == osrv), ["ID_презентации", "ИИ_сервис"]] = [nid, nsrv]
                            save_db(st.session_state.slides_corpus, st.session_state.pres_summary)
                            st.session_state.edit_target = None
                            st.rerun()

        st.divider()
        excel_bytes = build_styled_excel(st.session_state.slides_corpus, st.session_state.pres_summary)
        st.download_button(
            label="📥 Скачать оформленный Excel-корпус (.xlsx)",
            data=excel_bytes,
            file_name="Корпус_диплом_Мультимодальные_трансформации.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )
