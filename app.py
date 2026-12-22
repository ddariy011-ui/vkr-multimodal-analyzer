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

# --- КАСТОМНЫЙ CSS ДЛЯ КОМПАКТНОГО ЗАГОЛОВКА И ПРЯМОУГОЛЬНЫХ КНОПОК НАВИГАЦИИ ---
st.markdown("""
<style>
    /* Поднимаем контент выше, убирая лишний отступ сверху */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
    }
    /* Аккуратный компактный заголовок */
    .custom-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #1E293B;
        margin-top: 0;
        margin-bottom: 0.8rem;
        line-height: 1.2;
    }
    /* Превращаем radio-кнопки в стильные прямоугольные кнопки */
    div[role="radiogroup"] {
        display: flex;
        flex-direction: row;
        gap: 10px;
        margin-bottom: 1.2rem;
    }
    div[role="radiogroup"] > label {
        background-color: #E2E8F0; /* Чуть темнее белого фона */
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 8px 18px;
        cursor: pointer;
        transition: all 0.2s ease;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    div[role="radiogroup"] > label:hover {
        background-color: #CBD5E1;
        border-color: #94A3B8;
    }
    /* Прячем стандартный кружок radio-кнопки */
    div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    /* Текст внутри кнопок */
    div[role="radiogroup"] > label p {
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        color: #1E293B !important;
        margin: 0 !important;
    }
    /* Выделение активной (выбранной) вкладки */
    div[role="radiogroup"] > label[data-checked="true"],
    div[role="radiogroup"] > label:has(input:checked) {
        background-color: #CBD5E1 !important;
        border: 2px solid #475569 !important;
        box-shadow: inset 0 1px 3px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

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

# Безопасное переключение вкладки до отрисовки виджета
if "jump_to_tab" in st.session_state and st.session_state.jump_to_tab:
    st.session_state.nav_radio = st.session_state.jump_to_tab
    st.session_state.jump_to_tab = None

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

with st.spinner("Загрузка лингвистических модулей (spaCy + WordNet)..."):
    nlp, wn = load_nlp()

HEDGING_WORDS = {
    "might", "may", "could", "would", "suggest", "suggests", "suggested", "appear", "appears",
    "likely", "unlikely", "possibly", "perhaps", "presumably", "indicate", "indicates", "indicated",
    "hypothesis", "hypothesize", "estimate", "estimated", "potential", "potentially", "seem", "seems",
    "apparently", "arguably", "roughly", "approximately", "around", "nearly", "almost"
}
CONNECTORS = {
    "however", "therefore", "consequently", "moreover", "furthermore", "whereas", "although",
    "nevertheless", "nonetheless", "thus", "hence", "besides", "meanwhile", "conversely", "instead",
    "because", "since", "while", "despite", "yet", "so", "accordingly"
}
GENRE_CLICHES = [
    r"key takeaways?", r"call to action", r"next steps?", r"welcome to", r"thank you for your attention",
    r"in conclusion", r"summary", r"overview", r"introduction", r"спасибо за внимание"
]
INTENSIFIERS = {
    "crucial", "profound", "groundbreaking", "urgent", "astonishing", "dramatic", "drastically",
    "fundamental", "fundamentally", "massive", "vast", "critical", "vital", "unprecedented", "escalating",
    "severe", "serious", "major", "primary", "significant", "resilient"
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

def lemmatize_for_tfidf(texts):
    res = []
    for txt in texts:
        doc = nlp(txt.lower())
        lemmas = [t.lemma_ for t in doc if t.is_alpha and not t.is_stop and len(t.text) > 2]
        res.append(" ".join(lemmas) if lemmas else txt.lower())
    return res

def get_wordnet_rel(w1, w2, pos_tag=None):
    w1, w2 = w1.lower(), w2.lower()
    if w1 == w2:
        return None
    wn_pos = {"NOUN": wn.NOUN, "VERB": wn.VERB, "ADJ": wn.ADJ, "ADV": wn.ADV}.get(pos_tag)
    s1 = wn.synsets(w1, pos=wn_pos) if wn_pos else wn.synsets(w1)
    s2 = wn.synsets(w2, pos=wn_pos) if wn_pos else wn.synsets(w2)
    if not s1 or not s2:
        return None
    if set(s1) & set(s2):
        return "synonym"
    if wn_pos in (wn.NOUN, wn.VERB):
        h1 = set(h for s in s1 for h in s.closure(lambda x: x.hypernyms(), depth=3))
        h2 = set(h for s in s2 for h in s.closure(lambda x: x.hypernyms(), depth=3))
        if set(s2) & h1:
            return "generalization"
        if set(s1) & h2:
            return "specification"
    for syn1 in s1[:3]:
        for syn2 in s2[:3]:
            if syn1.pos() == syn2.pos():
                sim = syn1.wup_similarity(syn2)
                if sim and sim >= 0.75:
                    return "synonym"
    return None

def check_semantic_nominalization(verb_or_adj_lemma, noun_lemma):
    if noun_lemma[:4] == verb_or_adj_lemma[:4] and noun_lemma.endswith(("tion", "ment", "ance", "ence", "ity", "ness", "sion", "al", "ing", "ure", "cy")):
        return True
    for s in wn.synsets(verb_or_adj_lemma):
        for l in s.lemmas():
            for rel_form in l.derivationally_related_forms():
                if rel_form.name().lower() == noun_lemma:
                    return True
    return False

def analyze_slide_transformations(matched_src_sents, slide_sents, full_src_lower, src_nums):
    if not matched_src_sents or not slide_sents:
        return {}

    lem_src = lemmatize_for_tfidf(matched_src_sents)
    lem_sld = lemmatize_for_tfidf(slide_sents)

    vec = TfidfVectorizer(ngram_range=(1, 2))
    try:
        tfidf = vec.fit_transform(lem_src + lem_sld)
        src_m = tfidf[:len(lem_src)]
        sld_m = tfidf[len(lem_src):]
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

        top_s_indices = np.argsort(sim_mat[i])[::-1][:2] if sim_mat.shape[1] > 0 else []
        best_sim = sim_mat[i][top_s_indices[0]] if len(top_s_indices) > 0 else 0.0

        sld_nums = set(re.findall(r"\b\d+(?:[\.,]\d+)?\b", s_sent)) - src_nums
        new_nouns = [t.text for t in s_alpha if t.pos_ in ("NOUN", "PROPN") and len(t.text) > 4 and t.lemma_.lower() not in full_src_lower]
        if best_sim < 0.06 and len(s_alpha) >= 5 and not any(re.search(c, s_sent, re.IGNORECASE) for c in GENRE_CLICHES):
            reason = f"новые цифры: {sld_nums}" if sld_nums else f"новые понятия: {', '.join(new_nouns[:3])}"
            halls.append(f"Неподтвержденный тезис ({reason}): «{s_sent}»")

        if best_sim < 0.08:
            continue

        o_sent_primary = matched_src_sents[top_s_indices[0]]
        combined_o_sent = " ".join([matched_src_sents[idx] for idx in top_s_indices if sim_mat[i][idx] >= 0.08])
        o_doc = nlp(combined_o_sent)
        o_alpha = [t for t in o_doc if t.is_alpha]

        o_lemmas = {t.lemma_.lower(): t for t in o_alpha if not t.is_stop and len(t.text) > 2}
        s_lemmas = {t.lemma_.lower(): t for t in s_alpha if not t.is_stop and len(t.text) > 2}

        for nk in set(s_lemmas.keys()) - set(o_lemmas.keys()):
            st_tok = s_lemmas[nk]
            for ok in set(o_lemmas.keys()) - set(s_lemmas.keys()):
                ot_tok = o_lemmas[ok]
                if ot_tok.pos_ in ("VERB", "ADJ") and st_tok.pos_ == "NOUN":
                    if check_semantic_nominalization(ok, nk):
                        noms.append(f"«{ot_tok.text}» ({ot_tok.pos_}) → «{st_tok.text}» (NOUN)")
                elif ot_tok.pos_ == st_tok.pos_ and ot_tok.pos_ in ("NOUN", "VERB", "ADJ", "ADV"):
                    rel = get_wordnet_rel(ok, nk, ot_tok.pos_)
                    if rel == "synonym":
                        syns.append(f"«{ot_tok.text}» → «{st_tok.text}» ({ot_tok.pos_})")
                    elif rel == "generalization":
                        gens.append(f"«{ot_tok.text}» → «{st_tok.text}» (родовое)")
                    elif rel == "specification":
                        specs.append(f"«{ot_tok.text}» → «{st_tok.text}» (видовое)")

        o_doc_prim = nlp(o_sent_primary)
        o_alpha_prim = [t for t in o_doc_prim if t.is_alpha]
        o_terms = [t.text for t in o_alpha_prim if t.pos_ in ("NOUN", "PROPN")]
        s_terms = [t.text for t in s_alpha if t.pos_ in ("NOUN", "PROPN")]
        o_d = round(len(o_terms) / max(len(o_alpha_prim), 1) * 100)
        s_d = round(len(s_terms) / max(len(s_alpha), 1) * 100)
        if abs(s_d - o_d) >= 10:
            lex_d.append(f"Плотность терминов: {o_d}% → {s_d}% ({', '.join(s_terms[:3])})")

        is_ellip = not any(t.pos_ in ("VERB", "AUX") for t in s_doc)
        if is_ellip:
            comps.append(f"[Эллипсис/Назывное]: «{o_sent_primary[:50]}...» → «{s_sent}»")
        elif len(o_alpha_prim) - len(s_alpha) >= 5:
            comps.append(f"[Сжатие -{len(o_alpha_prim)-len(s_alpha)} сл.]: «{o_sent_primary[:55]}...» → «{s_sent[:55]}...»")

        dropped_c = {t.text.lower() for t in o_alpha_prim if t.text.lower() in CONNECTORS} - {t.text.lower() for t in s_alpha if t.text.lower() in CONNECTORS}
        if dropped_c:
            conns.append(f"Опущен коннектор «{', '.join(dropped_c)}» в «{s_sent[:50]}...»")

        dropped_h = {t.text.lower() for t in o_alpha_prim if t.lemma_.lower() in HEDGING_WORDS} - {t.text.lower() for t in s_alpha if t.lemma_.lower() in HEDGING_WORDS}
        if dropped_h:
            dehedges.append(f"Удалена неуверенность «{', '.join(dropped_h)}»: «{o_sent_primary[:50]}...» → «{s_sent[:50]}...»")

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

    thin = Side(style="thin", color="808080")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for srv in df_slides["ИИ_сервис"].unique():
        sub_df = df_slides[df_slides["ИИ_сервис"] == srv].sort_values(by=["ID_презентации", "Номер_слайда"]).reset_index(drop=True)
        ws = wb.create_sheet(title=str(srv))

        col_idx = 1
        ordered_cols = []
        for group_title, color, cols in header_groups:
            fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
            ws.merge_cells(start_row=1, start_column=col_idx, end_row=1, end_column=col_idx + len(cols) - 1)
            top_cell = ws.cell(row=1, column=col_idx, value=group_title)
            top_cell.fill = fill
            top_cell.font = Font(name="Calibri", bold=True, size=11)
            top_cell.alignment = Alignment(horizontal="center", vertical="center")

            for c_name in cols:
                sub_cell = ws.cell(row=2, column=col_idx, value=c_name.replace("_", " "))
                sub_cell.fill = fill
                sub_cell.font = Font(name="Calibri", bold=True, size=10)
                sub_cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                sub_cell.border = border
                ws.cell(row=1, column=col_idx).border = border
                ordered_cols.append(c_name)
                col_idx += 1

        ws.row_dimensions[1].height = 26
        ws.row_dimensions[2].height = 38

        for r_idx, row in sub_df.iterrows():
            excel_row = r_idx + 3
            ws.row_dimensions[excel_row].height = 105
            for c_i, col_name in enumerate(ordered_cols, start=1):
                cell = ws.cell(row=excel_row, column=c_i)
                cell.border = border
                cell.font = Font(name="Calibri", size=9)
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                if col_name == "Скриншот_слайда":
                    img_path = os.path.join(IMG_DIR, f"{row['ID_презентации']}_{srv}_{row['Номер_слайда']}.png")
                    if os.path.exists(img_path):
                        xl_img = XLImage(img_path)
                        xl_img.width = 165
                        xl_img.height = 95
                        ws.add_image(xl_img, f"{get_column_letter(c_i)}{excel_row}")
                else:
                    cell.value = row.get(col_name, "")

        # Вертикальное объединение ячеек (ID, Метаданные, Сервис) для каждой презентации
        if not sub_df.empty:
            start_r = 3
            for i in range(1, len(sub_df) + 1):
                if i == len(sub_df) or sub_df.loc[i, "ID_презентации"] != sub_df.loc[i - 1, "ID_презентации"]:
                    end_r = i + 2
                    if end_r > start_r:
                        for merge_c in (1, 2, 3):
                            ws.merge_cells(start_row=start_r, start_column=merge_c, end_row=end_r, end_column=merge_c)
                            m_cell = ws.cell(row=start_r, column=merge_c)
                            m_cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                    start_r = end_r + 1

        for c_i, col_name in enumerate(ordered_cols, start=1):
            col_let = get_column_letter(c_i)
            if col_name == "Скриншот_слайда":
                ws.column_dimensions[col_let].width = 25
            elif col_name in ("ID_презентации", "ИИ_сервис", "Номер_слайда", "Доминанта"):
                ws.column_dimensions[col_let].width = 16
            else:
                ws.column_dimensions[col_let].width = 34

        ws.freeze_panes = "F3"

    ws_sum = wb.create_sheet(title="Сводная_статистика")
    for c_i, col_name in enumerate(df_summary.columns, start=1):
        c = ws_sum.cell(row=1, column=c_i, value=col_name.replace("_", " "))
        c.font = Font(bold=True)
        c.fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
        c.border = border
    for r_i, row in df_summary.iterrows():
        for c_i, col_name in enumerate(df_summary.columns, start=1):
            c = ws_sum.cell(row=r_i + 2, column=c_i, value=row[col_name])
            c.border = border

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

# --- КОМПАКТНЫЙ ЗАГОЛОВОК И КНОПКИ НАВИГАЦИИ ---
st.markdown('<div class="custom-title">🎓 Цифровой анализатор мультимодальных вторичных текстов</div>', unsafe_allow_html=True)

tab_names = ["🔬 Послайдовый разбор", "⚖️ Сравнение сервисов", "📈 Статистика и графики", "🗂️ Реестр корпуса"]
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

        lem_paras = lemmatize_for_tfidf(src_paragraphs)
        vec_para = TfidfVectorizer(ngram_range=(1, 2))
        para_matrix = vec_para.fit_transform(lem_paras)

        for idx in range(total_pages):
            prog.progress(int((idx + 1) / total_pages * 90), text=f"Анализ слайда {idx + 1} из {total_pages}...")
            page = doc_pdf[idx]
            slide_text = page.get_text("text").strip()
            all_pres_text.append(slide_text)

            pix = page.get_pixmap(dpi=95)
            pix.save(os.path.join(IMG_DIR, f"{art_id}_{service_name}_{idx + 1}.png"))

            lem_sld_txt = lemmatize_for_tfidf([slide_text])[0]
            s_vec = vec_para.transform([lem_sld_txt])
            sims = cosine_similarity(s_vec, para_matrix)[0]
            top_idx = np.argsort(sims)[::-1][:2]
            matched_src = "\n\n".join([f"[Абзац {i+1} | сходство {round(sims[i], 2)}]: {src_paragraphs[i]}" for i in top_idx])
            best_context = " ".join([src_paragraphs[i] for i in top_idx])

            matched_src_sents = [s.text.strip() for s in nlp(best_context).sents if len(s.text.strip()) > 12]
            slide_sents = [s.text.strip() for s in nlp(slide_text).sents if len(s.text.strip()) > 10]

            shifts = analyze_slide_transformations(matched_src_sents, slide_sents, source_text.lower(), src_nums)

            omitted = []
            if matched_src_sents and slide_sents:
                v_om = TfidfVectorizer(ngram_range=(1, 2))
                try:
                    l_ms = lemmatize_for_tfidf(matched_src_sents)
                    l_ss = lemmatize_for_tfidf(slide_sents)
                    m_om = v_om.fit_transform(l_ms + l_ss)
                    sim_om = cosine_similarity(m_om[:len(l_ms)], m_om[len(l_ms):])
                    for r_i, ms in enumerate(matched_src_sents):
                        if np.max(sim_om[r_i]) < 0.08:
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
            l_src_all = lemmatize_for_tfidf(src_sents)
            l_prs_all = lemmatize_for_tfidf(pres_sents)
            v_all = TfidfVectorizer(ngram_range=(1, 2))
            m_all = v_all.fit_transform(l_src_all + l_prs_all)
            sim_all = cosine_similarity(m_all[:len(l_src_all)], m_all[len(l_src_all):])
            completeness = round((np.sum(np.max(sim_all, axis=1) >= 0.08) / len(src_sents)) * 100, 1)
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
        st.rerun()

# --- ВКЛАДКИ ---
if active_tab == "🔬 Послайдовый разбор":
    if st.session_state.slides_corpus.empty:
        st.info("👈 Загрузите статью и PDF-презентацию в меню слева.")
    else:
        pairs = st.session_state.pres_summary.apply(lambda r: f"{r['ID_презентации']} — {r['ИИ_сервис']}", axis=1).tolist()
        def_idx = pairs.index(st.session_state.selected_pair_view) if st.session_state.selected_pair_view in pairs else len(pairs) - 1
        
        sel = st.selectbox("Выберите презентацию для просмотра:", pairs, index=def_idx, key="pres_selector_box")
        st.session_state.selected_pair_view = sel
        s_id, s_srv = sel.split(" — ")

        cur_sum = st.session_state.pres_summary[(st.session_state.pres_summary["ID_презентации"] == s_id) & (st.session_state.pres_summary["ИИ_сервис"] == s_srv)].iloc[0]
        cur_sld = st.session_state.slides_corpus[(st.session_state.slides_corpus["ID_презентации"] == s_id) & (st.session_state.slides_corpus["ИИ_сервис"] == s_srv)].sort_values("Номер_слайда")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Сжатие текста", f"{cur_sum['Сжатие_объема_%']}%")
        c2.metric("Сохранение смысла", f"{cur_sum['Сохранение_смысла_%']}%")
        c3.metric("Утрата Hedging", f"{cur_sum['Утрата_хеджирования_%']}%")
        c4.metric("Утрата коннекторов", f"{cur_sum['Утрата_коннекторов_%']}%")

        with st.container():
            for _, r in cur_sld.iterrows():
                s_num = int(r["Номер_слайда"])
                st.markdown(f"#### Слайд {s_num} (`{s_id}` — `{s_srv}`) | Доминанта: {r['Доминанта']}")
                col_i, col_t = st.columns([1, 3])
                with col_i:
                    img_p = os.path.join(IMG_DIR, f"{s_id}_{s_srv}_{s_num}.png")
                    if os.path.exists(img_p):
                        st.image(img_p, caption=f"Слайд {s_num} ({s_srv})", use_container_width=True)
                with col_t:
                    df_disp = pd.DataFrame(r.drop(labels=["Скриншот_слайда"])).rename(columns={r.name: "Выявленные трансформации"})
                    st.dataframe(df_disp, use_container_width=True)
                st.divider()

elif active_tab == "⚖️ Сравнение сервисов":
    if st.session_state.pres_summary.empty:
        st.info("Нет данных.")
    else:
        cnt = st.session_state.pres_summary.groupby("ID_презентации")["ИИ_сервис"].nunique()
        paired = cnt[cnt >= 2].index.tolist()
        if not paired:
            st.warning("Загрузите вторую презентацию с тем же ID статьи для сравнения.")
        else:
            c_art = st.selectbox("Статья:", paired, key="comp_art_select")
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

elif active_tab == "🗂️ Реестр корпуса":
    if st.session_state.pres_summary.empty:
        st.info("Реестр пуст.")
    else:
        col_r1, col_r2 = st.columns([3, 1.5])
        with col_r1:
            st.subheader(f"🗂️ Реестр сохраненных презентаций ({len(st.session_state.pres_summary)} шт.)")
        with col_r2:
            excel_bytes = build_styled_excel(st.session_state.slides_corpus, st.session_state.pres_summary)
            st.download_button(
                label="📥 Скачать весь корпус в Excel (.xlsx)",
                data=excel_bytes,
                file_name="Корпус_диплом_Мультимодальные_трансформации.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True
            )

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
                        st.session_state.jump_to_tab = "🔬 Послайдовый разбор"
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
