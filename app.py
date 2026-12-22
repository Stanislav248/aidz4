"""Чат-перекладач із пам'яттю виправлень.  Запуск:  streamlit run app.py"""
import json
import re
from pathlib import Path

import streamlit as st
from langdetect import DetectorFactory, LangDetectException, detect_langs
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DetectorFactory.seed = 0
MEMORY_FILE = Path(__file__).with_name("memory.json")
TRIGGER = "ця відповідь неправильна"
T5 = "google-t5/t5-small"
LANGS = {"uk": "Українська", "en": "Англійська", "de": "Німецька",
         "fr": "Французька", "ro": "Румунська"}
T5_NAMES = {"de": "German", "fr": "French", "ro": "Romanian"}
OPUS = {(s, t): f"Helsinki-NLP/opus-mt-{s}-{t}"
        for s, t in [("uk", "en"), ("en", "uk"), ("de", "en"), ("fr", "en")]}
# Ручний вибір: назва моделі -> (мова тексту, доступні мови перекладу)
MODELS = {T5: ("en", ["de", "fr", "ro"])}
MODELS.update({name: (s, [t]) for (s, t), name in OPUS.items()})


# ---------- пам'ять (context) ----------
def load_memory():
    try:
        return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_memory(data):
    MEMORY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                           encoding="utf-8")


def normalize(text):
    return " ".join(text.lower().split()).rstrip(".!?… ")


def memory_key(text, src, tgt):
    return f"{src}>{tgt}|{normalize(text)}"


# ---------- мова та моделі ----------
def detect_language(text):
    if re.search(r"[а-яіїєґ]", text, re.I):
        return "uk"
    if re.search(r"[äöüß]", text, re.I):
        return "de"
    if len(text.split()) < 4:  # на коротких фразах автовизначення часто помиляється
        return "en"
    try:
        for guess in detect_langs(text):
            if guess.lang in ("en", "de", "fr"):
                return guess.lang
    except LangDetectException:
        pass
    return "en"


def route(src, tgt):
    """Список кроків (модель, з мови, на мову) для автоматичного режиму."""
    if src == "en" and tgt in T5_NAMES:
        return [(T5, src, tgt)]
    if (src, tgt) in OPUS:
        return [(OPUS[src, tgt], src, tgt)]
    return route(src, "en") + route("en", tgt)  # переклад через англійську


@st.cache_resource(show_spinner="Завантажую модель (перший раз це довше)…")
def load_model(name):
    return AutoTokenizer.from_pretrained(name), AutoModelForSeq2SeqLM.from_pretrained(name)


def run_model(name, text, tgt):
    tokenizer, model = load_model(name)
    if name == T5:
        text = f"translate English to {T5_NAMES[tgt]}: {text}"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    output = model.generate(**inputs, max_new_tokens=256, num_beams=4)
    return tokenizer.decode(output[0], skip_special_tokens=True)


# ---------- логіка чату ----------
def answer(text, cfg):
    state = st.session_state
    memory = load_memory()

    if state.waiting:  # чекаємо на правильну відповідь
        if normalize(text) == "скасувати":
            state.waiting = None
            return "Добре, нічого не змінюю.", ""
        if normalize(text) == TRIGGER:
            return "Напишіть правильний переклад або «скасувати».", ""
        memory[memory_key(*state.waiting)] = text
        save_memory(memory)
        state.waiting = None
        return "Запам’ятав. Наступного разу відповім саме так.", ""

    if normalize(text) == TRIGGER:
        if not state.last:
            return "Спочатку надішліть текст для перекладу.", ""
        state.waiting = state.last
        return (f"Напишіть правильний переклад для «{state.last[0]}» "
                "(або «скасувати»)."), ""

    if cfg["auto"]:
        src = cfg["src"] or detect_language(text)
        tgt = cfg["tgt"]
        if src == tgt:  # українською на українську -> перекладаємо на англійську
            tgt = "en" if src != "en" else "uk"
        steps = route(src, tgt)
    else:
        src, tgt = MODELS[cfg["model"]][0], cfg["tgt"]
        if (detect_language(text) == "uk") != (src == "uk"):
            return f"Ця модель очікує текст мовою: {LANGS[src].lower()}.", ""
        steps = [(cfg["model"], src, tgt)]

    state.last = (text, src, tgt)
    direction = f"{LANGS[src]} → {LANGS[tgt]}"
    key = memory_key(text, src, tgt)
    if key in memory:
        return memory[key], f"{direction}, з пам’яті (ваше виправлення)"

    result = text
    for name, _, step_tgt in steps:
        result = run_model(name, result, step_tgt)
    return result, f"{direction}, модель: {', '.join(s[0] for s in steps)}"


# ---------- дизайн ----------
st.set_page_config(page_title="Перекладач", page_icon="💬")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@600&display=swap');
.hero {background:#173f5f; border-bottom:6px solid #ffd23f; border-radius:14px;
       padding:22px 26px; margin-bottom:18px;}
.hero h1 {font-family:'Unbounded',sans-serif; color:#fff; font-size:1.7rem; margin:0; padding:0;}
.hero p {color:#d7e8f5; margin:6px 0 0;}
</style>
<div class="hero"><h1>Перекладач</h1>
<p>Напишіть текст і отримайте переклад. Помилку можна виправити, і я її запам’ятаю.</p></div>
""", unsafe_allow_html=True)

for name, value in {"chat": None, "messages": [], "last": None, "waiting": None}.items():
    st.session_state.setdefault(name, value)

with st.sidebar:
    st.header("Новий чат")
    mode = st.radio("Вибір моделі", ["Автоматично", "Вручну"])
    if mode == "Автоматично":
        src = st.selectbox("Мова тексту", [None, "uk", "en", "de", "fr"],
                           format_func=lambda c: LANGS.get(c, "Визначити автоматично"))
        tgt = st.selectbox("Перекласти на", list(LANGS), format_func=LANGS.get)
        config = {"auto": True, "src": src, "tgt": tgt}
    else:
        model_name = st.selectbox("Модель", list(MODELS))
        tgt = st.selectbox("Перекласти на", MODELS[model_name][1], format_func=LANGS.get)
        config = {"auto": False, "model": model_name, "tgt": tgt}

    if st.button("Відкрити новий чат", type="primary"):
        st.session_state.update(chat=config, messages=[], last=None, waiting=None)

    with st.expander(f"Пам’ять виправлень: {len(load_memory())}"):
        st.json(load_memory())
        if st.button("Очистити пам’ять"):
            save_memory({})
            st.rerun()

if not st.session_state.chat:
    st.info("Оберіть налаштування зліва та натисніть «Відкрити новий чат».")
    st.stop()


def show(message):
    with st.chat_message(message["role"]):
        st.text(message["text"])
        if message.get("note"):
            st.caption(message["note"])


for message in st.session_state.messages:
    show(message)

hint = "Правильний переклад…" if st.session_state.waiting else "Текст для перекладу…"
if prompt := st.chat_input(hint):
    user_message = {"role": "user", "text": prompt}
    st.session_state.messages.append(user_message)
    show(user_message)
    try:
        reply, note = answer(prompt, st.session_state.chat)
    except Exception as error:
        reply, note = f"Не вдалося перекласти: {error}", ""
    st.session_state.messages.append({"role": "assistant", "text": reply, "note": note})
    st.rerun()
