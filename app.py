"""
app.py — web aplikacija Studentskog asistenta (Streamlit).

Pokretanje:  streamlit run app.py
(ako komanda nije pronađena:  python -m streamlit run app.py)

Ključna ideja Streamlita: svaki klik ponovo pokreće CIJELU skriptu od vrha.
Zato koristimo st.session_state (pamti razgovor) i @st.cache_resource (indeks se pravi jednom).
"""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

import rag

ROOT = Path(__file__).resolve().parent
MAX_QUESTION_CHARS = 500   # najduže dozvoljeno pitanje (zaštita od zloupotrebe)
MAX_QUESTIONS = 20         # najviše pitanja po razgovoru (kontrola troškova)

# ---------------------------------------------------------------- stranica
st.set_page_config(page_title="Studentska pomoć", page_icon="📚")
st.title("📚 Studentska pomoć")

with st.sidebar:
    st.header("Šta znam")
    st.write(
        "Pomažem oko CV-a, razgovora za posao, GitHub i LinkedIn profila, "
        "učenja programiranja i stipendija."
    )
    st.caption("Odgovaram samo iz svoje baze znanja. Izvori stoje ispod svakog odgovora.")
    if st.button("🔄 Novi razgovor"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------- klijent i indeks
load_dotenv(ROOT / ".env")
if not os.getenv("OPENAI_API_KEY"):
    st.error("Nedostaje OPENAI_API_KEY. Napravi datoteku .env pored app.py (kopija .env.example) i upiši ključ.")
    st.stop()


@st.cache_resource
def get_client():
    return OpenAI()


@st.cache_resource(show_spinner="Pripremam bazu znanja...")
def get_index():
    return rag.load_or_build_index(get_client(), ROOT / "data", ROOT / "index.npz")


client = get_client()
index = get_index()

REWRITE_INSTRUKCIJE = """Dobijaš historiju razgovora i posljednje pitanje korisnice.
Pretvori to posljednje pitanje u SAMOSTALNO pitanje, koje se razumije bez historije.
Vrati SAMO preformulisano pitanje, bez objašnjenja i bez navodnika.
Ako je pitanje već samostalno, vrati ga nepromijenjeno."""


def rewrite_question(history, question):
    razgovor = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    r = client.responses.create(
        model=rag.CHAT_MODEL,
        instructions=REWRITE_INSTRUKCIJE,
        input=f"RAZGOVOR:\n{razgovor}\n\nPOSLJEDNJE PITANJE: {question}",
    )
    return r.output_text.strip()

# ---------------------------------------------------------------- historija razgovora
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            st.caption("Izvori: " + ", ".join(m["sources"]))

# ---------------------------------------------------------------- novo pitanje
question = st.chat_input("Pitaj nešto...")

st.caption("Primjeri pitanja:")
c1, c2, c3 = st.columns(3)
if c1.button("Pisanje CV-a"):
    question = "Koliko dug treba biti CV?"
if c2.button("Intervju"):
    question = "Šta je STAR metoda?"
if c3.button("Stipendije"):
    question = "Kada se otvaraju prijave za stipendije?"

if question:
    broj_pitanja = sum(m["role"] == "user" for m in st.session_state.messages)
    if len(question) > MAX_QUESTION_CHARS:
        st.warning(f"Pitanje je predugo (najviše {MAX_QUESTION_CHARS} znakova).")
    elif broj_pitanja >= MAX_QUESTIONS:
        st.warning("Dostignut je limit pitanja u ovom razgovoru. Klikni „Novi razgovor“.")
    else:
        with st.chat_message("user"):
            st.markdown(question)

        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

        search_query = rewrite_question(history, question) if history else None
        with st.chat_message("assistant"):
            try:
                stream, sources = rag.answer(client, index, question, history=history,
                                             stream=True, search_query=search_query)
                odgovor = st.write_stream(stream)
            except Exception as e:
                st.error(f"Greška pri komunikaciji s modelom: {e}")
                st.stop()
            if sources:
                st.caption("Izvori: " + ", ".join(sources))

        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": odgovor, "sources": sources})
