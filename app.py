import os
import uuid

import streamlit as st

from analyze import analyze
from manual_page import manual
from simulate_page import simulate
from simulator import Simulator
from translate import Translator

# Page setup
st.set_page_config(
    page_title="MSYFish",
    page_icon="🎣"
)

# User manual opens in its own tab, so show it and skip the session setup
if st.query_params.get("page") == "manual":
    manual()
    st.stop()

st.title("MSYFish Model")

# Set up session state
if "id" not in st.session_state:
    if "id" in st.query_params:
        st.session_state.id = st.query_params["id"]
    else:
        st.session_state.id = str(uuid.uuid4())
try:
    os.mkdir(f"simulations/{st.session_state.id}")
except FileExistsError:
    pass

if "running" not in st.session_state:
    st.session_state.running = False

if "language" not in st.session_state:
    st.session_state.language = "en"

if "names" not in st.session_state:
    st.session_state.names = "scientific"

if "mode" not in st.session_state:
    st.session_state.mode = "simulate"

if "valid_path" not in st.session_state:
    st.session_state.valid_path = True

if "firstSimPath" not in st.session_state:
    st.session_state.firstSimPath = ""

if "initd" not in st.session_state:
    st.session_state.initd = False

if "init" not in st.session_state:
    st.session_state.init = False
    
if "simulators" not in st.session_state:
    st.session_state.simulators = Simulator.load(st.session_state.id)

# Translator
translator = Translator(st.session_state.language)
t = translator.translate

with st.sidebar:
    # Language select
    languages = ["en", "es"]
    language = st.selectbox(
        label=t("sidebar", "language"),
        options=languages,
        index=languages.index(st.session_state.language),
        disabled=st.session_state.running
    )
    # If language changed, rerun page
    if st.session_state.language != language:
        st.session_state.language = language
        st.rerun()

    translator.set_lang(st.session_state.language)
    t = translator.translate

    # Species name select
    name_options = ["scientific", "common"]
    names = st.selectbox(
        label=t("sidebar", "species_names"),
        options=name_options,
        index=name_options.index(st.session_state.names),
        format_func=lambda x: t("sidebar", x),
        disabled=st.session_state.running
    )
    # If name type changed, rerun page
    if st.session_state.names != names:
        st.session_state.names = names
        st.rerun()

    # Mode select
    mode_options = ["simulate", "analyze"]
    mode = st.selectbox(
        label=t("sidebar", "sim_mode"),
        options=mode_options,
        index=mode_options.index(st.session_state.mode),
        format_func=lambda x: t("sidebar", x),
        disabled=st.session_state.running
    )
    # If mode changed, rerun page
    if st.session_state.mode != mode:
        st.session_state.mode = mode
        st.rerun()

    # Link to session
    st.write(
        t("sidebar", "session_link", link=f"{st.context.url}?id={st.session_state.id}")
    )

    # Link to user manual
    st.write(
        t("sidebar", "manual_link", link=f"{st.context.url}?page=manual&lang={st.session_state.language}")
    )

# Streamlit has no option to translate st.file_uploader's built-in text, so for
# non-English languages hide it with CSS and draw the translated text instead.
# Applies to every file uploader on the site. Selectors match Streamlit 1.67's
# markup (pinned in environment.yml) - recheck them when upgrading Streamlit.
if st.session_state.language != "en":
    uploader = '[data-testid="stFileUploaderDropzone"]'
    st.html(f"""<style>
        /* "Upload" button: hide the label text but keep the icon */
        {uploader} button [data-testid="stMarkdownContainer"] p {{ display: none; }}
        {uploader} button [data-testid="stMarkdownContainer"]::after {{
            content: "{t("uploader", "button")}";
        }}
        /* "200MB per file - XLS, ..." line under the button */
        {uploader} [data-testid="stFileUploaderDropzoneInstructions"] span {{ font-size: 0; }}
        {uploader} [data-testid="stFileUploaderDropzoneInstructions"] span::after {{
            content: "{t("uploader", "limit")}";
            font-size: 0.875rem;
        }}
        /* Overlay shown while a file is dragged over the uploader. Direct-child
           selectors only, so the uploaded-file chips (also a plain div) are untouched */
        {uploader} > div:not([data-testid]) > span {{ font-size: 0; }}
        {uploader} > div:not([data-testid]) > span::after {{
            content: "{t("uploader", "drag_drop")}";
            font-size: 1rem;
        }}
    </style>""")

match st.session_state.mode:
    case "simulate":
        simulate()
    case "analyze":
        analyze()
