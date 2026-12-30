import streamlit as st
import torch
import json
import html
import os
import pandas as pd
import base64
from pathlib import Path

from model import GPTLanguageModel, block_size


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="VerseAI | Poetry Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)
# --------------------------------------------------
# VERSEAI LOADING SCREEN
# --------------------------------------------------
# VERSEAI LOADING SCREEN (LIGHT THEME & VERITY)
# --------------------------------------------------

import time

if "loader_shown" not in st.session_state:
    st.session_state.loader_shown = True
    loading = st.empty()

    with loading:
        st.markdown("""<style>
.verse-loader {
    position: relative;
    height: 85vh;
    min-height: 460px;
    width: 100%;
    overflow: hidden;
    background:
        radial-gradient(circle at 15% 20%, rgba(22, 139, 104, 0.14), transparent 45%),
        radial-gradient(circle at 85% 25%, rgba(23, 109, 176, 0.12), transparent 45%),
        radial-gradient(circle at 50% 90%, rgba(197, 163, 109, 0.16), transparent 45%),
        linear-gradient(135deg, #fffdf9, #f3faf6, #eef4ff);
    border-radius: 24px;
    border: 1px solid rgba(22, 139, 104, 0.18);
    box-shadow: 0 24px 60px rgba(20, 75, 58, 0.10), inset 0 0 80px rgba(255, 255, 255, 0.85);
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    font-family: Georgia, "Times New Roman", serif;
    padding: 30px;
    box-sizing: border-box;
    animation: sceneFadeOut 0.7s ease 4.3s forwards;
}

/* Soft drifting pastel aurora orbs */
.verse-orb {
    position: absolute;
    border-radius: 50%;
    filter: blur(70px);
    opacity: 0.45;
    pointer-events: none;
}
.orb-1 {
    width: 340px;
    height: 340px;
    background: #a8e0c9;
    top: -90px;
    left: -80px;
    animation: orbDrift1 8s ease-in-out infinite alternate;
}
.orb-2 {
    width: 320px;
    height: 320px;
    background: #f0d7a8;
    bottom: -100px;
    right: -70px;
    animation: orbDrift2 9s ease-in-out infinite alternate;
}
.orb-3 {
    width: 260px;
    height: 260px;
    background: #b9d7f5;
    top: 28%;
    right: 12%;
    opacity: 0.4;
    animation: orbDrift1 11s ease-in-out infinite alternate-reverse;
}

/* Floating golden petals / sparkles */
.verse-spark {
    position: absolute;
    width: 5px;
    height: 5px;
    background: #c5a36d;
    border-radius: 50%;
    box-shadow: 0 0 10px 2px rgba(197, 163, 109, 0.45);
    opacity: 0;
    pointer-events: none;
    animation: sparkFloat 5.8s ease-in-out infinite;
}
.s1 { left: 15%; bottom: 12%; animation-delay: 0.2s; }
.s2 { left: 30%; bottom: 8%;  animation-delay: 1.0s; }
.s3 { left: 48%; bottom: 18%; animation-delay: 1.9s; }
.s4 { left: 65%; bottom: 10%; animation-delay: 0.6s; }
.s5 { left: 80%; bottom: 16%; animation-delay: 1.5s; }
.s6 { left: 88%; bottom: 6%;  animation-delay: 2.3s; }

/* Foreground content */
.verse-content {
    position: relative;
    z-index: 2;
    display: flex;
    flex-direction: column;
    align-items: center;
}
.verse-badge {
    font-family: "Segoe UI", system-ui, sans-serif;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 3px;
    text-indent: 3px;
    color: #166b52;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid rgba(22, 139, 104, 0.22);
    padding: 6px 16px;
    border-radius: 999px;
    margin-bottom: 18px;
    box-shadow: 0 4px 14px rgba(22, 139, 104, 0.08);
    opacity: 0;
    animation: fadeUp 0.9s ease-out 0.1s forwards;
}
.verse-symbol {
    font-size: 56px;
    color: #c5a36d;
    text-shadow: 0 4px 20px rgba(197, 163, 109, 0.35);
    opacity: 0;
    animation: symbolRise 1s ease-out forwards, symbolPulse 2.4s ease-in-out infinite alternate 1s;
}
.verse-heading {
    font-size: clamp(40px, 6vw, 62px);
    letter-spacing: 11px;
    text-indent: 11px;
    margin: 8px 0 6px 0;
    background: linear-gradient(120deg, #105c43 10%, #168b68 45%, #b58d4f 75%, #105c43 100%);
    background-size: 220% auto;
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    opacity: 0;
    animation: fadeUp 1.1s cubic-bezier(0.22, 1, 0.36, 1) 0.3s forwards, shimmerText 4.5s linear infinite;
}
.verse-caption {
    color: #5b786e;
    letter-spacing: 4.5px;
    text-indent: 4.5px;
    font-size: 11px;
    font-family: "Segoe UI", system-ui, sans-serif;
    margin-bottom: 30px;
    opacity: 0;
    animation: fadeUp 1s ease-out 0.65s forwards;
}
.verse-quote {
    color: #2f5247;
    font-size: clamp(16px, 2vw, 20px);
    font-style: italic;
    line-height: 2;
    max-width: 560px;
}
.verse-line {
    display: block;
    opacity: 0;
}
.l1 { animation: fadeUp 1s ease-out 1.05s forwards; }
.l2 { animation: fadeUp 1s ease-out 1.65s forwards; }
.l3 { animation: fadeUp 1s ease-out 2.3s forwards; color: #9c7438; font-weight: 600; margin-top: 10px; }

/* Progress bar */
.verse-progress-track {
    width: 230px;
    height: 3px;
    background: rgba(22, 139, 104, 0.14);
    border-radius: 6px;
    margin-top: 38px;
    overflow: hidden;
    opacity: 0;
    animation: fadeUp 0.6s ease-out 0.85s forwards;
}
.verse-progress-fill {
    width: 0%;
    height: 100%;
    background: linear-gradient(90deg, #168b68, #c5a36d, #176db0);
    box-shadow: 0 0 10px rgba(22, 139, 104, 0.4);
    animation: barFill 3.8s cubic-bezier(0.4, 0, 0.2, 1) 0.5s forwards;
}

@keyframes orbDrift1 {
    from { transform: translate(0, 0) scale(1); }
    to { transform: translate(45px, 35px) scale(1.12); }
}
@keyframes orbDrift2 {
    from { transform: translate(0, 0) scale(1.05); }
    to { transform: translate(-40px, -30px) scale(0.95); }
}
@keyframes sparkFloat {
    0% { transform: translateY(0) scale(0.6); opacity: 0; }
    25% { opacity: 0.75; }
    85% { opacity: 0.25; }
    100% { transform: translateY(-270px) scale(1.15); opacity: 0; }
}
@keyframes symbolRise {
    from { opacity: 0; transform: scale(0.6) rotate(-18deg); }
    to { opacity: 1; transform: scale(1) rotate(0deg); }
}
@keyframes symbolPulse {
    from { transform: scale(0.93); opacity: 0.8; }
    to { transform: scale(1.07); opacity: 1; }
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(15px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes shimmerText {
    0% { background-position: 0% center; }
    100% { background-position: 220% center; }
}
@keyframes barFill {
    from { width: 0%; }
    to { width: 100%; }
}
@keyframes sceneFadeOut {
    from { opacity: 1; transform: scale(1); }
    to { opacity: 0; transform: scale(1.015); }
}
</style>
<div class="verse-loader">
<div class="verse-orb orb-1"></div>
<div class="verse-orb orb-2"></div>
<div class="verse-orb orb-3"></div>
<span class="verse-spark s1"></span>
<span class="verse-spark s2"></span>
<span class="verse-spark s3"></span>
<span class="verse-spark s4"></span>
<span class="verse-spark s5"></span>
<span class="verse-spark s6"></span>
<div class="verse-content">
<div class="verse-badge">✦ VERITY</div>
<div class="verse-symbol">✧</div>
<div class="verse-heading">VerseAI</div>
<div class="verse-caption">WHERE THOUGHTS BECOME POETRY</div>
<div class="verse-quote">
<span class="verse-line l1">Every soul carries a thousand untold stories...</span>
<span class="verse-line l2">Every silence hides a thousand verses...</span>
<span class="verse-line l3">And now, let yours come alive.</span>
</div>
<div class="verse-progress-track">
<div class="verse-progress-fill"></div>
</div>
</div>
</div>""", unsafe_allow_html=True)

        time.sleep(5.0)

    loading.empty()
# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(31, 130, 91, 0.18), transparent 35%),
        radial-gradient(ellipse at 90% 10%, rgba(42, 115, 190, 0.16), transparent 35%),
        linear-gradient(135deg, #f5fbf7, #eef5ff);
    color: #173b32;
}

/* Remove default header */

header[data-testid="stHeader"] {
    background: transparent;
}
.hero-banner {
    width: 100%;
    max-height: 320px;
    object-fit: cover;
    border-radius: 18px;
    margin-top: 20px;
    margin-bottom: 15px;
    display: block;
}

/* Main content width */

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Typography */

h1, h2, h3 {
    color: #164b3c !important;
    font-weight: 750 !important;
}

p, label {
    color: #365b52;
}

/* Hero section */

.hero {
    padding: 35px;
    border-radius: 25px;
    background: linear-gradient(120deg, #105c43, #168b68, #176db0);
    color: white;
    box-shadow: 0 15px 40px rgba(19, 92, 72, 0.18);
    margin-bottom: 25px;
    position: relative;
    overflow: hidden;
}

.hero:after {
    content: "";
    position: absolute;
    width: 240px;
    height: 240px;
    right: -60px;
    top: -100px;
    border-radius: 50%;
    background: rgba(255,255,255,0.12);
    animation: float 7s ease-in-out infinite;
}

.hero h1 {
    color: white !important;
    font-size: 48px;
    margin-bottom: 5px;
}

.hero p {
    color: #e6fff4;
    font-size: 17px;
}

.hero-tag {
    display: inline-block;
    padding: 6px 13px;
    border-radius: 20px;
    background: rgba(255,255,255,0.17);
    color: white;
    font-size: 12px;
    letter-spacing: 1px;
    margin-bottom: 12px;
}

/* Animation */

@keyframes float {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(25px); }
}

/* Cards */

.info-card {
    background: rgba(255,255,255,0.78);
    border: 1px solid rgba(28, 115, 82, 0.13);
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 8px 25px rgba(30, 80, 65, 0.06);
    transition: 0.3s ease;
    height: 100%;
}

.info-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 30px rgba(30, 80, 65, 0.12);
}

.info-label {
    color: #66857b;
    font-size: 13px;
}

.info-value {
    color: #145c46;
    font-size: 23px;
    font-weight: 750;
    margin-top: 5px;
}

/* Prompt area */

.stTextArea textarea {
    background: rgba(255,255,255,0.9) !important;
    color: #173b32 !important;
    border: 1px solid #c9e3d6 !important;
    border-radius: 14px !important;
    font-size: 16px !important;
}

/* Sliders */

.stSlider [data-baseweb="slider"] div {
    background-color: #168b68;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(100deg, #11744f, #168b68, #176db0);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: 700;
    transition: all 0.25s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(22, 139, 104, 0.25);
    color: white;
}

/* Download button */

.stDownloadButton > button {
    background: #e1f3e9;
    color: #126044;
    border: 1px solid #b9dfca;
    border-radius: 12px;
    font-weight: 650;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: rgba(255,255,255,0.65);
    padding: 8px;
    border-radius: 14px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    color: #41675b;
    font-weight: 650;
}

.stTabs [aria-selected="true"] {
    background: #d9f0e3 !important;
    color: #126044 !important;
}

/* Generated poem */

.poem-card {
    background: linear-gradient(145deg, #ffffff, #f0f9f4);
    border: 1px solid #cde8d9;
    border-left: 5px solid #168b68;
    border-radius: 18px;
    padding: 28px;
    color: #24483d;
    font-family: Georgia, serif;
    font-size: 17px;
    line-height: 1.9;
    white-space: pre-wrap;
    box-shadow: 0 10px 30px rgba(30, 80, 65, 0.07);
}

/* Small footer */

.footer {
    text-align: center;
    color: #78958a;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DEVICE CONFIGURATION
# --------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------
# LOAD VOCABULARY
# --------------------------------------------------

with open("models/vocab.json", "r", encoding="utf-8") as f:
    chars = json.load(f)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

vocab_size = len(chars)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    model = GPTLanguageModel(vocab_size)

    model.load_state_dict(
        torch.load(
            "models/poetry_gpt.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.to(device)
    model.eval()

    return model


model = load_model()


# --------------------------------------------------
# ENCODER AND DECODER
# --------------------------------------------------

def encode(text):
    return [stoi[ch] for ch in text if ch in stoi]


def decode(tokens):
    return "".join([itos[i] for i in tokens])


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "generated_poem" not in st.session_state:
    st.session_state.generated_poem = ""

if "history" not in st.session_state:
    st.session_state.history = []


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

# LOAD HERO IMAGE

# LOAD HERO IMAGE

# HERO IMAGE

st.image(
    "models/Gemini_Generated_Image_b2273df857f617f9.png",
    use_container_width=True
)


# HERO SECTION




# --------------------------------------------------
# MODEL STATUS CARDS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">MODEL</div>
        <div class="info-value">GPT Transformer</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="info-card">
        <div class="info-label">PROCESSING DEVICE</div>
        <div class="info-value">{device.upper()}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="info-card">
        <div class="info-label">VOCABULARY SIZE</div>
        <div class="info-value">{vocab_size} Characters</div>
    </div>
    """, unsafe_allow_html=True)


st.write("")


# --------------------------------------------------
# TABS
# --------------------------------------------------

studio_tab, settings_tab = st.tabs([
    "✦ Poetry Studio",
    "⚙ Settings"
])


# ==================================================
# POETRY STUDIO
# ==================================================

with studio_tab:

    st.subheader("Create something beautiful")

    st.write(
        "Give your imagination a starting point. "
        "VerseAI will continue your thought through poetry."
    )

    prompt = st.text_area(
        "Your inspiration",
        placeholder="The wolf stood beneath the silver moon...",
        height=130,
        key="poetry_prompt"
    )

    # SETTINGS SUMMARY

    st.markdown("#### Generation settings")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">POEM LENGTH</div>
            <div class="info-value">
                {st.session_state.get('length', 200)}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">TEMPERATURE</div>
            <div class="info-value">
                {st.session_state.get('temperature', 0.8)}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">TOP-K</div>
            <div class="info-value">
                {st.session_state.get('top_k', 20)}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # GENERATE BUTTON

    if st.button("✦ Generate Poetry", use_container_width=True):

        if not prompt.strip():

            st.warning("Please enter a poetry prompt.")

        else:

            unknown_chars = [ch for ch in prompt if ch not in stoi]

            if unknown_chars:

                st.warning(
                    "Some characters in your prompt are not in the "
                    "model vocabulary. Please remove them and try again."
                )

            else:

                input_tokens = encode(prompt)

                input_tensor = torch.tensor(
                    [input_tokens],
                    dtype=torch.long,
                    device=device
                )

                with st.spinner("Composing your poetry..."):

                    with torch.inference_mode():

                        output = model.generate(
                            input_tensor,
                            max_new_tokens=st.session_state.get(
                                "length", 200
                            ),
                            temperature=st.session_state.get(
                                "temperature", 0.8
                            ),
                            top_k=st.session_state.get(
                                "top_k", 20
                            )
                        )

                    generated_poem = decode(output[0].tolist())

                    st.session_state.generated_poem = generated_poem

                    st.session_state.history.insert(
                        0,
                        generated_poem
                    )

    # DISPLAY GENERATED POEM

    if st.session_state.generated_poem:

        st.divider()

        st.subheader("Your creation")

        safe_poem = html.escape(
            st.session_state.generated_poem
        )

        st.markdown(
            f'<div class="poem-card">{safe_poem}</div>',
            unsafe_allow_html=True
        )

        st.write("")

        st.download_button(
            "↓ Download your poem",
            data=st.session_state.generated_poem,
            file_name="VerseAI_Poem.txt",
            mime="text/plain",
            use_container_width=True
        )

    # GENERATION HISTORY

    if st.session_state.history:

        st.divider()

        with st.expander("Your poetry history"):

            for i, poem in enumerate(st.session_state.history):

                st.markdown(f"**Poem {i + 1}**")

                st.text(poem[:500])

                st.divider()


# ==================================================
# SETTINGS TAB
# ==================================================

with settings_tab:

    st.subheader("Generation settings")

    st.write(
        "Adjust how VerseAI creates your poetry. "
        "These settings affect generation, not model training."
    )

    st.markdown("#### Creativity")

    st.slider(
        "Temperature",
        min_value=0.2,
        max_value=1.5,
        value=0.8,
        step=0.01,
        key="temperature",
        help="Higher values produce more varied and unpredictable text."
    )

    st.markdown("#### Sampling")

    st.slider(
        "Top-K",
        min_value=1,
        max_value=50,
        value=20,
        step=1,
        key="top_k",
        help="Limits the next-character selection to the top K candidates."
    )

    st.markdown("#### Output length")

    st.slider(
        "Maximum new characters",
        min_value=50,
        max_value=500,
        value=200,
        step=10,
        key="length"
    )

    st.divider()

    # SYSTEM INFORMATION

    st.subheader("System information")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Computing device**")

        if torch.cuda.is_available():

            st.success("CUDA GPU detected")

            st.write(torch.cuda.get_device_name(0))

        else:

            st.info("Running on CPU")

    with col2:

        st.markdown("**Model architecture**")

        st.write("Decoder-only Transformer")

        st.write(f"Context window: {block_size} characters")

        st.write(f"Vocabulary: {vocab_size} characters")

    st.divider()

    # TRAINING GRAPH

    st.subheader("Training performance")

    history_path = "models/loss_history.json"

    if os.path.exists(history_path):

        with open(history_path, "r") as f:
            loss_data = json.load(f)

        loss_df = pd.DataFrame({
            "Training Loss": loss_data["train_loss"],
            "Validation Loss": loss_data["val_loss"]
        }, index=loss_data["steps"])

        st.line_chart(loss_df)

        st.caption(
            "Training and validation loss recorded during model training."
        )

    else:

        st.info("Training history is not available.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    VERSEAI · POWERED BY YOUR OWN GPT TRANSFORMER
    <br><br>
    Made for imagination, powered by intelligence.
</div>
""", unsafe_allow_html=True)