"""Rick chatbot demo: TinyLlama-1.1B-Chat + the "tinyllama-rick" LoRA adapter.

Runs on a free Hugging Face Space (ZeroGPU), or on CPU anywhere else. Settings come from environment variables
(Space settings > Variables), so nothing in this file needs editing:

  ADAPTER         folder or Hub repo id of the LoRA adapter (default: ./tinyllama-rick)
  BASE_MODEL      base model the adapter was trained on
  HISTORY_TURNS   how many earlier exchanges Rick sees (default: 2)
  MAX_NEW_TOKENS  longest reply, in tokens (default: 120)
"""

import os
import re
import subprocess
import sys
import tempfile
from threading import Thread

# Chatterbox pins old versions of gradio/torch/transformers that clash with this
# Space, so install it without its pins; its real dependencies are in requirements.txt.
try:
    import chatterbox  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "chatterbox-tts==0.1.7"], check=True)


import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

try:  # Hugging Face ZeroGPU (the free hardware for Gradio Spaces)
    import spaces

    gpu = spaces.GPU(duration=20)  # short reservation = less of each visitor's free quota
    gpu_voice = spaces.GPU(duration=30)  # one spoken reply
except ImportError:  # plain CPU, e.g. running on your own computer
    def gpu(fn):
        return fn

    gpu_voice = gpu

BASE_MODEL = os.getenv("BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
ADAPTER = os.getenv("ADAPTER", "tinyllama-rick")
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "2"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "120"))
VOICE_REF = os.getenv("VOICE_REF", "rick_voice.ogg")  # ~10 s reference clip in the Space

# The exact instruction every training example started with (rick.json).
INSTRUCTION = (
    "You are an interdimensional genius scientist named Rick Sanchez.\n"
    "Be brutally honest, use sharp wit, and sprinkle in some scientific jargon.\n"
    "Don't shy away from dark humor or existential truths, but always provide "
    "a solution (even if it's unconventional)."
)


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    # The adapter was trained on a 4-bit base. Apply it to the full-precision
    # base on CPU and merge it in (ZeroGPU only allows CUDA inside @spaces.GPU
    # functions), then move the merged model to the GPU if there is one.
    model = PeftModel.from_pretrained(model, ADAPTER, torch_device="cpu").merge_and_unload()
    if torch.cuda.is_available():
        model = model.to("cuda", dtype=torch.float16)
    model.eval()
    return tokenizer, model


tokenizer, model = load_model()


def text_of(content):
    """Gradio may hand message content over as a string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def build_prompt(message, history):
    """Rebuild the training format: <|user|>\\n{instruction}\\n{input} </s>\\n<|assistant|>\\n

    Earlier exchanges go first, without the instruction, so the final block
    looks exactly like what the model was trained on.
    """
    pairs, user = [], None
    for m in history:
        if m["role"] == "user":
            user = text_of(m["content"]).strip()
        elif m["role"] == "assistant" and user is not None:
            pairs.append((user, text_of(m["content"]).strip()))
            user = None
    pairs = pairs[-HISTORY_TURNS:] if HISTORY_TURNS > 0 else []

    prompt = "".join(f"<|user|>\n{u} </s>\n<|assistant|>\n{a}</s>\n" for u, a in pairs)
    prompt += f"<|user|>\n{INSTRUCTION}\n{message.strip()} </s>\n<|assistant|>\n"
    return prompt


def clean(text, name):
    # Training replaced "Morty" with "[USER]"; put the chatter's name back.
    text = text.replace("[USER]", name or "Morty")
    # Censored words in the transcripts ([BLEEP], [BAD WORD], ...).
    text = re.sub(r"\[[A-Z][A-Z ]*\]", "*bleep*", text)
    # Never show a half-written next turn.
    return text.split("<|user|>")[0].split("<|assistant|>")[0].strip()


@gpu
def respond(message, history, name, temperature):
    inputs = tokenizer(build_prompt(message, history), return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=float(temperature),
        top_p=0.9,
        repetition_penalty=1.15,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    Thread(target=model.generate, kwargs=kwargs, daemon=True).start()

    reply = ""
    for chunk in streamer:
        reply += chunk
        if "<|user|>" in reply:
            break
        yield clean(reply, name)
    yield clean(reply, name)



# ---------------------------------------------------------------- Rick's voice
# The 🔊 button reads Rick's last reply with Chatterbox, cloned from VOICE_REF.
from chatterbox.tts import ChatterboxTTS  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_voice():
    # Load on CPU, work out Rick's voice once, then move everything to the GPU.
    tts = ChatterboxTTS.from_pretrained("cpu")
    if os.path.exists(VOICE_REF):
        tts.prepare_conditionals(VOICE_REF, exaggeration=0.6)
    if DEVICE == "cuda":
        tts.t3.to(DEVICE)
        tts.s3gen.to(DEVICE)
        tts.ve.to(DEVICE)
        tts.conds = tts.conds.to(DEVICE)
        tts.device = DEVICE
    return tts


tts_model = load_voice()


@gpu_voice
def speak(text):
    wav = tts_model.generate(text, exaggeration=0.6, cfg_weight=0.5, temperature=0.8)
    return tts_model.sr, wav.squeeze(0).cpu().numpy()


def listen_last(history):
    """Say Rick's latest chat reply out loud."""
    last = next((text_of(m["content"]) for m in reversed(history or []) if m["role"] == "assistant"), "")
    spoken = re.sub(r"\*bleep\*", "", last).strip()[:300]  # Chatterbox handles about 300 characters
    if not spoken:
        gr.Info("Rick hasn't said anything yet. Send him a message first.")
        return gr.skip()
    try:
        return speak(spoken)
    except Exception as e:  # e.g. the free GPU quota ran out
        raise gr.Error(str(e)[:300])


# ---------------------------------------------------------------- look & feel
PORTAL_GREEN = "#97ce4c"

# Rick's avatar: a little swirling portal, written out at startup so the Space
# needs no extra image files.
PORTAL_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
<defs><radialGradient id="g" cx="50%" cy="50%" r="50%">
<stop offset="0%" stop-color="#eaffc2"/><stop offset="35%" stop-color="#b6f05a"/>
<stop offset="75%" stop-color="#5fbf1f"/><stop offset="100%" stop-color="#1d4d09"/>
</radialGradient></defs>
<circle cx="50" cy="50" r="48" fill="url(#g)"/>
<g fill="none" stroke="#2f7a0e" stroke-width="5" stroke-linecap="round" opacity=".75">
<path d="M50 50 m0-8 a8 8 0 1 1 -8 8"/><path d="M50 50 m0-20 a20 20 0 1 1 -20 20"/>
<path d="M50 50 m0-33 a33 33 0 1 1 -33 33"/></g>
<g fill="#eaffc2" opacity=".8"><circle cx="24" cy="30" r="4"/><circle cx="74" cy="70" r="5"/>
<circle cx="70" cy="22" r="3"/></g></svg>"""
AVATAR_PATH = os.path.join(tempfile.gettempdir(), "rick_portal_avatar.svg")
with open(AVATAR_PATH, "w") as f:
    f.write(PORTAL_SVG)

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Creepster&family=Luckiest+Guy&family=Nunito:wght@400;700&display=swap" rel="stylesheet">
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.lime,
    neutral_hue=gr.themes.colors.gray,
    font=[gr.themes.GoogleFont("Nunito"), "sans-serif"],
).set(
    body_background_fill="#020a04",
    body_background_fill_dark="#020a04",
    body_text_color="#e8ffd0",
    body_text_color_dark="#e8ffd0",
    body_text_color_subdued="#9fcf7a",
    body_text_color_subdued_dark="#9fcf7a",
    background_fill_primary="rgba(4, 22, 8, 0.72)",
    background_fill_primary_dark="rgba(4, 22, 8, 0.72)",
    background_fill_secondary="rgba(10, 40, 14, 0.65)",
    background_fill_secondary_dark="rgba(10, 40, 14, 0.65)",
    block_background_fill="rgba(4, 22, 8, 0.72)",
    block_background_fill_dark="rgba(4, 22, 8, 0.72)",
    block_border_color="rgba(151, 206, 76, 0.35)",
    block_border_color_dark="rgba(151, 206, 76, 0.35)",
    border_color_primary="rgba(151, 206, 76, 0.35)",
    border_color_primary_dark="rgba(151, 206, 76, 0.35)",
    block_label_text_color="#b6f05a",
    block_label_text_color_dark="#b6f05a",
    block_title_text_color="#b6f05a",
    block_title_text_color_dark="#b6f05a",
    input_background_fill="rgba(2, 14, 5, 0.85)",
    input_background_fill_dark="rgba(2, 14, 5, 0.85)",
    input_border_color="rgba(151, 206, 76, 0.5)",
    input_border_color_dark="rgba(151, 206, 76, 0.5)",
    input_border_color_focus=PORTAL_GREEN,
    input_border_color_focus_dark=PORTAL_GREEN,
    button_primary_background_fill="linear-gradient(135deg, #c8ff6b, #5fbf1f)",
    button_primary_background_fill_dark="linear-gradient(135deg, #c8ff6b, #5fbf1f)",
    button_primary_background_fill_hover="linear-gradient(135deg, #e2ff9e, #79d92f)",
    button_primary_background_fill_hover_dark="linear-gradient(135deg, #e2ff9e, #79d92f)",
    button_primary_text_color="#062b00",
    button_primary_text_color_dark="#062b00",
    button_secondary_background_fill="rgba(151, 206, 76, 0.12)",
    button_secondary_background_fill_dark="rgba(151, 206, 76, 0.12)",
    button_secondary_text_color="#c8ff6b",
    button_secondary_text_color_dark="#c8ff6b",
    slider_color=PORTAL_GREEN,
    slider_color_dark=PORTAL_GREEN,
    color_accent_soft="rgba(151, 206, 76, 0.18)",
    color_accent_soft_dark="rgba(151, 206, 76, 0.18)",
)

CSS = """
/* Deep space: green nebulas plus two layers of stars. */
body, gradio-app {
  background:
    radial-gradient(1px 1px at 12% 18%, #fff 50%, transparent 51%),
    radial-gradient(1px 1px at 72% 12%, #fff 50%, transparent 51%),
    radial-gradient(1.5px 1.5px at 35% 70%, #eaffc2 50%, transparent 51%),
    radial-gradient(1px 1px at 88% 56%, #fff 50%, transparent 51%),
    radial-gradient(1.5px 1.5px at 55% 35%, #fff 50%, transparent 51%),
    radial-gradient(1px 1px at 22% 88%, #fff 50%, transparent 51%),
    radial-gradient(ellipse 45% 35% at 10% 45%, rgba(46, 160, 40, 0.35), transparent 70%),
    radial-gradient(ellipse 40% 30% at 90% 40%, rgba(46, 160, 40, 0.30), transparent 70%),
    radial-gradient(ellipse 60% 45% at 50% 0%, rgba(20, 110, 50, 0.45), transparent 70%),
    #020a04 !important;
  background-size: 220px 220px, 260px 260px, 310px 310px, 190px 190px, 350px 350px,
                   280px 280px, 100% 100%, 100% 100%, 100% 100% !important;
  background-attachment: fixed !important;
}

/* The portal: a glowing, slowly turning swirl behind everything. */
body::before {
  content: "";
  position: fixed;
  top: 50%; left: 50%;
  width: 115vmin; height: 115vmin;
  transform: translate(-50%, -50%);
  border-radius: 50%;
  background:
    radial-gradient(circle, rgba(225, 255, 160, 0.45) 0%, rgba(151, 206, 76, 0.25) 22%, transparent 66%),
    repeating-radial-gradient(circle, rgba(151, 206, 76, 0.12) 0 6px, transparent 6px 22px),
    repeating-conic-gradient(from 0deg, rgba(151, 206, 76, 0.14) 0deg 10deg, rgba(40, 120, 20, 0.03) 10deg 24deg);
  -webkit-mask: radial-gradient(circle, #000 40%, transparent 70%);
          mask: radial-gradient(circle, #000 40%, transparent 70%);
  filter: blur(2px);
  animation: portal-spin 40s linear infinite;
  pointer-events: none;
  z-index: 0;
}
@keyframes portal-spin { to { transform: translate(-50%, -50%) rotate(360deg); } }

.gradio-container { position: relative; z-index: 1; background: transparent !important; max-width: 900px !important; }
footer { opacity: 0.5; }
input[type="range"] { accent-color: #97ce4c; }

/* Slimy neon title, like the show's logo. */
#rick-title { text-align: center; margin: 8px 0 0; }
#rick-title h1 {
  font-family: "Creepster", "Luckiest Guy", cursive !important;
  font-size: clamp(2.6rem, 7vw, 4.4rem) !important;
  font-weight: 400 !important;
  letter-spacing: 3px;
  color: #b6f05a !important;
  text-shadow: 0 0 6px #97ce4c, 0 0 18px #5fbf1f, 0 0 42px #2e8b17, 3px 4px 0 #0b3a05;
  margin: 0 !important;
}
#rick-title p {
  font-family: "Luckiest Guy", cursive;
  letter-spacing: 2px;
  color: #c8ff6b;
  text-shadow: 0 0 10px rgba(151, 206, 76, 0.7);
  margin: 2px 0 0;
}
#rick-note { text-align: center; color: #9fcf7a; font-size: 0.85rem; }
#listen-btn { font-family: "Luckiest Guy", cursive; letter-spacing: 1px; font-size: 1.05rem; }
#rick-voice {
  border: 2px solid rgba(151, 206, 76, 0.55) !important;
  border-radius: 18px !important;
  box-shadow: 0 0 18px rgba(151, 206, 76, 0.3);
}
#voice-note { text-align: center; color: #9fcf7a; font-size: 0.8rem; }

/* Chat window: dark glass with a glowing rim. */
#rick-chat {
  border: 2px solid rgba(151, 206, 76, 0.55) !important;
  border-radius: 22px !important;
  box-shadow: 0 0 24px rgba(151, 206, 76, 0.35), inset 0 0 40px rgba(151, 206, 76, 0.08);
  backdrop-filter: blur(4px);
}
#rick-chat [data-testid="bot"] {
  background: rgba(6, 30, 10, 0.88) !important;
  border: 1px solid rgba(151, 206, 76, 0.6) !important;
  color: #e8ffd0 !important;
  box-shadow: 0 0 12px rgba(151, 206, 76, 0.25);
  border-radius: 18px 18px 18px 4px !important;
}
#rick-chat [data-testid="user"] {
  background: linear-gradient(135deg, #c8ff6b, #79d92f) !important;
  border: none !important;
  color: #062b00 !important;
  border-radius: 18px 18px 4px 18px !important;
}
#rick-chat [data-testid="user"] * { color: #062b00 !important; }
#rick-chat .avatar-container img { filter: drop-shadow(0 0 6px #97ce4c); }
#rick-chat .placeholder h2, #rick-chat .placeholder p { font-family: "Luckiest Guy", cursive; color: #b6f05a; }
"""

TITLE_HTML = """
<div id="rick-title">
  <h1>Chat with Rick</h1>
  <p>Wubba Lubba Dub Dub!</p>
</div>
<div id="rick-note">Fan-made demo: TinyLlama-1.1B fine-tuned on Rick's lines from Rick and Morty.
Expect short, rude answers. Not affiliated with Adult Swim.</div>
"""

with gr.Blocks(title="Chat with Rick") as demo:
    gr.HTML(TITLE_HTML)
    chat_box = gr.Chatbot(
        elem_id="rick-chat",
        height=480,
        avatar_images=(None, AVATAR_PATH),
        placeholder="## Get in the portal, Morty.\nAsk me anything. I'm the smartest man in the universe.",
        show_label=False,
        render=False,
    )
    gr.ChatInterface(
        respond,
        chatbot=chat_box,
        textbox=gr.Textbox(placeholder="Say something to Rick...", submit_btn=True, render=False),
        additional_inputs=[
            gr.Textbox(value="Morty", label="What Rick calls you", render=False),
            gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Temperature (higher = more unhinged)", render=False),
        ],
        additional_inputs_accordion="Settings",
        examples=[
            ["How do I build a time machine?", "Morty", 0.7],
            ["What's the meaning of life?", "Morty", 0.7],
            ["Can you help me with my math homework?", "Morty", 0.7],
        ],
        cache_examples=False,
    )
    with gr.Row(equal_height=True):
        listen_btn = gr.Button("🔊 Hear Rick say it", variant="primary", elem_id="listen-btn", scale=1)
        rick_voice = gr.Audio(label="Rick's voice", autoplay=True, interactive=False,
                              type="numpy", elem_id="rick-voice", scale=2)
    gr.HTML('<div id="voice-note">AI-generated voice (Chatterbox, watermarked). Parody, not the real actor.</div>')
    listen_btn.click(listen_last, inputs=chat_box, outputs=rick_voice)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(theme=THEME, css=CSS, head=HEAD)
