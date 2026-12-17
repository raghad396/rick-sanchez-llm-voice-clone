# Chatbot app (Hugging Face Space)

This folder is the code of the live demo: https://huggingface.co/spaces/raghadabusnayma/rick-chatbot

- `app.py`: Gradio chat UI. Loads TinyLlama-1.1B-Chat, applies the `tinyllama-rick` LoRA adapter from the
  fine-tuning notebook, and streams replies. The "🔊 Hear Rick say it" button reads Rick's last reply aloud
  with [Chatterbox](https://github.com/resemble-ai/chatterbox), cloning the voice from a short reference clip.
- `requirements.txt`: Python packages for the Space.
- `space_README.md`: the Space's `README.md` (its YAML header sets the Gradio version and title).

## Run your own copy

1. Create a new Space on Hugging Face: SDK **Gradio**, hardware **ZeroGPU** (free).
2. Upload `app.py`, `requirements.txt`, and `space_README.md` renamed to `README.md`.
3. Upload the adapter folder `tinyllama-rick` saved by `fine_tuning_rick.ipynb`
   (or put it in a model repo and set the Space variable `ADAPTER` to `<user>/tinyllama-rick`).
4. For the voice button, upload a clean ~10 second clip of the voice as `rick_voice.ogg`
   (or set `VOICE_REF`). Without it the button uses Chatterbox's default voice.

Optional Space variables: `HISTORY_TURNS` (earlier messages Rick remembers, default 2) and
`MAX_NEW_TOKENS` (reply length, default 120).

Notes: on ZeroGPU the adapter is loaded on CPU first (`torch_device="cpu"`) and then moved to the GPU.
Visitors who are signed in to Hugging Face get more free GPU time than anonymous visitors.
