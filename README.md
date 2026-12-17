# Rick Sanchez AI Chatbot: Language Model Fine-Tuning & Voice Cloning

**Try the live demo:** https://huggingface.co/spaces/raghadabusnayma/rick-chatbot

![Chat with Rick demo](images/demo.jpg)

This project fine-tunes TinyLLaMA-1.1B-Chat on Rick Sanchez dialogues (Rick and Morty, seasons 1–8) using LoRA and 4-bit quantization for efficient adaptation. It also clones Rick’s voice using Tortoise TTS trained on emotion-rich audio clips. The result is an interactive AI chatbot that writes and speaks like Rick — sarcastic, scientific, and philosophically intense.

## Features

- Fine-tuned causal LLM with instruction-following dialogue data  
- Efficient adaptation with PEFT (LoRA) and quantization  
- Realistic voice cloning using Tortoise TTS  
- Live web demo (Gradio on a free Hugging Face ZeroGPU Space) with a themed chat UI and a "Hear Rick say it" voice button  

## Live demo

The app in [`app/`](app/) runs on Hugging Face Spaces: https://huggingface.co/spaces/raghadabusnayma/rick-chatbot

- Chat with Rick in the browser; replies stream in as they are generated.
- Press **🔊 Hear Rick say it** to hear the last reply in Rick's cloned voice.
- Signing in to Hugging Face gives you more free GPU time; anonymous visitors hit the daily limit quickly.

See [`app/README.md`](app/README.md) to run your own copy.

## Voice

The notebook `voice_clone_rick.ipynb` clones the voice with Tortoise TTS. It sounds good but is slow
(about 4.5 minutes per sentence on a Colab GPU with the `high_quality` preset), so it can't answer live.
The web demo uses [Chatterbox](https://github.com/resemble-ai/chatterbox) instead, which clones the voice
from a single ~10 second clip and speaks a reply in a few seconds.

## Usage

1. Open the `fine_tuning_rick.ipynb` and `voice_clone_rick.ipynb` notebook in Google Colab or Jupyter.
2. Download the dataset named `rick.json` for fine tuning.
3. Collect at least 5 clips of rick of a duration 10-30 seconds in .wav extension for the voice cloning.  
4. Follow the cells to load data, fine-tune the model, train TTS.  
5. Requires Python 3.8+, PyTorch, Transformers, Tortoise TTS, and related dependencies.

## Limitations

- **It makes things up.** The model often gives answers that sound like Rick but don't follow the question or invent facts.
  - The data is 1,853 single lines from the show, so most pairs are scene lines, not real questions and answers.
  - There are no multi-turn conversations in the data, so it loses track of a longer chat.
  - TinyLlama has only 1.1B parameters, and the LoRA adapter is small (r=8, 250 training steps).
- Replies are short, because the training replies are short.
- Possible improvements: clean the dataset into real question/answer pairs, add multi-turn conversations,
  train longer, or fine-tune a larger model (around 3B). A lower temperature in the app's settings also helps.

This is a fan project for learning, not affiliated with Adult Swim or the creators of Rick and Morty.

## Requirements

- Python 3.8+  
- PyTorch  
- Transformers  
- PEFT (for LoRA)  
- Tortoise TTS  
- Jupyter or Google Colab for GPU usage.
