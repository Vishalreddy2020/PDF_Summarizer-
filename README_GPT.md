# GPT-Like Generative AI Model

A conversational AI chatbot that behaves similar to GPT (ChatGPT), built using transformer models from Hugging Face.

## Features

- 🤖 **GPT-Style Conversations**: Natural dialogue with context awareness
- 💬 **Interactive Chat Interface**: Beautiful Gradio UI for easy interaction
- ⚙️ **Customizable Settings**: Adjust temperature and response length
- 🔄 **Context Management**: Maintains conversation history
- 🚀 **Easy to Use**: Simple setup and launch

## Installation

1. Install required packages:
```bash
pip install -r requirements_gpt.txt
```

Or install individually:
```bash
pip install transformers torch gradio accelerate sentencepiece
```

## Usage

### Option 1: Jupyter Notebook
1. Open `gpt_like_model.ipynb`
2. Run all cells sequentially
3. The Gradio interface will launch automatically

### Option 2: Python Script
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load model
MODEL_NAME = "microsoft/DialoGPT-medium"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# Use the model for chat
# (See notebook for full implementation)
```

## Model Options

The notebook supports multiple model options:

1. **microsoft/DialoGPT-medium** (Default)
   - Optimized for conversations
   - Good balance of quality and speed
   - ~350M parameters

2. **gpt2**
   - Smaller and faster
   - Good for quick responses
   - ~124M parameters

3. **microsoft/phi-2**
   - More capable
   - Better reasoning
   - ~2.7B parameters (requires more memory)

4. **mistralai/Mistral-7B-Instruct-v0.1**
   - Very capable
   - Best quality
   - ~7B parameters (requires significant GPU memory)

## Customization

### Adjust Temperature
- Lower (0.1-0.5): More focused, deterministic responses
- Higher (0.7-1.5): More creative, varied responses

### Adjust Max Length
- Shorter (50-100): Concise responses
- Longer (150-300): More detailed responses

## How It Works

1. **Model Loading**: Loads a pre-trained transformer model (GPT-style)
2. **Context Building**: Maintains conversation history for context-aware responses
3. **Text Generation**: Uses autoregressive generation to create responses
4. **Response Formatting**: Extracts and formats the assistant's response

## Technical Details

- **Architecture**: Transformer-based decoder (GPT-style)
- **Generation Method**: Autoregressive with sampling
- **Context Management**: Maintains last 3-5 exchanges
- **Tokenization**: Uses model-specific tokenizer

## Troubleshooting

### Out of Memory Error
- Use a smaller model (gpt2 instead of larger models)
- Reduce max_length parameter
- Use CPU instead of GPU (slower but uses less memory)

### Slow Responses
- Use GPU if available
- Use a smaller model
- Reduce max_length

### Poor Quality Responses
- Try a larger model
- Adjust temperature (try 0.7-0.9)
- Ensure good context in conversation

## License

This project uses models from Hugging Face, which have their own licenses. Please check the model's license before commercial use.

## Credits

- Built with [Hugging Face Transformers](https://huggingface.co/transformers)
- UI built with [Gradio](https://gradio.app/)
- Models from [Hugging Face Model Hub](https://huggingface.co/models)


