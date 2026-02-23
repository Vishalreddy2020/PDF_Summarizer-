"""
GPT-Like Generative AI Chatbot
A conversational AI that behaves similar to GPT/ChatGPT
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import gradio as gr
import warnings
warnings.filterwarnings('ignore')


class GPTLikeChat:
    """GPT-like chatbot with conversation history management."""
    
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.chat_history = []
        
    def generate_response(self, user_input: str, max_length: int = 200, 
                          temperature: float = 0.5, top_p: float = 0.9) -> str:
        """
        Generate a response to user input using the GPT model.
        
        Args:
            user_input: The user's message
            max_length: Maximum length of generated response
            temperature: Controls randomness (lower = more focused)
            top_p: Nucleus sampling parameter
        """
        # Build conversation context
        if self.chat_history:
            # For DialoGPT format
            context = " ".join([f"User: {h[0]}\nAssistant: {h[1]}" 
                               for h in self.chat_history[-3:]])  # Last 3 exchanges
            full_input = f"{context}\nUser: {user_input}\nAssistant:"
        else:
            full_input = f"User: {user_input}\nAssistant:"
        
        # Tokenize input
        inputs = self.tokenizer.encode(full_input, return_tensors="pt").to(self.device)
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=inputs.shape[1] + max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                num_return_sequences=1
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the assistant's response
        if "Assistant:" in response:
            response = response.split("Assistant:")[-1].strip()
        else:
            # If format doesn't match, return the generated text after input
            response = response[len(full_input):].strip()
        
        # Clean up response
        response = response.split("\n")[0].strip()  # Take first line only
        
        # Store in history
        self.chat_history.append((user_input, response))
        
        # Keep only last 5 conversations to manage context length
        if len(self.chat_history) > 5:
            self.chat_history = self.chat_history[-5:]
        
        return response
    
    def reset_chat(self):
        """Reset the conversation history."""
        self.chat_history = []
        return "Chat history cleared!"


def load_model(model_name="microsoft/DialoGPT-medium"):
    """Load the GPT model and tokenizer."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # Set pad token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = model.to(device)
    model.eval()
    
    print(f"Model '{model_name}' loaded successfully on {device}!")
    return model, tokenizer, device


def chat_with_gpt(message, history, temperature, max_length, chatbot_instance):
    """
    Function for Gradio chat interface.
    
    Args:
        message: User's input message
        history: Chat history (list of tuples)
        temperature: Temperature for generation
        max_length: Maximum response length
        chatbot_instance: GPTLikeChat instance
    """
    if not message:
        return "", history
    
    # Generate response
    response = chatbot_instance.generate_response(
        message, 
        max_length=int(max_length),
        temperature=float(temperature)
    )
    
    # Update history for Gradio
    history.append((message, response))
    
    return "", history


def reset_chat(chatbot_instance):
    """Reset the chat history."""
    chatbot_instance.reset_chat()
    return []


def create_interface(model_name="microsoft/DialoGPT-medium"):
    """Create and launch the Gradio interface."""
    # Load model
    model, tokenizer, device = load_model(model_name)
    
    # Initialize chatbot
    chatbot = GPTLikeChat(model, tokenizer, device)
    print("Chatbot initialized!")
    
    # Create Gradio interface
    with gr.Blocks(title="GPT-Like AI Chatbot", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🤖 GPT-Like Generative AI Chatbot
            
            Chat with an AI assistant powered by transformer models! This model behaves similar to GPT.
            
            **Features:**
            - Conversational AI with context awareness
            - Adjustable temperature and response length
            - Chat history management
            """
        )
        
        with gr.Row():
            with gr.Column(scale=4):
                chatbot_ui = gr.Chatbot(
                    label="Conversation",
                    height=500,
                    show_copy_button=True,
                    avatar_images=(None, "🤖")
                )
                msg = gr.Textbox(
                    label="Type your message",
                    placeholder="Ask me anything...",
                    lines=2,
                    scale=4
                )
                
                with gr.Row():
                    submit_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("Clear Chat", scale=1)
            
            with gr.Column(scale=1):
                gr.Markdown("### Settings")
                temperature = gr.Slider(
                    minimum=0.1,
                    maximum=1.5,
                    value=0.7,
                    step=0.1,
                    label="Temperature",
                    info="Higher = more creative, Lower = more focused"
                )
                max_length = gr.Slider(
                    minimum=50,
                    maximum=300,
                    value=150,
                    step=10,
                    label="Max Response Length",
                    info="Maximum tokens in response"
                )
                gr.Markdown("---")
                gr.Markdown(f"**Model:** {model_name}")
                gr.Markdown(f"**Device:** {device}")
        
        # Event handlers
        chat_fn = lambda m, h, t, ml: chat_with_gpt(m, h, t, ml, chatbot)
        reset_fn = lambda: reset_chat(chatbot)
        
        msg.submit(chat_fn, [msg, chatbot_ui, temperature, max_length], [msg, chatbot_ui])
        submit_btn.click(chat_fn, [msg, chatbot_ui, temperature, max_length], [msg, chatbot_ui])
        clear_btn.click(reset_fn, outputs=[chatbot_ui])
        
        gr.Markdown(
            """
            ---
            **Tips:**
            - Start with a greeting or question
            - Adjust temperature for different response styles
            - Use "Clear Chat" to reset conversation history
            """
        )
    
    return demo


if __name__ == "__main__":
    # Model options:
    # "microsoft/DialoGPT-medium" - Good for conversations (default)
    # "gpt2" - Smaller, faster
    # "microsoft/phi-2" - More capable (requires more memory)
    
    MODEL_NAME = "microsoft/DialoGPT-medium"
    
    print("=" * 50)
    print("GPT-Like Generative AI Chatbot")
    print("=" * 50)
    
    # Create and launch interface
    demo = create_interface(MODEL_NAME)
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)

