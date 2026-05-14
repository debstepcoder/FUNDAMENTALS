"""
Simple example demonstrating LLaVA usage
Run this after ensuring all dependencies are installed:
pip install -r requirements.txt
"""

import torch
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
from PIL import Image
import requests
from io import BytesIO


def analyze_image_with_llava(image_path, question):
    """
    Simple function to analyze an image with LLaVA
    
    Args:
        image_path (str): Path to image file or URL
        question (str): Question to ask about the image
    
    Returns:
        str: LLaVA's response
    """
    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model and processor
    model_name = "llava-hf/llava-v1.6-mistral-7b-hf"
    print("Loading LLaVA model...")
    
    processor = LlavaNextProcessor.from_pretrained(model_name)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True
    )
    model.to(device)
    
    # Load image
    print("Loading image...")
    if image_path.startswith(('http://', 'https://')):
        response = requests.get(image_path)
        image = Image.open(BytesIO(response.content)).convert('RGB')
    else:
        image = Image.open(image_path).convert('RGB')
    
    # Prepare conversation
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image"},
            ],
        },
    ]
    
    # Apply chat template and process
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(prompt, image, return_tensors="pt").to(device)
    
    # Generate response
    print("Generating response...")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id
        )
    
    # Decode response
    response = processor.decode(output[0], skip_special_tokens=True)
    if "ASSISTANT:" in response:
        response = response.split("ASSISTANT:")[-1].strip()
    
    return response


def simple_example():
    """
    Simple example of using LLaVA to analyze an image
    """
    print("LLaVA Image Analysis Demo")
    print("=" * 40)
    
    # Example with a sample image URL (you can replace with your own image path)
    image_url = "https://picsum.photos/500/400"
    
    # Define some interesting questions to ask about the image
    questions = [
        "What do you see in this image?",
        "Describe the main objects or subjects in detail.",
        "What colors are most prominent?",
        "What is the setting or environment?",
        "What mood or atmosphere does this image convey?"
    ]
    
    print(f"\nAnalyzing image from: {image_url}")
    print("\nQuestions and Answers:")
    print("=" * 60)
    
    for i, question in enumerate(questions, 1):
        print(f"\nQuestion {i}: {question}")
        try:
            response = analyze_image_with_llava(image_url, question)
            print(f"Answer: {response}")
        except Exception as e:
            print(f"Error: {e}")
        print("-" * 40)


if __name__ == "__main__":
    simple_example()

if __name__ == "__main__":
    simple_example()