"""
LLaVA (Large Language and Vision Assistant) Implementation
This script demonstrates how to use LLaVA model for image processing and querying
"""

import torch
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
from PIL import Image
import requests
from io import BytesIO
import os
import argparse


class LLaVAImageProcessor:
    def __init__(self, model_name="llava-hf/llava-v1.6-mistral-7b-hf"):
        """
        Initialize the LLaVA model and processor
        
        Args:
            model_name (str): The model name to use from Hugging Face
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load the processor and model
        print("Loading LLaVA model and processor...")
        self.processor = LlavaNextProcessor.from_pretrained(model_name)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            low_cpu_mem_usage=True
        )
        self.model.to(self.device)
        print("Model loaded successfully!")
    
    def load_image(self, image_path):
        """
        Load image from file path or URL
        
        Args:
            image_path (str): Path to local image file or URL
            
        Returns:
            PIL.Image: Loaded image
        """
        try:
            if image_path.startswith(('http://', 'https://')):
                # Load from URL
                response = requests.get(image_path)
                image = Image.open(BytesIO(response.content)).convert('RGB')
            else:
                # Load from local file
                image = Image.open(image_path).convert('RGB')
            
            print(f"Image loaded successfully: {image.size}")
            return image
        except Exception as e:
            print(f"Error loading image: {e}")
            return None
    
    def query_image(self, image, question, max_new_tokens=300):
        """
        Query the image with a question using LLaVA
        
        Args:
            image (PIL.Image): The image to analyze
            question (str): The question about the image
            max_new_tokens (int): Maximum number of tokens to generate
            
        Returns:
            str: The model's response
        """
        if image is None:
            return "Error: No image provided"
        
        # Prepare the conversation format that LLaVA expects
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image"},
                ],
            },
        ]
        
        # Apply chat template
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        
        # Process inputs
        inputs = self.processor(prompt, image, return_tensors="pt").to(self.device)
        
        # Generate response
        print("Generating response...")
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id
            )
        
        # Decode the response
        response = self.processor.decode(output[0], skip_special_tokens=True)
        
        # Extract only the assistant's response (remove the input prompt)
        if "ASSISTANT:" in response:
            response = response.split("ASSISTANT:")[-1].strip()
        
        return response
    
    def interactive_mode(self, image_path):
        """
        Start an interactive session for querying an image
        
        Args:
            image_path (str): Path to the image file
        """
        image = self.load_image(image_path)
        if image is None:
            return
        
        print(f"\nInteractive mode started for image: {image_path}")
        print("Ask questions about the image (type 'quit' to exit)")
        print("-" * 50)
        
        while True:
            question = input("\nYour question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not question:
                print("Please enter a question.")
                continue
            
            response = self.query_image(image, question)
            print(f"\nLLaVA: {response}")


def main():
    """
    Main function to demonstrate LLaVA usage
    """
    parser = argparse.ArgumentParser(description="LLaVA Image Processing and Querying")
    parser.add_argument("--image", type=str, help="Path to image file or URL")
    parser.add_argument("--question", type=str, help="Question to ask about the image")
    parser.add_argument("--interactive", action="store_true", help="Start interactive mode")
    parser.add_argument("--model", type=str, default="llava-hf/llava-v1.6-mistral-7b-hf", 
                       help="Model name to use")
    
    args = parser.parse_args()
    
    # Initialize the LLaVA processor
    try:
        llava = LLaVAImageProcessor(model_name=args.model)
    except Exception as e:
        print(f"Error initializing model: {e}")
        print("Make sure you have the required dependencies installed:")
        print("pip install torch transformers pillow requests")
        return
    
    # Demo with sample questions if no arguments provided
    if not args.image:
        print("No image provided. Here are some example usages:")
        print("\n1. Single question:")
        print("python llava-test.py --image path/to/image.jpg --question 'What do you see in this image?'")
        print("\n2. Interactive mode:")
        print("python llava-test.py --image path/to/image.jpg --interactive")
        print("\n3. Using URL:")
        print("python llava-test.py --image 'https://example.com/image.jpg' --question 'Describe this image'")
        
        # Demo with a sample image URL
        demo_image_url = "https://picsum.photos/400/300"
        print(f"\nRunning demo with sample image: {demo_image_url}")
        
        demo_questions = [
            "What do you see in this image?",
            "Describe the colors in this image.",
            "What is the main subject of this image?"
        ]
        
        image = llava.load_image(demo_image_url)
        if image:
            for question in demo_questions:
                print(f"\nQuestion: {question}")
                response = llava.query_image(image, question)
                print(f"Answer: {response}")
        return
    
    # Load and process the specified image
    if args.interactive:
        llava.interactive_mode(args.image)
    elif args.question:
        image = llava.load_image(args.image)
        if image:
            response = llava.query_image(image, args.question)
            print(f"\nQuestion: {args.question}")
            print(f"Answer: {response}")
    else:
        print("Please provide either --question for a single query or --interactive for interactive mode")


if __name__ == "__main__":
    # Example usage when run directly
    print("LLaVA Image Processing Demo")
    print("=" * 40)
    
    # You can also use it programmatically like this:
    """
    # Initialize the processor
    llava = LLaVAImageProcessor()
    
    # Load an image
    image_path = "path/to/your/image.jpg"  # or URL
    image = llava.load_image(image_path)
    
    # Ask questions
    questions = [
        "What objects do you see in this image?",
        "What is the setting or location?",
        "Describe the mood or atmosphere of the image.",
        "Are there any people in the image? What are they doing?",
        "What colors are prominent in this image?"
    ]
    
    for question in questions:
        response = llava.query_image(image, question)
        print(f"Q: {question}")
        print(f"A: {response}\n")
    """
    
    main()