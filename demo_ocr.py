"""
Demo script for Tesseract OCR functionality
This script demonstrates how to use the TesseractOCR class with sample data.
"""

import sys
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Add current directory to path to import our module
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# Import our TesseractOCR class - make sure the file is named correctly
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("tesseract_ocr", 
                                                  os.path.join(current_dir, "tesseract-ocr.py"))
    tesseract_ocr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tesseract_ocr)
    TesseractOCR = tesseract_ocr.TesseractOCR
except Exception as e:
    print(f"Error importing TesseractOCR: {e}")
    print("Make sure tesseract-ocr.py is in the same directory.")
    sys.exit(1)

def create_sample_image():
    """Create a sample image with text for testing OCR."""
    # Create a white image
    img = Image.new('RGB', (800, 600), color='white')
    draw = ImageDraw.Draw(img)
    
    # Try to use a default font, fallback to basic if not available
    try:
        font = ImageFont.truetype("arial.ttf", 40)
        small_font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()
    
    # Add sample text
    sample_texts = [
        "Sample Invoice",
        "Invoice #: 12345",
        "Date: 2025-10-23",
        "Customer: John Doe",
        "Amount: $1,234.56",
        "Phone: (555) 123-4567",
        "Email: john.doe@example.com"
    ]
    
    y_position = 50
    for text in sample_texts:
        if "Sample Invoice" in text:
            draw.text((50, y_position), text, font=font, fill='black')
            y_position += 80
        else:
            draw.text((50, y_position), text, font=small_font, fill='black')
            y_position += 40
    
    # Save the sample image
    sample_path = "sample_text_image.png"
    img.save(sample_path)
    return sample_path

def demo_basic_ocr():
    """Demonstrate basic OCR functionality."""
    print("=" * 60)
    print("TESSERACT OCR DEMO")
    print("=" * 60)
    
    # Create sample image
    print("1. Creating sample image...")
    sample_image = create_sample_image()
    print(f"   Sample image created: {sample_image}")
    
    # Initialize OCR
    ocr = TesseractOCR()
    
    print("\n2. Basic text extraction...")
    text = ocr.extract_text(sample_image)
    print("   Extracted Text:")
    print("   " + "-" * 40)
    print(f"   {text}")
    print("   " + "-" * 40)
    
    print("\n3. Text extraction with different preprocessing...")
    preprocess_methods = ['default', 'grayscale', 'threshold', 'enhance']
    
    for method in preprocess_methods:
        print(f"   Testing with {method} preprocessing:")
        text = ocr.extract_text(sample_image, preprocess=method)
        word_count = len(text.split()) if text else 0
        print(f"     Words extracted: {word_count}")
        if text:
            print(f"     First 100 chars: {text[:100]}...")
    
    print("\n4. Detailed extraction with confidence scores...")
    detailed_data = ocr.extract_data_with_confidence(sample_image)
    
    if detailed_data and detailed_data.get('text'):
        print(f"   Total words detected: {len(detailed_data['text'])}")
        avg_confidence = sum(detailed_data['confidence']) / len(detailed_data['confidence'])
        print(f"   Average confidence: {avg_confidence:.2f}%")
        
        print("   Top 5 detected words with confidence:")
        for i in range(min(5, len(detailed_data['text']))):
            word = detailed_data['text'][i]
            conf = detailed_data['confidence'][i]
            bbox = detailed_data['bbox'][i]
            print(f"     '{word}' (confidence: {conf}%, position: x={bbox['x']}, y={bbox['y']})")
    
    print("\n5. Testing different OCR configurations...")
    configs = ['default', 'single_block', 'alphanumeric', 'digits_only']
    
    for config in configs:
        print(f"   Testing {config} configuration:")
        text = ocr.extract_text(sample_image, config=config)
        word_count = len(text.split()) if text else 0
        print(f"     Words extracted: {word_count}")
    
    print("\n6. Creating structured output...")
    
    # Create a results dictionary
    results = {
        'image_file': sample_image,
        'extraction_methods': {}
    }
    
    for method in preprocess_methods:
        for config in ['default', 'alphanumeric']:
            key = f"{method}_{config}"
            text = ocr.extract_text(sample_image, config=config, preprocess=method)
            results['extraction_methods'][key] = {
                'text': text,
                'word_count': len(text.split()) if text else 0,
                'char_count': len(text) if text else 0
            }
    
    print("   Results summary:")
    for method, data in results['extraction_methods'].items():
        print(f"     {method}: {data['word_count']} words, {data['char_count']} characters")
    
    print(f"\n7. Sample image saved as: {sample_image}")
    print("   You can now test with your own images using:")
    print(f"   python tesseract-ocr.py --image your_image.jpg")
    
    # Cleanup
    print(f"\n8. Cleaning up sample image...")
    try:
        os.remove(sample_image)
        print("   Sample image removed.")
    except:
        print("   Could not remove sample image.")

def demo_usage_examples():
    """Show usage examples."""
    print("\n" + "=" * 60)
    print("USAGE EXAMPLES")
    print("=" * 60)
    
    examples = [
        "# Process a single image:",
        "python tesseract-ocr.py --image document.jpg",
        "",
        "# Process with specific configuration:",
        "python tesseract-ocr.py --image invoice.png --config digits_only --preprocess threshold",
        "",
        "# Process all images in a folder:",
        "python tesseract-ocr.py --folder ./images --output csv",
        "",
        "# Extract text with enhanced preprocessing:",
        "python tesseract-ocr.py --image receipt.jpg --preprocess enhance --config alphanumeric",
        "",
        "# Process in different language (example: German):",
        "python tesseract-ocr.py --image german_text.jpg --language deu",
    ]
    
    for example in examples:
        print(f"   {example}")

if __name__ == "__main__":
    try:
        demo_basic_ocr()
        demo_usage_examples()
        print(f"\n{'=' * 60}")
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("You can now use the TesseractOCR class for your own images.")
        print("=" * 60)
    except Exception as e:
        print(f"\nDemo failed with error: {str(e)}")
        print("\nNote: Make sure Tesseract is installed on your system.")
        print("Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki")
        print("Linux: sudo apt-get install tesseract-ocr")
        print("macOS: brew install tesseract")