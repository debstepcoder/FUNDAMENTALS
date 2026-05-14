# Tesseract OCR Image Processing Tool

A comprehensive Python implementation using Tesseract OCR to extract text data from images with various preprocessing options and configurations.

## Features

- **Multiple OCR Configurations**: Default, single block, single line, digits only, alphanumeric, etc.
- **Image Preprocessing**: Grayscale, threshold, denoising, enhancement options
- **Batch Processing**: Process multiple images in a folder
- **Confidence Scores**: Get confidence scores and bounding boxes for detected text
- **Multiple Output Formats**: JSON, CSV, and TXT output formats
- **Command Line Interface**: Easy-to-use CLI for various scenarios
- **Detailed Analysis**: Word count, character count, and positional information

## Installation

### 1. Install Tesseract OCR Engine

**Windows:**
1. Download Tesseract installer from: https://github.com/UB-Mannheim/tesseract/wiki
2. Install and note the installation path (usually `C:\Program Files\Tesseract-OCR\tesseract.exe`)
3. Add Tesseract to your system PATH or specify the path in the code

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
sudo apt-get install libtesseract-dev
```

**macOS:**
```bash
brew install tesseract
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install pytesseract opencv-python pillow numpy pandas
```

## Usage

### Command Line Interface

#### Process a Single Image
```bash
python tesseract-ocr.py --image document.jpg
```

#### Process with Specific Configuration
```bash
python tesseract-ocr.py --image invoice.png --config digits_only --preprocess threshold
```

#### Process Multiple Images in a Folder
```bash
python tesseract-ocr.py --folder ./images --output csv
```

#### Extract Text with Enhanced Preprocessing
```bash
python tesseract-ocr.py --image receipt.jpg --preprocess enhance --config alphanumeric
```

#### Process in Different Language
```bash
python tesseract-ocr.py --image german_text.jpg --language deu
```

### Python API Usage

```python
from tesseract_ocr import TesseractOCR

# Initialize OCR
ocr = TesseractOCR()

# Basic text extraction
text = ocr.extract_text("image.jpg")
print(text)

# Extract with preprocessing
text = ocr.extract_text("image.jpg", preprocess="threshold")

# Get detailed data with confidence scores
data = ocr.extract_data_with_confidence("image.jpg")
print(f"Average confidence: {sum(data['confidence'])/len(data['confidence']):.2f}%")

# Process multiple images
ocr.process_multiple_images("./image_folder", output_format="json")
```

## Configuration Options

### OCR Configurations
- `default`: Standard OCR settings
- `single_block`: Treat image as single text block
- `single_line`: Treat image as single line of text
- `single_word`: Treat image as single word
- `digits_only`: Extract only digits (0-9)
- `alphanumeric`: Extract only letters and numbers
- `sparse_text`: For images with sparse text

### Preprocessing Methods
- `default`: No preprocessing
- `grayscale`: Convert to grayscale
- `threshold`: Apply binary threshold
- `denoise`: Apply median blur denoising
- `enhance`: Apply CLAHE enhancement

## Output Formats

### JSON Output
```json
{
  "filename": "image.jpg",
  "extracted_text": "Sample text content...",
  "word_count": 25,
  "detailed_data": {
    "text": ["word1", "word2", ...],
    "confidence": [95, 87, ...],
    "bbox": [{"x": 10, "y": 20, "width": 50, "height": 15}, ...]
  }
}
```

### CSV Output
- Simplified tabular format with filename, extracted text, and word count

### TXT Output
- Human-readable format with clear separators between files

## Demo Script

Run the demo to see the OCR in action:

```bash
python demo_ocr.py
```

This will:
1. Create a sample image with text
2. Test different preprocessing methods
3. Show confidence scores and bounding boxes
4. Demonstrate various OCR configurations
5. Display usage examples

## Common Use Cases

### Document Processing
```python
ocr = TesseractOCR()
text = ocr.extract_text("document.pdf", config="default", preprocess="enhance")
```

### Invoice/Receipt Processing
```python
ocr = TesseractOCR()
# Focus on alphanumeric content with threshold preprocessing
data = ocr.extract_data_with_confidence("receipt.jpg", 
                                       config="alphanumeric", 
                                       preprocess="threshold")
```

### License Plate Recognition
```python
ocr = TesseractOCR()
text = ocr.extract_text("license_plate.jpg", 
                       config="alphanumeric", 
                       preprocess="enhance")
```

### Digit Recognition
```python
ocr = TesseractOCR()
numbers = ocr.extract_text("numbers.jpg", 
                          config="digits_only", 
                          preprocess="threshold")
```

## Troubleshooting

### Common Issues

1. **"Tesseract not found" Error**
   - Make sure Tesseract is installed and in your PATH
   - On Windows, you might need to specify the path:
   ```python
   ocr = TesseractOCR(tesseract_path=r'C:\Program Files\Tesseract-OCR\tesseract.exe')
   ```

2. **Low Accuracy**
   - Try different preprocessing methods (`threshold`, `enhance`)
   - Use appropriate OCR configuration for your text type
   - Ensure image quality is good (high resolution, good contrast)

3. **Empty Results**
   - Check if the image file exists and is readable
   - Try different OCR configurations
   - Verify image contains readable text

### Improving OCR Accuracy

1. **Image Quality**: Use high-resolution, clear images
2. **Preprocessing**: Experiment with different preprocessing methods
3. **Configuration**: Choose appropriate OCR configuration for text type
4. **Language**: Specify correct language if not English
5. **Image Format**: Use lossless formats (PNG, TIFF) when possible

## Language Support

Tesseract supports 100+ languages. Common language codes:
- `eng`: English (default)
- `deu`: German
- `fra`: French
- `spa`: Spanish
- `chi_sim`: Chinese Simplified
- `ara`: Arabic

Install additional language packs as needed.

## Performance Tips

1. **Batch Processing**: Use `process_multiple_images()` for multiple files
2. **Preprocessing**: Apply appropriate preprocessing to reduce noise
3. **Image Size**: Resize very large images if needed
4. **Configuration**: Use specific configurations (e.g., `digits_only`) when appropriate

## License

This project is for educational and demonstration purposes. Tesseract OCR is under Apache License 2.0.

## Contributing

Feel free to improve this implementation by:
- Adding new preprocessing methods
- Implementing additional OCR configurations
- Adding support for more output formats
- Improving error handling
- Adding more language support examples