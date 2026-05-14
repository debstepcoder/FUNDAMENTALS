# LLaVA Image Processing and Querying

This repository contains a complete implementation of LLaVA (Large Language and Vision Assistant) for processing images and answering questions about them.

## Files

- `llava-test.py` - Main LLaVA implementation with comprehensive features
- `llava_example.py` - Simple example showing basic usage
- `requirements.txt` - Required Python packages
- `README.md` - This documentation

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Make sure you have sufficient GPU memory (recommended) or be patient with CPU processing.

## Usage

### Method 1: Command Line Interface

#### Single Question
```bash
python llava-test.py --image "path/to/your/image.jpg" --question "What do you see in this image?"
```

#### Interactive Mode
```bash
python llava-test.py --image "path/to/your/image.jpg" --interactive
```

#### Using URLs
```bash
python llava-test.py --image "https://example.com/image.jpg" --question "Describe this image"
```

### Method 2: Simple Example
```bash
python llava_example.py
```

### Method 3: Programmatic Usage

```python
from llava-test import LLaVAImageProcessor

# Initialize the processor
llava = LLaVAImageProcessor()

# Load an image
image = llava.load_image("path/to/image.jpg")

# Ask questions
response = llava.query_image(image, "What objects are in this image?")
print(response)
```

## Features

### Main Implementation (`llava-test.py`)
- **Multi-format Support**: Works with local files and URLs
- **Interactive Mode**: Ask multiple questions about the same image
- **Command Line Interface**: Easy to use from terminal
- **GPU/CPU Support**: Automatically detects and uses available hardware
- **Error Handling**: Robust error handling for various scenarios

### Example Questions You Can Ask
- "What objects do you see in this image?"
- "Describe the setting or location"
- "What colors are prominent?"
- "Are there any people? What are they doing?"
- "What is the mood or atmosphere?"
- "Count the number of [specific objects]"
- "What text is visible in the image?"
- "Describe the weather or lighting conditions"

## Model Information

The implementation uses `llava-hf/llava-v1.6-mistral-7b-hf` by default, which is:
- A 7B parameter model
- Based on Mistral architecture
- Optimized for vision-language tasks
- Supports high-resolution images

## System Requirements

### Minimum Requirements
- Python 3.8+
- 8GB RAM
- Internet connection (for model download)

### Recommended Requirements
- Python 3.9+
- 16GB+ RAM
- NVIDIA GPU with 8GB+ VRAM
- CUDA support

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce image size
   - Use CPU instead: `device = "cpu"`
   - Close other applications

2. **Model Download Issues**
   - Check internet connection
   - Ensure sufficient disk space (~15GB)
   - Try using a different mirror

3. **Import Errors**
   - Verify all dependencies are installed
   - Update transformers: `pip install --upgrade transformers`

### Performance Tips

1. **For faster inference**: Use GPU if available
2. **For memory efficiency**: Use `torch.float16` precision
3. **For batch processing**: Process multiple questions with the same image
4. **For production**: Consider model quantization

## Examples

### Basic Usage
```python
# Initialize
llava = LLaVAImageProcessor()

# Single question
image = llava.load_image("photo.jpg")
answer = llava.query_image(image, "What's in this photo?")
print(answer)
```

### Multiple Questions
```python
questions = [
    "What objects are visible?",
    "What's the setting?",
    "What colors dominate the image?"
]

for q in questions:
    answer = llava.query_image(image, q)
    print(f"Q: {q}")
    print(f"A: {answer}\n")
```

### Interactive Session
```python
llava.interactive_mode("path/to/image.jpg")
# This starts a conversation where you can ask multiple questions
```

## License

This implementation uses pre-trained models from Hugging Face. Please check the respective model licenses for commercial usage.

## Credits

- LLaVA model: [LLaVA Project](https://llava-vl.github.io/)
- Hugging Face Transformers: [Transformers Library](https://huggingface.co/transformers/)
- Model: [llava-hf/llava-v1.6-mistral-7b-hf](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf)