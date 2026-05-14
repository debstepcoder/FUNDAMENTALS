"""
Tesseract OCR Image Processing Tool
This script uses Tesseract OCR to extract text data from images with various preprocessing options.
"""

import pytesseract
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import json
import os
import argparse
from typing import Dict, List, Tuple, Optional

class TesseractOCR:
    """
    A comprehensive OCR class using Tesseract for text extraction from images.
    """
    
    def __init__(self, tesseract_path: Optional[str] = None):
        """
        Initialize the OCR processor.
        
        Args:
            tesseract_path: Path to tesseract executable (if not in PATH)
        """
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        
        # Common OCR configurations
        self.configs = {
            'default': '--oem 3 --psm 6',
            'single_block': '--oem 3 --psm 6',
            'single_line': '--oem 3 --psm 7',
            'single_word': '--oem 3 --psm 8',
            'digits_only': '--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789',
            'alphanumeric': '--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789',
            'sparse_text': '--oem 3 --psm 11'
        }
    
    def preprocess_image(self, image_path: str, method: str = 'default') -> np.ndarray:
        """
        Preprocess the image to improve OCR accuracy.
        
        Args:
            image_path: Path to the input image
            method: Preprocessing method ('default', 'grayscale', 'threshold', 'denoise', 'enhance')
        
        Returns:
            Preprocessed image as numpy array
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        if method == 'default':
            return image
        
        elif method == 'grayscale':
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        elif method == 'threshold':
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return thresh
        
        elif method == 'denoise':
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            denoised = cv2.medianBlur(gray, 5)
            return denoised
        
        elif method == 'enhance':
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(gray)
            return enhanced
        
        else:
            raise ValueError(f"Unknown preprocessing method: {method}")
    
    def extract_text(self, image_path: str, config: str = 'default', 
                    preprocess: str = 'default', language: str = 'eng') -> str:
        """
        Extract text from an image using Tesseract OCR.
        
        Args:
            image_path: Path to the input image
            config: OCR configuration to use
            preprocess: Preprocessing method
            language: Language for OCR (default: 'eng')
        
        Returns:
            Extracted text as string
        """
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_path, preprocess)
            
            # Get OCR configuration
            ocr_config = self.configs.get(config, self.configs['default'])
            
            # Extract text
            text = pytesseract.image_to_string(
                processed_image, 
                lang=language, 
                config=ocr_config
            )
            
            return text.strip()
        
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            return ""
    
    def extract_data_with_confidence(self, image_path: str, config: str = 'default',
                                   preprocess: str = 'default') -> Dict:
        """
        Extract text with confidence scores and bounding boxes.
        
        Args:
            image_path: Path to the input image
            config: OCR configuration to use
            preprocess: Preprocessing method
        
        Returns:
            Dictionary containing text, confidence scores, and bounding boxes
        """
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_path, preprocess)
            
            # Get OCR configuration
            ocr_config = self.configs.get(config, self.configs['default'])
            
            # Extract detailed data
            data = pytesseract.image_to_data(
                processed_image, 
                config=ocr_config, 
                output_type=pytesseract.Output.DICT
            )
            
            # Filter out low confidence detections
            filtered_data = {
                'text': [],
                'confidence': [],
                'bbox': [],
                'level': [],
                'page_num': [],
                'block_num': [],
                'par_num': [],
                'line_num': [],
                'word_num': []
            }
            
            for i in range(len(data['text'])):
                if int(data['conf'][i]) > 30:  # Confidence threshold
                    text = data['text'][i].strip()
                    if text:  # Only include non-empty text
                        filtered_data['text'].append(text)
                        filtered_data['confidence'].append(int(data['conf'][i]))
                        filtered_data['bbox'].append({
                            'x': data['left'][i],
                            'y': data['top'][i],
                            'width': data['width'][i],
                            'height': data['height'][i]
                        })
                        filtered_data['level'].append(data['level'][i])
                        filtered_data['page_num'].append(data['page_num'][i])
                        filtered_data['block_num'].append(data['block_num'][i])
                        filtered_data['par_num'].append(data['par_num'][i])
                        filtered_data['line_num'].append(data['line_num'][i])
                        filtered_data['word_num'].append(data['word_num'][i])
            
            return filtered_data
        
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            return {}
    
    def process_multiple_images(self, image_folder: str, output_format: str = 'json') -> None:
        """
        Process multiple images in a folder and save results.
        
        Args:
            image_folder: Path to folder containing images
            output_format: Output format ('json', 'csv', 'txt')
        """
        if not os.path.exists(image_folder):
            print(f"Folder {image_folder} does not exist.")
            return
        
        # Supported image extensions
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        results = []
        
        for filename in os.listdir(image_folder):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_path = os.path.join(image_folder, filename)
                print(f"Processing: {filename}")
                
                # Extract text
                text = self.extract_text(image_path)
                
                # Extract detailed data
                detailed_data = self.extract_data_with_confidence(image_path)
                
                result = {
                    'filename': filename,
                    'extracted_text': text,
                    'word_count': len(text.split()) if text else 0,
                    'detailed_data': detailed_data
                }
                
                results.append(result)
        
        # Save results
        self.save_results(results, image_folder, output_format)
    
    def save_results(self, results: List[Dict], output_folder: str, format_type: str) -> None:
        """
        Save OCR results to file.
        
        Args:
            results: List of OCR results
            output_folder: Output folder path
            format_type: Output format ('json', 'csv', 'txt')
        """
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        
        if format_type == 'json':
            output_file = os.path.join(output_folder, f"ocr_results_{timestamp}.json")
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        
        elif format_type == 'csv':
            output_file = os.path.join(output_folder, f"ocr_results_{timestamp}.csv")
            # Flatten results for CSV
            csv_data = []
            for result in results:
                csv_data.append({
                    'filename': result['filename'],
                    'extracted_text': result['extracted_text'],
                    'word_count': result['word_count']
                })
            df = pd.DataFrame(csv_data)
            df.to_csv(output_file, index=False, encoding='utf-8')
        
        elif format_type == 'txt':
            output_file = os.path.join(output_folder, f"ocr_results_{timestamp}.txt")
            with open(output_file, 'w', encoding='utf-8') as f:
                for result in results:
                    f.write(f"File: {result['filename']}\n")
                    f.write(f"Text: {result['extracted_text']}\n")
                    f.write(f"Word Count: {result['word_count']}\n")
                    f.write("-" * 50 + "\n")
        
        print(f"Results saved to: {output_file}")

def main():
    """
    Main function with command-line interface.
    """
    parser = argparse.ArgumentParser(description='Tesseract OCR Image Processing Tool')
    parser.add_argument('--image', type=str, help='Path to single image file')
    parser.add_argument('--folder', type=str, help='Path to folder containing images')
    parser.add_argument('--config', type=str, default='default', 
                       choices=['default', 'single_block', 'single_line', 'single_word', 
                               'digits_only', 'alphanumeric', 'sparse_text'],
                       help='OCR configuration')
    parser.add_argument('--preprocess', type=str, default='default',
                       choices=['default', 'grayscale', 'threshold', 'denoise', 'enhance'],
                       help='Image preprocessing method')
    parser.add_argument('--output', type=str, default='json',
                       choices=['json', 'csv', 'txt'],
                       help='Output format')
    parser.add_argument('--language', type=str, default='eng',
                       help='OCR language (default: eng)')
    
    args = parser.parse_args()
    
    # Initialize OCR processor
    ocr = TesseractOCR()
    
    if args.image:
        # Process single image
        print(f"Processing single image: {args.image}")
        text = ocr.extract_text(args.image, args.config, args.preprocess, args.language)
        print(f"Extracted Text:\n{text}")
        
        # Get detailed data
        detailed_data = ocr.extract_data_with_confidence(args.image, args.config, args.preprocess)
        print(f"\nDetailed Data:")
        print(f"Number of words detected: {len(detailed_data.get('text', []))}")
        
        if detailed_data.get('text'):
            avg_confidence = sum(detailed_data['confidence']) / len(detailed_data['confidence'])
            print(f"Average confidence: {avg_confidence:.2f}%")
    
    elif args.folder:
        # Process multiple images
        print(f"Processing images in folder: {args.folder}")
        ocr.process_multiple_images(args.folder, args.output)
    
    else:
        # Interactive mode - demo with sample usage
        print("Tesseract OCR Demo Mode")
        print("=" * 40)
        
        # Check if sample image exists or provide instructions
        sample_image_path = "sample_image.jpg"  # You can change this
        
        if os.path.exists(sample_image_path):
            print(f"Processing sample image: {sample_image_path}")
            text = ocr.extract_text(sample_image_path)
            print(f"Extracted Text:\n{text}")
        else:
            print("No sample image found. Please provide an image using:")
            print("python tesseract-ocr.py --image path/to/your/image.jpg")
            print("or")
            print("python tesseract-ocr.py --folder path/to/your/image/folder")

if __name__ == "__main__":
    main()
