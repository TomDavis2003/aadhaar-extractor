import os
import re
import pytesseract
from PIL import Image
import fitz
import cv2
import numpy as np
import io
import base64
from datetime import datetime
import json
from flask import Flask, render_template, request, jsonify, send_from_directory

# Set environment PATH for Tesseract BEFORE importing pytesseract module functions
os.environ['PATH'] += os.pathsep + r'C:\Program Files\Tesseract-OCR'
pytesseract.pytesseract.pytesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB limit
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'pdf'}

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preprocess_image(image):
    """Preprocess image for better OCR results"""
    # Convert PIL Image to OpenCV format
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # Convert to grayscale
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    
    # Apply thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Remove noise
    denoised = cv2.medianBlur(thresh, 3)
    
    # Convert back to PIL Image
    return Image.fromarray(denoised)

def extract_text_from_image(image_path):
    """Extract text from image using Tesseract OCR"""
    try:
        # Open image
        img = Image.open(image_path)
        
        # Preprocess image
        processed_img = preprocess_image(img)
        
        # Configure Tesseract parameters for Aadhaar card
        custom_config = r'--oem 3 --psm 6 -l eng+hin'
        
        # Extract text
        text = pytesseract.image_to_string(processed_img, config=custom_config)
        
        return text
    except Exception as e:
        print(f"Error in OCR: {e}")
        return ""

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF file"""
    text = ""
    try:
        # Open PDF
        doc = fitz.open(pdf_path)
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            
            # Try to extract text directly (for digital PDFs)
            page_text = page.get_text()
            
            # If no text found, it might be a scanned PDF
            if not page_text.strip():
                # Convert page to image and use OCR
                pix = page.get_pixmap()
                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))
                
                # Preprocess and OCR
                processed_img = preprocess_image(img)
                custom_config = r'--oem 3 --psm 6 -l eng+hin'
                page_text = pytesseract.image_to_string(processed_img, config=custom_config)
            
            text += page_text + "\n"
        
        doc.close()
        return text
    except Exception as e:
        print(f"Error processing PDF: {e}")
        return ""

def extract_aadhaar_details(text):
    """Extract Aadhaar details from text using regex patterns"""
    details = {
        'aadhaar_number': '',
        'name': '',
        'dob': '',
        'gender': '',
        'raw_text': text[:1000]  # Store first 1000 chars for debugging
    }
    
    try:
        # Clean text
        text = text.replace('\n', ' ').replace('\r', ' ')
        
        # Extract Aadhaar Number (12-digit number, often in groups of 4)
        aadhaar_patterns = [
            r'\b\d{4}\s?\d{4}\s?\d{4}\b',  # 4 4 4 format
            r'\b\d{4}\-\d{4}\-\d{4}\b',    # 4-4-4 format
            r'\b\d{12}\b'                   # 12 consecutive digits
        ]
        
        for pattern in aadhaar_patterns:
            matches = re.findall(pattern, text)
            if matches:
                aadhaar = matches[0]
                # Clean up: remove spaces and dashes
                aadhaar_clean = re.sub(r'[-\s]', '', aadhaar)
                if len(aadhaar_clean) == 12 and aadhaar_clean.isdigit():
                    details['aadhaar_number'] = f"{aadhaar_clean[:4]} {aadhaar_clean[4:8]} {aadhaar_clean[8:]}"
                    break
        
        # Extract Name (look for patterns like "Name:", "नाम:", etc.)
        name_patterns = [
            r'(?:Name|NAME|नाम)[:\s]+([A-Z][a-zA-Z\s]{3,})',
            r'To\s+([A-Z][a-zA-Z\s]{3,})',
            r'(\b[A-Z][a-zA-Z]+\s+[A-Z][a-zA-Z]+\b)'
        ]
        
        for pattern in name_patterns:
            matches = re.search(pattern, text, re.IGNORECASE)
            if matches:
                name = matches.group(1).strip()
                if len(name) > 3:  # Basic validation
                    details['name'] = name.title()
                    break
        
        # Extract Date of Birth
        dob_patterns = [
            r'(?:DOB|Date of Birth|जन्म तिथि)[:\s]+(\d{2}[/\-]\d{2}[/\-]\d{4})',
            r'(?:DOB|Date of Birth|जन्म तिथि)[:\s]+(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})',
            r'\b(\d{2}[/\-]\d{2}[/\-]\d{4})\b'
        ]
        
        for pattern in dob_patterns:
            matches = re.search(pattern, text, re.IGNORECASE)
            if matches:
                dob = matches.group(1).strip()
                try:
                    # Try to parse and format date
                    for fmt in ('%d/%m/%Y', '%d-%m-%Y', '%d/%m/%y', '%d-%m-%y'):
                        try:
                            date_obj = datetime.strptime(dob, fmt)
                            details['dob'] = date_obj.strftime('%d/%m/%Y')
                            break
                        except:
                            continue
                except:
                    details['dob'] = dob
        
        # Extract Gender
        gender_patterns = [
            r'(?:Gender|Sex|लिंग)[:\s]+([MF]|Male|Female|पुरुष|महिला)',
            r'\b(Male|Female|M|F|पुरुष|महिला)\b'
        ]
        
        for pattern in gender_patterns:
            matches = re.search(pattern, text, re.IGNORECASE)
            if matches:
                gender = matches.group(1).strip().upper()
                if gender in ['M', 'MALE', 'पुरुष']:
                    details['gender'] = 'Male'
                elif gender in ['F', 'FEMALE', 'महिला']:
                    details['gender'] = 'Female'
                else:
                    details['gender'] = gender
                break
        
        return details
    
    except Exception as e:
        print(f"Error extracting details: {e}")
        return details

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and extraction"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed. Please upload PNG, JPG, or PDF'}), 400
    
    try:
        # Save the uploaded file
        filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filename)
        
        # Extract text based on file type
        if file.filename.lower().endswith('.pdf'):
            extracted_text = extract_text_from_pdf(filename)
        else:
            extracted_text = extract_text_from_image(filename)
        
        # Extract details from text
        details = extract_aadhaar_details(extracted_text)
        
        # Generate preview image for display
        preview_data = None
        if not file.filename.lower().endswith('.pdf'):
            # For images, create base64 preview
            with open(filename, 'rb') as img_file:
                preview_data = base64.b64encode(img_file.read()).decode('utf-8')
        
        # Clean up: remove uploaded file
        try:
            os.remove(filename)
        except:
            pass
        
        # Prepare response
        response_data = {
            'success': True,
            'details': details,
            'preview': preview_data
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"Server error: {e}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/validate/<aadhaar_number>')
def validate_aadhaar(aadhaar_number):
    """Redirect to UIDAI validation portal"""
    # Remove spaces from Aadhaar number
    clean_aadhaar = aadhaar_number.replace(' ', '')
    
    # Note: UIDAI doesn't allow direct parameter passing, but we can return the URL
    validation_url = "https://myaadhaar.uidai.gov.in/check-aadhaar-validity/en"
    
    return jsonify({
        'validation_url': validation_url,
        'aadhaar_number': clean_aadhaar
    })

if __name__ == '__main__':
    # Check if Tesseract is available
    try:
        # Verify file exists first
        if os.path.exists(r'C:\Program Files\Tesseract-OCR\tesseract.exe'):
            version = pytesseract.get_tesseract_version()
            print(f"✓ Tesseract OCR found: {version}")
        else:
            print("Warning: Tesseract executable not found at expected location")
    except Exception as e:
        print(f"Warning: Tesseract OCR issue - {e}")
        print("Please ensure Tesseract is installed at: C:\\Program Files\\Tesseract-OCR\\tesseract.exe")
    
    app.run(debug=False, port=5000)  # Changed debug=False to prevent reloader issues