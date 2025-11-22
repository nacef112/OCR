import cv2
import numpy as np
import pytesseract
import gradio as gr
import os

# --- 1. SETUP TESSERACT ---
# In Kaggle/Linux, Tesseract is usually installed at /usr/bin/tesseract
# We don't need to set the path manually like on Windows, but we can force it if needed:
# pytesseract.pytesseract.tesseract_cmd = r'/usr/bin/tesseract' 

# --- 2. HELPER FUNCTIONS ---

def preprocess_image(image, use_threshold, use_denoise):
    """
    Preprocesses the image to make it easier for Tesseract to read.
    """
    # Gradio converts images to RGB, OpenCV uses BGR. Convert it:
    if len(image.shape) == 3:
        img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        img = image

    # Convert to Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Feature: Thresholding (Convert to strictly Black & White)
    if use_threshold:
        # Otsu's method determines the best separation value automatically
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        
    # Feature: Denoising (Remove salt-and-pepper noise)
    if use_denoise:
        gray = cv2.fastNlMeansDenoising(gray, None, 30, 7, 21)
        
    return gray

def save_text_file(text_content):
    """Saves text to a temporary file for downloading"""
    filename = "ocr_result.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(text_content)
    return filename

def ocr_pipeline(image, use_threshold, use_denoise):
    """
    The main logic: Input Image -> Preprocess -> OCR -> Return Text & File
    """
    if image is None:
        return "No image uploaded.", None, None

    try:
        # 1. Preprocess
        processed_img = preprocess_image(image, use_threshold, use_denoise)
        
        # 2. Run OCR
        text = pytesseract.image_to_string(processed_img, lang='eng')
        
        if not text.strip():
            text = "[No text detected. Try adjusting the lighting or settings.]"
            
        # 3. Create Download File
        file_path = save_text_file(text)
        
        return text, processed_img, file_path
        
    except Exception as e:
        return f"Error: {str(e)}", None, None

# --- 3. BUILD THE INTERFACE ---

# CSS to make it look nice
custom_css = """
#output_text {font-family: monospace; font-size: 14px;}
"""

with gr.Blocks(css=custom_css, title="Kaggle OCR Tool") as demo:
    gr.Markdown("# 🔍 Advanced Image OCR (Kaggle Edition)")
    gr.Markdown("Upload an image to extract text. Use the checkboxes to clean up the image before scanning.")
    
    with gr.Row():
        # --- LEFT COLUMN: Inputs ---
        with gr.Column(scale=1):
            input_image = gr.Image(label="Upload Image", type="numpy")
            
            with gr.Group():
                gr.Markdown("### ⚙️ Enhancement Settings")
                chk_threshold = gr.Checkbox(label="Binary Threshold (Best for Docs)", value=True, 
                                          info="Converts image to strict Black & White.")
                chk_denoise = gr.Checkbox(label="Denoise (Slow)", value=False, 
                                        info="Removes grainy noise.")
            
            btn_scan = gr.Button("🚀 Extract Text", variant="primary")

        # --- RIGHT COLUMN: Outputs ---
        with gr.Column(scale=1):
            # Tabs for different views
            with gr.Tabs():
                with gr.TabItem("📝 Extracted Text"):
                    output_text = gr.TextArea(label="Result", lines=15, elem_id="output_text")
                    download_btn = gr.File(label="Download Result (.txt)")
                
                with gr.TabItem("👁️ Debug View"):
                    gr.Markdown("*This is what the OCR engine actually sees:*")
                    output_preview = gr.Image(label="Processed Image", type="numpy", interactive=False)

    # --- 4. CONNECT LOGIC ---
    btn_scan.click(
        fn=ocr_pipeline, 
        inputs=[input_image, chk_threshold, chk_denoise], 
        outputs=[output_text, output_preview, download_btn]
    )

# --- 5. LAUNCH ---
# inline=True makes it show up right inside the Kaggle output area
demo.launch(inline=True, share=True, debug=True)
