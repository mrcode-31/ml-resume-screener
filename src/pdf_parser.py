import PyPDF2

def extract_text_from_pdf(pdf_file):
    """
    Extracts text from a uploaded PDF file object.
    """
    text = ""
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + " "
    except Exception as e:
        print(f"Error reading PDF: {e}")
    
    # Simple clean up
    text = text.replace('\n', ' ').strip()
    return text
