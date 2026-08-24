import os
import re
import warnings
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
import pandas as pd

# Suppress standard XML parsing notices from EbookLib
warnings.filterwarnings("ignore", category=UserWarning)

EPUB_PATH = "odyssey.epub"
OUTPUT_TXT_DIR = "extracted_books"
OUTPUT_CSV = "wilson_raw_lines.csv"

def extract_and_clean_epub(epub_path):
    if not os.path.exists(epub_path):
        print(f"Error: Could not find '{epub_path}' in the current folder.")
        return

    print("Reading EPUB file...")
    book = epub.read_epub(epub_path)
    os.makedirs(OUTPUT_TXT_DIR, exist_ok=True)
    
    extracted_records = []
    book_counter = 1
    
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            raw_html = item.get_body_content()
            soup = BeautifulSoup(raw_html, 'html.parser')
            
            # Extract plain text while preserving original poetic line breaks
            text_lines = [line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()]
            
            # Detect actual Homeric Book chapters (ignoring front/back matter)
            if len(text_lines) > 150:
                book_filename = f"{OUTPUT_TXT_DIR}/Book_{book_counter:02d}.txt"
                
                with open(book_filename, "w", encoding="utf-8") as f:
                    f.write("\n".join(text_lines))
                
                # Tag line-by-line for structured processing
                for line_idx, line in enumerate(text_lines, start=1):
                    extracted_records.append({
                        "Book_Number": book_counter,
                        "Line_Index": line_idx,
                        "Text": line
                    })
                
                print(f"Extracted: Book {book_counter} ({len(text_lines)} lines) -> {book_filename}")
                book_counter += 1

    # Save master structured dataset
    df = pd.DataFrame(extracted_records)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nExtraction complete! Master dataset saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    extract_and_clean_epub(EPUB_PATH)

