# Universal PDF to JSON Extractor

A **robust and adaptive PDF content extraction system** that converts PDFs into structured JSON.  
The extractor identifies **text, paragraphs, section headers, tables, and charts**, while preserving document hierarchy as much as possible.

---

## Features

- Extracts **text content** with basic formatting
- Detects **section headers** using font size & regex heuristics
- Groups **paragraphs** intelligently
- Extracts **tables** (basic grid-like layouts)
- Extracts **chart data** separately
- Produces a **JSON output** with page-wise structured content


---

## Tech Stack & Modules

- **Python 3.8+**
- **Libraries used:**

  - [`pdfplumber`](https://github.com/jsvine/pdfplumber) → text & table extraction

  - [`pandas`](https://pandas.pydata.org/) → handling and structuring table data

- Standard libraries: `json`, `re`, `argparse`, `pathlib`, `dataclasses`, `typing`

---

## Project Structure

```bash
pdf-to-json-extractor/
│── app.py              # Main script
│── requirements.txt    # Dependencies
│── README.md           # Documentation
│── your_input_pdf.pdf  # input pdf
│── output.json         # JSON otuput file

```

## Strengths

- Works across **different PDF formats** without hardcoding
- Combines **text + table + chart data** in one system
- Produces **structured JSON** → easy for downstream tasks (NLP, search, indexing)
- Lightweight (no heavy ML/DL dependencies)

---

## Weaknesses / Limitations

- Struggles with **scanned PDFs** (no OCR)
- **Complex tables** (merged/rotated cells) may be partially extracted
- **Cannot extract actual chart images/graphics** (only textual chart data)
- May misclassify unusual PDF layouts
- Page headers/footers (e.g., page numbers) may mix into content

---

## Future Enhancements

- Add **OCR support** with `pytesseract` for scanned PDFs
- Improve **table extraction** using `camelot` or deep learning models
- Detect **multi-column layouts** for correct reading order
- Structured **chart/graph extraction** (AI-based parsing)
- Handle/remove **page headers & footers** intelligently

---

## Installation

### 1. Clone the repo

```bash
git clone https://github.com/yourusername/pdf-to-json-extractor.git
cd pdf-to-json-extractor
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate      # On Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the extractor

```bash
python app.py your_pdf_name.pdf
```

## Output Format

```bash
{
"pages": [
{
"page_number": 1,
"content": [

{
"type": "paragraph",
"section": "Introduction",
"sub_section": "Background",
"text": "This is an example paragraph extracted from the PDF..."
},
{
"type": "table",
"section": "Financial Data",
"description": null,
"table_data": [
["Year", "Revenue", "Profit"],
["2022", "$10M", "$2M"],
["2023", "$12M", "$3M"]
]
},
{
"type": "chart",
"section": "Performance Overview",
"Table_data": [
[XLabel, YLabel],
["2022", "$10M"],
["2023", "$12M",]
"description": "Bar chart showing yearly growth..."
}
]
}
]
}
```
