#!/usr/bin/env python3
"""
Robust Universal PDF Content Extraction System
==============================================

This script provides a universal solution to extract structured content from PDF files
into a hierarchical JSON format. It identifies paragraphs, tables, and chart-related
text while preserving document structure such as sections and sub-sections.

Key Features:
-------------
1. Adaptive PDF parsing using pdfplumber.
2. Intelligent detection of sections and sub-sections using font, style, and content heuristics.
3. Table extraction with multi-strategy approaches and deduplication.
4. Chart data extraction from textual descriptions.
5. Clean JSON output preserving page-level hierarchy and content types.

Dependencies:
-------------
- pdfplumber
- pandas
- Python 3.8+
"""

import json
import re
import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
from collections import Counter
from dataclasses import dataclass

# Import PDF and table processing libraries
try:
    import pdfplumber
    import pandas as pd
except ImportError as e:
    print(f"Error: Missing required library. Please install dependencies:")
    
    sys.exit(1)


@dataclass
class TextBlock:
    """
    Represents a block of text with formatting metadata.

    Attributes:
    -----------
    text : str
        The actual text content of the block.
    bbox : Tuple[float, float, float, float]
        Bounding box coordinates (x0, top, x1, bottom) of the text block on the page.
    font_size : float
        Font size of the text.
    is_bold : bool
        True if the text is bold.
    page_number : int
        Page number where the text appears.
    line_number : int
        Line number within the page.
    """
    text: str
    bbox: Tuple[float, float, float, float]
    font_size: float
    is_bold: bool
    page_number: int
    line_number: int


@dataclass
class DocumentStructure:
    """
    Stores learned patterns and structural information of a document.

    Attributes:
    -----------
    section_patterns : List[str]
        Regex patterns that indicate section headers.
    subsection_patterns : List[str]
        Regex patterns for sub-sections (optional, can be enhanced).
    common_section_words : Set[str]
        Vocabulary of frequently occurring section words.
    typical_font_sizes : Dict[str, float]
        Typical font sizes for body, header, and subheader.
    table_indicators : Set[str]
        Words commonly appearing near tables.
    chart_indicators : Set[str]
        Words commonly associated with charts or graphs.
    """
    section_patterns: List[str]
    subsection_patterns: List[str]
    common_section_words: Set[str]
    typical_font_sizes: Dict[str, float]
    table_indicators: Set[str]
    chart_indicators: Set[str]


class UniversalPDFExtractor:
    """
    A universal PDF extractor that parses any PDF and converts its content
    into structured JSON.

    Methods:
    --------
    extract_content(pdf_path)
        Main method to extract all content from a PDF.
    save_to_json(content, output_path)
        Save extracted content to a JSON file.
    """

    def __init__(self):
        self.document_structure: Optional[DocumentStructure] = None

    # -----------------------------
    # Main content extraction flow
    # -----------------------------
    def extract_content(self, pdf_path: str) -> Dict[str, Any]:
        """
        Extracts content from a PDF file into a structured dictionary.

        Args:
        -----
        pdf_path : str
            Path to the PDF file.

        Returns:
        --------
        Dict[str, Any]
            Extracted content organized by page with content types and hierarchy.
        """
        result = {"pages": []}

        try:
            with pdfplumber.open(pdf_path) as pdf:
                # Phase 1: Analyze structure to learn sections, tables, and font patterns
                self._analyze_document_structure(pdf)

                # Phase 2: Extract structured content page by page
                for page_num, page in enumerate(pdf.pages, 1):
                    page_content = self._extract_page_content(page, page_num)
                    if page_content["content"]:
                        result["pages"].append(page_content)

        except Exception as e:
            raise Exception(f"Error processing PDF: {str(e)}")

        return result

    # -----------------------------
    # Document analysis methods
    # -----------------------------
    def _analyze_document_structure(self, pdf) -> None:
        """
        Analyze a PDF to learn document-specific patterns for sections, tables, and charts.

        - Extracts text blocks with formatting info.
        - Detects potential section headers using heuristics.
        - Extracts table contexts for later identification.
        """
        all_text_blocks = []
        font_sizes = []
        potential_sections = []
        table_contexts = []

        sample_pages = list(pdf.pages[:min(10, len(pdf.pages))])  # Analyze first 10 pages
        for page_num, page in enumerate(sample_pages, 1):
            text_blocks = self._extract_text_blocks_with_format(page, page_num)
            all_text_blocks.extend(text_blocks)

            font_sizes.extend([b.font_size for b in text_blocks if b.font_size > 0])
            potential_sections.extend(self._identify_potential_sections(text_blocks))
            table_contexts.extend(self._extract_tables_with_context(page))

        self.document_structure = self._learn_document_structure(
            all_text_blocks, font_sizes, potential_sections, table_contexts
        )

    def _extract_text_blocks_with_format(self, page, page_num: int) -> List[TextBlock]:
        """
        Extract text blocks from a page, capturing formatting metadata.

        Uses pdfplumber's word extraction and heuristics to detect bold text,
        line breaks, and bounding boxes.

        Returns:
        --------
        List[TextBlock]
        """
        text_blocks = []
        try:
            words = page.extract_words()
            if not words:
                return []

            current_line = []
            current_bbox = None
            current_font_size = 0
            current_bold = False
            line_num = 0

            for word in words:
                word_text = word.get('text', '')
                word_bbox = (word.get('x0', 0), word.get('top', 0),
                             word.get('x1', 0), word.get('bottom', 0))
                word_size = word.get('size', 0)
                font_name = word.get('fontname', '').lower()
                is_bold = any(ind in font_name for ind in ['bold', 'black', 'heavy'])

                # Determine if new line
                if (current_bbox and abs(word_bbox[1] - current_bbox[1]) > word_size * 0.3):
                    if current_line:
                        text_blocks.append(TextBlock(
                            text=' '.join(current_line).strip(),
                            bbox=current_bbox,
                            font_size=current_font_size,
                            is_bold=current_bold,
                            page_number=page_num,
                            line_number=line_num
                        ))
                        line_num += 1

                    current_line = [word_text]
                    current_bbox = word_bbox
                    current_font_size = word_size
                    current_bold = is_bold
                else:
                    current_line.append(word_text)
                    current_bbox = (
                        min(current_bbox[0], word_bbox[0]) if current_bbox else word_bbox[0],
                        min(current_bbox[1], word_bbox[1]) if current_bbox else word_bbox[1],
                        max(current_bbox[2], word_bbox[2]) if current_bbox else word_bbox[2],
                        max(current_bbox[3], word_bbox[3]) if current_bbox else word_bbox[3]
                    )
                    current_font_size = max(current_font_size, word_size)
                    current_bold = current_bold or is_bold

            # Process final line
            if current_line:
                text_blocks.append(TextBlock(
                    text=' '.join(current_line).strip(),
                    bbox=current_bbox,
                    font_size=current_font_size,
                    is_bold=current_bold,
                    page_number=page_num,
                    line_number=line_num
                ))

        except Exception:
            # Fallback: simple text extraction if pdfplumber fails
            text = page.extract_text()
            if text:
                for i, line in enumerate(text.split('\n')):
                    if line.strip():
                        text_blocks.append(TextBlock(
                            text=line.strip(),
                            bbox=(0, 0, page.width, page.height),
                            font_size=12,
                            is_bold=False,
                            page_number=page_num,
                            line_number=i
                        ))
        return text_blocks

    def _identify_potential_sections(self, text_blocks: List[TextBlock]) -> List[str]:
        """
        Heuristically identify potential section headers based on:
        - Font size
        - Boldness
        - Line position
        - Text patterns (numbered sections, title case, all caps)
        - Presence of section keywords (e.g., 'Introduction', 'Summary')
        """
        potential_sections = []
        if not text_blocks:
            return potential_sections

        font_sizes = [b.font_size for b in text_blocks if b.font_size > 0]
        font_threshold = (sum(font_sizes)/len(font_sizes) * 1.1) if font_sizes else 12

        section_keywords = {
            'introduction', 'background', 'overview', 'summary', 'conclusion',
            'methodology', 'analysis', 'results', 'discussion', 'findings',
            'recommendations', 'references', 'appendix', 'abstract'
        }

        for block in text_blocks:
            text = block.text.strip()
            if not text or len(text) < 3:
                continue

            score = 0
            if block.font_size > font_threshold:
                score += 2
            if block.is_bold:
                score += 2
            if 5 <= len(text) <= 100:
                score += 1
            if text.isupper() and len(text) > 5:
                score += 2
            elif text.istitle():
                score += 1
            if block.bbox and block.bbox[0] < 100:
                score += 1
            if re.match(r'^\d+\.?\s+[A-Z]', text):
                score += 3
            if any(word in text.lower() for word in section_keywords):
                score += 2

            if score >= 4:
                potential_sections.append(text)

        return potential_sections

    # -----------------------------
    # Table extraction methods
    # -----------------------------
    def _extract_tables_with_context(self, page) -> List[Dict]:
        """
        Extract tables along with contextual hints from the page.

        Returns:
        --------
        List[Dict]: Each dict contains table data, context, and page number.
        """
        tables_with_context = []
        try:
            tables = page.extract_tables()
            for table in tables or []:
                if self._is_valid_table_structure(table):
                    context = self._get_table_context(page, table)
                    tables_with_context.append({
                        'table': table,
                        'context': context,
                        'page': page.page_number
                    })
        except Exception:
            pass
        return tables_with_context

    def _is_valid_table_structure(self, table: List[List]) -> bool:
        """Validate table based on row/column consistency and non-empty cells."""
        if not table or len(table) < 2:
            return False
        non_empty_rows = [row for row in table if any(str(cell).strip() for cell in row)]
        if len(non_empty_rows) < 2:
            return False
        col_counts = [len(row) for row in non_empty_rows]
        most_common_cols = Counter(col_counts).most_common(1)[0][0]
        consistent_rows = sum(1 for count in col_counts if abs(count - most_common_cols) <= 1)
        return consistent_rows / len(col_counts) >= 0.7

    def _get_table_context(self, page, table) -> str:
        """Get context around a table by analyzing nearby lines for keywords."""
        page_text = page.extract_text() or ""
        lines = page_text.split('\n')
        context_keywords = []
        for line in lines[:20]:
            if any(word in line.lower() for word in ['table', 'data', 'summary', 'analysis']):
                context_keywords.append(line.strip())
        return ' '.join(context_keywords[:3]) if context_keywords else ""

    # -----------------------------
    # Learning document structure
    # -----------------------------
    def _learn_document_structure(self, text_blocks: List[TextBlock],
                                  font_sizes: List[float],
                                  potential_sections: List[str],
                                  table_contexts: List[Dict]) -> DocumentStructure:
        """
        Learn document-specific patterns for sections, tables, and charts.

        Returns:
        --------
        DocumentStructure
        """
        body_font = sorted(font_sizes)[len(font_sizes)//2] if font_sizes else 12
        header_font = max(font_sizes) if font_sizes else body_font*1.2
        typical_font_sizes = {'body': body_font, 'header': header_font, 'subheader': body_font*1.1}

        section_patterns = self._extract_section_patterns(potential_sections)
        section_words = set()
        for section in potential_sections:
            section_words.update(re.findall(r'\b[a-zA-Z]{3,}\b', section.lower()))
        table_indicators = set()
        for ctx in table_contexts:
            table_indicators.update(re.findall(r'\b[a-zA-Z]{3,}\b', ctx.get('context', '').lower()))
        chart_indicators = {'chart', 'graph', 'figure', 'plot', 'diagram', 'visualization',
                            'trend', 'growth', 'performance', 'comparison', 'distribution'}

        return DocumentStructure(
            section_patterns=section_patterns,
            subsection_patterns=[],
            common_section_words=section_words,
            typical_font_sizes=typical_font_sizes,
            table_indicators=table_indicators,
            chart_indicators=chart_indicators
        )

    def _extract_section_patterns(self, sections: List[str]) -> List[str]:
        """Generate regex patterns for section headers based on analysis."""
        patterns = []
        for section in sections:
            if re.match(r'^\d+\.?\d*\s+', section):
                patterns.append(r'^\d+\.?\d*\s+[A-Za-z]')
            elif section.isupper() and len(section) > 5:
                patterns.append(r'^[A-Z\s&]{6,50}$')
            elif re.match(r'^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*:?$', section):
                patterns.append(r'^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*:?$')
        patterns.extend([
            r'^\d+\.\s+[A-Z]', 
            r'^Chapter\s+\d+',  
            r'^Part\s+[IVX]+',  
            r'^[A-Z][A-Z\s]{4,}$',  
        ])
        return list(set(patterns))

    # -----------------------------
    # Page-level content extraction
    # -----------------------------
    def _extract_page_content(self, page, page_num: int) -> Dict[str, Any]:
        """Extract structured content from a single page."""
        page_content = {"page_number": page_num, "content": []}
        text_blocks = self._extract_text_blocks_with_format(page, page_num)
        tables = self._extract_adaptive_tables(page)
        page_content["content"].extend(tables)
        text_content = self._process_text_blocks_adaptive(text_blocks, tables)
        page_content["content"].extend(text_content)
        return page_content

   

    
    def _extract_adaptive_tables(self, page) -> List[Dict]:
        """
        Extract tables from a page using multiple adaptive strategies.

        Args:
            page: PDF page object supporting table extraction.

        Returns:
            List of dictionaries, each containing:
            - type: "table"
            - section: inferred section name
            - description: optional table description
            - table_data: cleaned table as 2D list
        """
        tables_content = []
        
        try:
            # Different strategies for table extraction
            strategies = [
                {"vertical_strategy": "lines", "horizontal_strategy": "lines"},
                {"vertical_strategy": "text", "horizontal_strategy": "text"},
                {"vertical_strategy": "lines_strict", "horizontal_strategy": "lines_strict"},
            ]
            
            all_tables = []
            for strategy in strategies:
                try:
                    tables = page.extract_tables(table_settings=strategy)
                    all_tables.extend(tables or [])
                except:
                    continue
            
            # Remove duplicates and select best tables
            unique_tables = self._deduplicate_tables(all_tables)
            
            for table in unique_tables:
                if self._is_valid_table_structure(table):
                    cleaned_table = self._clean_table_adaptive(table)
                    if cleaned_table:
                        section = self._infer_section_from_context(page, table)
                        
                        tables_content.append({
                            "type": "table",
                            "section": section,
                            "description": None,
                            "table_data": cleaned_table
                        })
        
        except Exception:
            pass
        
        return tables_content

    def _deduplicate_tables(self, tables: List[List[List]]) -> List[List[List]]:
        """
        Remove duplicate tables extracted via different strategies.

        Args:
            tables: List of tables (each a 2D list of cells)

        Returns:
            List of unique tables.
        """
        if not tables:
            return []
        
        unique_tables = []
        for table in tables:
            if not table:
                continue
            
            signature = self._create_table_signature(table)
            
            is_duplicate = False
            for existing_table in unique_tables:
                existing_signature = self._create_table_signature(existing_table)
                if self._tables_similar(signature, existing_signature):
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_tables.append(table)
        
        return unique_tables

    def _create_table_signature(self, table: List[List]) -> str:
        """
        Generate a signature string for table comparison.

        Args:
            table: 2D list representing a table.

        Returns:
            Signature string combining dimensions and sample cell content.
        """
        if not table:
            return ""
        
        signature_parts = [f"{len(table)}x{len(table[0])}"]
        
        for i, row in enumerate(table[:3]):
            for j, cell in enumerate(row[:3]):
                if cell:
                    signature_parts.append(str(cell)[:10])
        
        return "|".join(signature_parts)

    def _tables_similar(self, sig1: str, sig2: str) -> bool:
        """
        Determine if two table signatures indicate similar tables.

        Args:
            sig1: First table signature
            sig2: Second table signature

        Returns:
            True if similar, False otherwise.
        """
        if not sig1 or not sig2:
            return False
        
        parts1 = sig1.split("|")
        parts2 = sig2.split("|")
        
        # Must have same dimensions
        if parts1[0] != parts2[0]:
            return False
        
        common_parts = set(parts1) & set(parts2)
        similarity = len(common_parts) / max(len(parts1), len(parts2))
        
        return similarity > 0.5

    def _clean_table_adaptive(self, table: List[List]) -> List[List]:
        """
        Clean table data by removing empty rows/columns and artifacts.

        Args:
            table: Raw 2D list of table cells

        Returns:
            Cleaned 2D list with consistent columns and meaningful data
        """
        if not table:
            return []
        
        cleaned = []
        for row in table:
            if any(cell and str(cell).strip() for cell in row):
                cleaned_row = []
                for cell in row:
                    cell_str = str(cell).strip() if cell else ""
                    cell_str = re.sub(r'\s+', ' ', cell_str)
                    cell_str = re.sub(r'^[|]+|[|]+$', '', cell_str)
                    cleaned_row.append(cell_str)
                cleaned.append(cleaned_row)
        
        if not cleaned:
            return []
        
        max_cols = max(len(row) for row in cleaned)
        for row in cleaned:
            while len(row) < max_cols:
                row.append("")
        
        # Remove mostly empty columns
        col_scores = [
            sum(1 for row in cleaned if col_idx < len(row) and row[col_idx]) / len(cleaned)
            for col_idx in range(max_cols)
        ]
        good_columns = [i for i, score in enumerate(col_scores) if score >= 0.3]
        
        if good_columns:
            cleaned = [[row[i] if i < len(row) else "" for i in good_columns] for row in cleaned]
        
        return cleaned if len(cleaned) > 1 else []

    def _infer_section_from_context(self, page, table) -> Optional[str]:
        """
        Attempt to infer section name for a table based on page text.

        Args:
            page: PDF page object
            table: Table data (2D list)

        Returns:
            Section name as string, or None if not found.
        """
        if not self.document_structure:
            return None
        
        page_text = page.extract_text() or ""
        lines = page_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            for pattern in self.document_structure.section_patterns:
                if re.match(pattern, line):
                    return line
            
            line_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', line.lower()))
            if line_words & self.document_structure.common_section_words:
                if 5 <= len(line) <= 100:
                    return line
        
        return None

    # ---------------- Text Block Processing ----------------

    def _process_text_blocks_adaptive(self, text_blocks: List[Any], 
                                      existing_tables: List[Dict]) -> List[Dict]:
        """
        Convert raw text blocks into structured content using learned patterns.

        Args:
            text_blocks: List of TextBlock objects
            existing_tables: Previously extracted tables

        Returns:
            List of structured content dictionaries with type, section, and text.
        """
        content = []
        current_section = None
        current_subsection = None
        
        paragraphs = self._group_text_blocks_into_paragraphs(text_blocks)
        
        for paragraph in paragraphs:
            if not paragraph.strip():
                continue
            
            section_info = self._classify_text_block(paragraph, text_blocks)
            
            if section_info['type'] == 'section':
                current_section = paragraph.strip()
                continue
            elif section_info['type'] == 'subsection':
                current_subsection = paragraph.strip()
                continue
            
            if self._is_likely_table_content(paragraph):
                continue
            
            content_type = self._classify_content_type(paragraph)
            
            content_item = {
                "type": content_type,
                "section": current_section,
                "sub_section": current_subsection,
                "text": paragraph.strip()
            }
            
            if content_type == "chart":
                chart_data = self._extract_chart_data_adaptive(paragraph)
                content_item["table_data"] = chart_data
                content_item["description"] = paragraph[:200] + "..." if len(paragraph) > 200 else paragraph
            
            content.append(content_item)
        
        return content

    def _group_text_blocks_into_paragraphs(self, text_blocks: List[Any]) -> List[str]:
        """
        Combine individual text blocks into logical paragraphs.

        Args:
            text_blocks: List of TextBlock objects

        Returns:
            List of paragraph strings.
        """
        if not text_blocks:
            return []
        
        paragraphs = []
        current_paragraph = []
        last_y = None
        
        for block in text_blocks:
            current_y = block.bbox[1] if block.bbox else 0
            
            if last_y is not None and abs(current_y - last_y) > block.font_size * 1.5:
                if current_paragraph:
                    paragraphs.append(' '.join(current_paragraph))
                    current_paragraph = []
            
            current_paragraph.append(block.text)
            last_y = current_y
        
        if current_paragraph:
            paragraphs.append(' '.join(current_paragraph))
        
        return paragraphs

    def _classify_text_block(self, text: str, text_blocks: List[Any]) -> Dict[str, str]:
        """
        Determine if a text block is a section, subsection, or regular content.

        Args:
            text: Text string
            text_blocks: List of TextBlock objects for font/format info

        Returns:
            Dictionary with key 'type': 'section', 'subsection', or 'content'
        """
        if not self.document_structure:
            return {'type': 'content'}
        
        text_strip = text.strip()
        block_info = next((b for b in text_blocks if b.text in text), None)
        score = 0
        
        # Section pattern matching
        for pattern in self.document_structure.section_patterns:
            if re.match(pattern, text_strip):
                score += 3
                break
        
        # Font size and bold
        if block_info:
            if block_info.font_size > self.document_structure.typical_font_sizes['body'] * 1.2:
                score += 2
            if block_info.is_bold:
                score += 2
        
        # Length & capitalization heuristics
        if 5 <= len(text_strip) <= 100:
            score += 1
        if text_strip.isupper() and len(text_strip) > 5:
            score += 2
        elif text_strip.istitle():
            score += 1
        
        text_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', text_strip.lower()))
        if text_words & self.document_structure.common_section_words:
            score += 1
        
        if score >= 4:
            return {'type': 'section'}
        elif score >= 2:
            return {'type': 'subsection'}
        else:
            return {'type': 'content'}

    def _is_likely_table_content(self, text: str) -> bool:
        """
        Heuristics to detect if a text block is from a table.

        Args:
            text: Text string

        Returns:
            True if likely table content, False otherwise.
        """
        lines = text.split('\n')
        
        if len(lines) > 3:
            short_lines_with_numbers = sum(
                1 for line in lines if len(line.split()) <= 5 and re.search(r'\d', line)
            )
            if short_lines_with_numbers >= len(lines) * 0.6:
                return True
        
        numbers = re.findall(r'\d+\.?\d*', text)
        if len(numbers) / max(len(text.split()), 1) > 0.3:
            return True
        
        return False

    def _classify_content_type(self, text: str) -> str:
        """
        Classify content type: paragraph or chart description.

        Args:
            text: Text string

        Returns:
            "paragraph" or "chart"
        """
        if not self.document_structure:
            return "paragraph"
        
        text_lower = text.lower()
        chart_score = sum(1 for ind in self.document_structure.chart_indicators if ind in text_lower)
        
        numbers = re.findall(r'\d+\.?\d*%?', text)
        if len(numbers) >= 3:
            chart_score += 1
        
        comparison_words = ['increased', 'decreased', 'higher', 'lower', 'compared', 'versus']
        if any(word in text_lower for word in comparison_words):
            chart_score += 1
        
        return "chart" if chart_score >= 2 else "paragraph"

    def _extract_chart_data_adaptive(self, text: str) -> List[List[str]]:
        """
        Extract structured data from textual chart description.

        Args:
            text: Text containing chart description

        Returns:
            2D list of extracted data points
        """
        data_points = []

        percentage_matches = re.findall(r'([^0-9.%-]{3,}?)\s*[:\-]?\s*(\d+\.?\d*%)', text)
        for label, value in percentage_matches:
            clean_label = re.sub(r'[^\w\s]', ' ', label).strip()
            if clean_label and len(clean_label) > 2:
                data_points.append([clean_label, value])

        currency_matches = re.findall(r'([^0-9$₹€£,.-]{3,}?)\s*[:\-]?\s*([$₹€£]?[\d,]+\.?\d*[MBK]?)', text)
        for label, value in currency_matches:
            clean_label = re.sub(r'[^\w\s]', ' ', label).strip()
            if clean_label and len(clean_label) > 2:
                data_points.append([clean_label, value])

        year_matches = re.findall(r'(\d{4})\s*[:\-]?\s*([^0-9]*\d+[^0-9]*)', text)
        for year, value in year_matches:
            clean_value = re.sub(r'[^\d.,%-]', '', value).strip()
            if clean_value:
                data_points.append([year, clean_value])

        if not data_points:
            number_sequences = re.findall(r'\b\d+(?:\.\d+)?(?:%|[MBK])?\b', text)
            if len(number_sequences) >= 2:
                data_points = [["Values", ", ".join(number_sequences[:10])]]

        return data_points if data_points else [["Description", text[:100]]]

    def save_to_json(self, content: Dict[str, Any], output_path: str) -> None:
        """
        Save structured content to a JSON file.

        Args:
            content: Structured content dictionary
            output_path: Path to save JSON file
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(content, f, indent=2, ensure_ascii=False)
            print(f"Content successfully saved to {output_path}")
        except Exception as e:
            raise Exception(f"Error saving JSON file: {str(e)}")


# ---------------- Main Function ----------------

def main():
    """
    Command-line entry point for PDF extraction.
    Parses arguments, extracts content, prints statistics, and saves JSON output.
    """
    parser = argparse.ArgumentParser(description="Universal PDF content extraction to structured JSON")
    parser.add_argument("input_pdf", help="Path to input PDF file")
    parser.add_argument("output_json", nargs='?', help="Path to output JSON file (optional, defaults to input_name.json)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose output")
    
    args = parser.parse_args()
    input_path = Path(args.input_pdf)
    if not input_path.exists():
        print(f"Error: Input file '{args.input_pdf}' not found")
        sys.exit(1)
    
    output_path = args.output_json or input_path.with_suffix('.json')
    
    extractor = UniversalPDFExtractor()
    
    try:
        print(f"Processing PDF: {input_path}")
        content = extractor.extract_content(str(input_path))  # Assume extract_content exists
        
        # Compute statistics
        total_items = sum(len(page['content']) for page in content['pages'])
        content_types = {'paragraph': 0, 'table': 0, 'chart': 0}
        sections = set()
        for page in content['pages']:
            for item in page['content']:
                content_type = item.get('type', 'unknown')
                content_types[content_type] = content_types.get(content_type, 0) + 1
                if item.get('section'):
                    sections.add(item['section'])
        
        print(f"Total content items: {total_items}")
        for content_type, count in content_types.items():
            percentage = (count / total_items) * 100 if total_items > 0 else 0
            print(f"  {content_type.title()}: {count} ({percentage:.1f}%)")
        
        print(f"Sections identified: {len(sections)}")
        if args.verbose:
            for section in sorted(sections):
                print(f"  • {section}")
        
        extractor.save_to_json(content, str(output_path))
    
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()