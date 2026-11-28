"""Generates a publication-quality PDF from FINAL_PROJECT_EVALUATION_JOURNAL.md."""
import os
import re
import subprocess
from pathlib import Path
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / 'docs'
MD_PATH = DOCS / 'FINAL_PROJECT_EVALUATION_JOURNAL.md'
HTML_PATH = DOCS / 'FINAL_PROJECT_EVALUATION_JOURNAL.html'
PDF_PATH = DOCS / 'FINAL_PROJECT_EVALUATION_JOURNAL.pdf'

EDGE_PATH = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
if not os.path.exists(EDGE_PATH):
    EDGE_PATH = r'C:\Program Files\Microsoft\Edge\Application\msedge.exe'


def render_markdown_to_html(md_text):
    # Initialize Markdown parser with GitHub Flavored Markdown (tables, autolinks, strikethrough)
    md = MarkdownIt('commonmark').enable(['table', 'strikethrough'])
    
    # Pre-process math blocks to clean styled HTML representations
    def math_block_sub(match):
        eq = match.group(1).strip()
        # Clean up LaTeX formatting for clean HTML print
        eq_clean = eq.replace(r'\text{', '').replace(r'}', '')
        eq_clean = eq_clean.replace(r'\frac{', '(').replace(r'}{', ') / (').replace(r'}', ')')
        return f'<div class="math-block"><code>{eq_clean}</code></div>'

    def math_inline_sub(match):
        eq = match.group(1).strip()
        eq_clean = eq.replace(r'\text{', '').replace(r'}', '')
        eq_clean = eq_clean.replace(r'\times', 'x')
        return f'<span class="math-inline"><code>{eq_clean}</code></span>'

    text = re.sub(r'\$\$(.+?)\$\$', math_block_sub, md_text, flags=re.DOTALL)
    text = re.sub(r'\$(.+?)\$', math_inline_sub, text)
    
    body_html = md.render(text)
    
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Uttarakhand Wildfire Detection System - Evaluation Journal</title>
<style>
    @page {{
        size: A4;
        margin: 18mm 16mm 18mm 16mm;
        @bottom-right {{
            content: counter(page);
        }}
    }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        font-size: 10.5pt;
        line-height: 1.55;
        color: #24292f;
        background-color: #ffffff;
        margin: 0;
        padding: 0;
    }}
    h1 {{
        font-size: 20pt;
        font-weight: 700;
        color: #0f172a;
        border-bottom: 2px solid #0f172a;
        padding-bottom: 8px;
        margin-top: 0;
        margin-bottom: 12px;
    }}
    h2 {{
        font-size: 14pt;
        font-weight: 600;
        color: #1e293b;
        border-bottom: 1px solid #cbd5e1;
        padding-bottom: 5px;
        margin-top: 22px;
        margin-bottom: 10px;
        page-break-after: avoid;
    }}
    h3 {{
        font-size: 12pt;
        font-weight: 600;
        color: #334155;
        margin-top: 16px;
        margin-bottom: 6px;
        page-break-after: avoid;
    }}
    h4 {{
        font-size: 11pt;
        font-weight: 600;
        color: #475569;
        margin-top: 12px;
        margin-bottom: 4px;
        page-break-after: avoid;
    }}
    p {{
        margin-top: 0;
        margin-bottom: 8px;
    }}
    ul, ol {{
        margin-top: 0;
        margin-bottom: 8px;
        padding-left: 22px;
    }}
    li {{
        margin-bottom: 3px;
    }}
    blockquote {{
        margin: 8px 0;
        padding: 8px 14px;
        color: #334155;
        background-color: #f8fafc;
        border-left: 4px solid #3b82f6;
        border-radius: 2px;
        font-style: italic;
    }}
    hr {{
        border: 0;
        border-top: 1px solid #e2e8f0;
        margin: 16px 0;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        margin: 12px 0;
        font-size: 9.5pt;
        page-break-inside: avoid;
    }}
    th, td {{
        border: 1px solid #cbd5e1;
        padding: 6px 10px;
        text-align: left;
    }}
    th {{
        background-color: #f1f5f9;
        font-weight: 600;
        color: #1e293b;
    }}
    tr:nth-child(even) {{
        background-color: #f8fafc;
    }}
    pre {{
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 4px;
        padding: 10px 12px;
        font-family: "Consolas", "Courier New", monospace;
        font-size: 9pt;
        line-height: 1.45;
        overflow-x: auto;
        margin: 8px 0 12px 0;
        page-break-inside: avoid;
    }}
    code {{
        font-family: "Consolas", "Courier New", monospace;
        font-size: 9pt;
        background-color: #f1f5f9;
        padding: 2px 4px;
        border-radius: 3px;
        color: #0f172a;
    }}
    pre code {{
        background-color: transparent;
        padding: 0;
        border-radius: 0;
    }}
    .math-block {{
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 3px solid #64748b;
        padding: 6px 12px;
        margin: 6px 0 10px 0;
        border-radius: 3px;
        font-size: 10pt;
    }}
    .math-inline code {{
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
    }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    return html


def main():
    if not MD_PATH.exists():
        raise SystemExit(f"Markdown file not found: {MD_PATH}")

    print(f"Reading markdown journal: {MD_PATH}")
    md_text = MD_PATH.read_text(encoding='utf-8')
    
    print("Converting markdown to styled HTML...")
    html_content = render_markdown_to_html(md_text)
    HTML_PATH.write_text(html_content, encoding='utf-8')
    print(f"Saved temporary HTML: {HTML_PATH}")

    print(f"Invoking Microsoft Edge to print PDF: {PDF_PATH}")
    cmd = [
        EDGE_PATH,
        '--headless',
        '--disable-gpu',
        '--no-pdf-header-footer',
        f'--print-to-pdf={PDF_PATH.resolve()}',
        str(HTML_PATH.resolve())
    ]
    
    subprocess.run(cmd, check=True)
    
    if PDF_PATH.exists() and PDF_PATH.stat().st_size > 0:
        size_kb = PDF_PATH.stat().st_size / 1024
        print(f"Successfully generated PDF: {PDF_PATH} ({size_kb:.1f} KB)")
    else:
        raise RuntimeError("PDF generation failed or output file is empty.")

    # Clean up temporary HTML file
    if HTML_PATH.exists():
        HTML_PATH.unlink()
        print("Cleaned up temporary HTML file.")


if __name__ == '__main__':
    main()
