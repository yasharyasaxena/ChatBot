from pathlib import Path
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

def pdf_to_markdown(pdf_folder: str, output_folder: str):
    """
    Convert PDFs to Markdown using Docling with OCR and table extraction.

    Args:
        pdf_folder: Path to folder containing PDF files
        output_folder: Path to output folder for Markdown files
    """
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_table_structure = True  # Extract table structures
    pipeline_options.do_ocr = True  # Enable OCR for scanned content
    pipeline_options.images_scale = 2.0  # Higher quality image extraction
    pipeline_options.generate_picture_images = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    pdf_files = list(Path(pdf_folder).glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF files in '{pdf_folder}'")

    for pdf_file in pdf_files:
        try:
            print(f"Processing: {pdf_file.name}")
            result = converter.convert(str(pdf_file))
            markdown_content = result.document.export_to_markdown()

            output_file = output_path / f"{pdf_file.stem}.md"
            output_file.write_text(markdown_content, encoding='utf-8')

            print(f"Converted: {pdf_file.name}")

        except Exception as e:
            print(f"Error processing {pdf_file.name}: {e}")

    print(f"\nConversion complete! Output in '{output_folder}'")


if __name__ == "__main__":
    pdf_folder = r"../docs"
    output_folder = r"../markdown_files"
    pdf_to_markdown(pdf_folder, output_folder)