# -*- coding: utf-8 -*-
"""
PDF Summarizer - Powered by AWS Bedrock (Claude 3)
Extracts text from PDFs and generates AI summaries using AWS services.

AWS Services:
  - AWS Bedrock (Claude 3): Core summarization
  - AWS Textract: OCR fallback for scanned/image PDFs
  - AWS S3: Temporary storage when Textract async is needed (large scanned PDFs)

Text extraction fallback chain:
  1. PyPDF2       - fast, free, works for standard text-based PDFs
  2. pdfplumber   - better for multi-column and complex layouts
  3. AWS Textract - OCR for scanned/image-based PDFs
"""

import io
import json
import time
import uuid
import warnings
import boto3
import gradio as gr
from botocore.exceptions import ClientError, NoCredentialsError

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# PDFSummarizer class
# ---------------------------------------------------------------------------

class PDFSummarizer:
    """Handles PDF text extraction and AWS Bedrock summarization."""

    MODELS = {
        "Claude 3 Haiku (Fast)": "anthropic.claude-3-haiku-20240307-v1:0",
        "Claude 3 Sonnet (Quality)": "anthropic.claude-3-sonnet-20240229-v1:0",
    }

    SUMMARY_PROMPTS = {
        "Brief": (
            "You are a professional document summarizer. "
            "Provide a concise 2-3 paragraph executive summary of the document. "
            "Focus on the most important ideas, conclusions, and takeaways."
        ),
        "Detailed": (
            "You are a professional document analyst. "
            "Provide a comprehensive, section-by-section summary of the document. "
            "Cover all major topics, arguments, data points, and conclusions in detail."
        ),
        "Bullet Points": (
            "You are a professional document analyst. "
            "Extract and present all key points, findings, arguments, and conclusions "
            "as a structured, hierarchical bullet-point list. Be thorough but concise for each point."
        ),
    }

    # Character thresholds (1 token ≈ 4 chars)
    MAX_SINGLE_CALL_CHARS = 360_000   # ~90K tokens — fits in one Bedrock call
    CHUNK_SIZE_CHARS = 320_000        # ~80K tokens per chunk
    CHUNK_OVERLAP_CHARS = 8_000       # ~2K token overlap between chunks

    def __init__(self, region: str = "us-east-1"):
        self.region = region
        self.bedrock = boto3.client("bedrock-runtime", region_name=region)
        self.textract = boto3.client("textract", region_name=region)
        self.s3 = boto3.client("s3", region_name=region)

    # ------------------------------------------------------------------
    # Text extraction
    # ------------------------------------------------------------------

    def extract_text(self, pdf_bytes: bytes) -> tuple[str, str]:
        """
        Extract text from PDF bytes using a fallback chain.
        Returns (text, method_name) where method_name describes what worked.
        """
        # Layer 1: PyPDF2
        text = self._extract_with_pypdf2(pdf_bytes)
        if len(text.strip()) > 100:
            return text, "PyPDF2"

        # Layer 2: pdfplumber (better for complex layouts)
        text = self._extract_with_pdfplumber(pdf_bytes)
        if len(text.strip()) > 100:
            return text, "pdfplumber"

        # Layer 3: AWS Textract (handles scanned/image PDFs)
        text = self._extract_with_textract(pdf_bytes)
        if text.strip():
            return text, "AWS Textract"

        return "", "none"

    def _extract_with_pypdf2(self, pdf_bytes: bytes) -> str:
        """Extract text page-by-page using PyPDF2."""
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
            pages = []
            for page in reader.pages:
                page_text = page.extract_text() or ""
                pages.append(page_text)
            return "\n\n--- Page Break ---\n\n".join(pages)
        except Exception:
            return ""

    def _extract_with_pdfplumber(self, pdf_bytes: bytes) -> str:
        """Extract text using pdfplumber (handles multi-column layouts better)."""
        try:
            import pdfplumber
            pages = []
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    pages.append(page_text)
            return "\n\n--- Page Break ---\n\n".join(pages)
        except ImportError:
            return ""
        except Exception:
            return ""

    def _extract_with_textract(self, pdf_bytes: bytes) -> str:
        """
        Extract text using AWS Textract.
        Uses synchronous API for files < 5MB, asynchronous (via S3) for larger files.
        """
        try:
            size_mb = len(pdf_bytes) / (1024 * 1024)

            if size_mb < 5:
                # Synchronous path
                response = self.textract.detect_document_text(
                    Document={"Bytes": pdf_bytes}
                )
                lines = [
                    block["Text"]
                    for block in response.get("Blocks", [])
                    if block.get("BlockType") == "LINE"
                ]
                return "\n".join(lines)
            else:
                # Asynchronous path via S3
                return self._textract_async(pdf_bytes)

        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code == "AccessDeniedException":
                raise RuntimeError(
                    "AWS Textract access denied. Add 'textract:DetectDocumentText' to your IAM permissions."
                ) from e
            raise

    def _textract_async(self, pdf_bytes: bytes) -> str:
        """Handle large PDFs via Textract async API with a temporary S3 bucket."""
        bucket_name = f"pdf-summarizer-temp-{uuid.uuid4().hex[:8]}"
        object_key = f"temp_{uuid.uuid4().hex}.pdf"

        try:
            # Create temp bucket and upload
            self.s3.create_bucket(Bucket=bucket_name)
            self.s3.put_object(Bucket=bucket_name, Key=object_key, Body=pdf_bytes)

            # Start async Textract job
            job_response = self.textract.start_document_text_detection(
                DocumentLocation={"S3Object": {"Bucket": bucket_name, "Name": object_key}}
            )
            job_id = job_response["JobId"]

            # Poll until complete (max 5 minutes)
            for _ in range(60):
                result = self.textract.get_document_text_detection(JobId=job_id)
                status = result["JobStatus"]
                if status == "SUCCEEDED":
                    break
                if status == "FAILED":
                    raise RuntimeError("AWS Textract job failed.")
                time.sleep(5)

            # Collect all pages
            lines = []
            next_token = None
            while True:
                kwargs = {"JobId": job_id}
                if next_token:
                    kwargs["NextToken"] = next_token
                page_result = self.textract.get_document_text_detection(**kwargs)
                for block in page_result.get("Blocks", []):
                    if block.get("BlockType") == "LINE":
                        lines.append(block["Text"])
                next_token = page_result.get("NextToken")
                if not next_token:
                    break

            return "\n".join(lines)

        finally:
            # Always clean up S3 resources
            try:
                self.s3.delete_object(Bucket=bucket_name, Key=object_key)
                self.s3.delete_bucket(Bucket=bucket_name)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------

    def chunk_text(self, text: str) -> list[str]:
        """
        Split text into overlapping chunks using paragraph-boundary-aware splitting.
        Prevents context loss at boundaries with an 8K-char overlap.
        """
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.CHUNK_SIZE_CHARS
            chunk = text[start:end]

            # Try to break at a paragraph boundary rather than mid-sentence
            if end < len(text):
                last_para = chunk.rfind("\n\n")
                if last_para > self.CHUNK_SIZE_CHARS * 0.8:
                    chunk = chunk[:last_para]

            chunks.append(chunk)
            start += len(chunk) - self.CHUNK_OVERLAP_CHARS

        return chunks

    # ------------------------------------------------------------------
    # Summarization
    # ------------------------------------------------------------------

    def summarize(self, text: str, summary_type: str, model_key: str) -> str:
        """
        Main summarization entry point. Automatically uses chunking for large documents.
        """
        model_id = self.MODELS[model_key]

        if len(text) <= self.MAX_SINGLE_CALL_CHARS:
            # Common case: fits in a single Bedrock call
            return self._invoke_bedrock(text, summary_type, model_id)

        # Large document: chunk → summarize each → synthesize
        chunks = self.chunk_text(text)
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            context_note = f"This is part {i + 1} of {len(chunks)} of the document."
            chunk_summary = self._invoke_bedrock(
                chunk, "Brief", model_id, extra_context=context_note
            )
            chunk_summaries.append(chunk_summary)

        # Final synthesis call
        combined = "\n\n---\n\n".join(chunk_summaries)
        synthesis_prompt = (
            f"The following are summaries of sequential parts of a long document. "
            f"Synthesize them into a single coherent summary using the '{summary_type}' format:\n\n"
            f"{combined}"
        )
        return self._invoke_bedrock(synthesis_prompt, summary_type, model_id, is_synthesis=True)

    def _invoke_bedrock(
        self,
        text: str,
        summary_type: str,
        model_id: str,
        extra_context: str = "",
        is_synthesis: bool = False,
    ) -> str:
        """Call Claude on AWS Bedrock using the Messages API."""
        system_prompt = self.SUMMARY_PROMPTS[summary_type]
        if extra_context:
            system_prompt += f"\n\nNote: {extra_context}"

        if is_synthesis:
            user_message = text  # synthesis prompt is already formatted
        else:
            user_message = f"Please summarize the following document:\n\n{text}"

        request_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 4096,
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": user_message}
            ],
        }

        response = self.bedrock.invoke_model(
            modelId=model_id,
            body=json.dumps(request_body),
            contentType="application/json",
            accept="application/json",
        )

        result = json.loads(response["body"].read())
        return result["content"][0]["text"]


# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
/* ── Base ── */
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    background: #f0f4ff !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

/* ── Hero header ── */
.hero {
    background: linear-gradient(135deg, #4338ca 0%, #6d28d9 50%, #7c3aed 100%);
    border-radius: 20px;
    padding: 52px 40px 44px;
    margin-bottom: 24px;
    text-align: center;
    box-shadow: 0 24px 64px rgba(99, 102, 241, 0.35);
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: rgba(255,255,255,0.06);
    border-radius: 50%;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -80px; left: -40px;
    width: 280px; height: 280px;
    background: rgba(255,255,255,0.04);
    border-radius: 50%;
}
.hero h1 {
    color: #ffffff;
    font-size: 2.6rem;
    font-weight: 800;
    margin: 0 0 10px;
    letter-spacing: -0.5px;
    position: relative; z-index: 1;
}
.hero p {
    color: rgba(255,255,255,0.82);
    font-size: 1.05rem;
    margin: 0;
    position: relative; z-index: 1;
}
.hero .badges {
    margin-top: 18px;
    display: flex;
    gap: 10px;
    justify-content: center;
    flex-wrap: wrap;
    position: relative; z-index: 1;
}
.hero .badge {
    background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.3);
    color: white;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}

/* ── Cards ── */
.card {
    background: #ffffff;
    border-radius: 18px;
    padding: 24px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06), 0 8px 32px rgba(0,0,0,0.04);
    border: 1px solid #e8edf5;
    margin-bottom: 16px;
}

/* ── Section label ── */
.section-label {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #6d28d9;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 6px;
}

/* ── Upload area ── */
.upload-zone .wrap {
    border: 2.5px dashed #c4b5fd !important;
    border-radius: 16px !important;
    background: linear-gradient(135deg, #f5f3ff 0%, #ede9fe 100%) !important;
    min-height: 130px !important;
    transition: all 0.25s ease !important;
}
.upload-zone .wrap:hover {
    border-color: #7c3aed !important;
    background: linear-gradient(135deg, #ede9fe 0%, #ddd6fe 100%) !important;
    box-shadow: 0 0 0 4px rgba(124, 58, 237, 0.1) !important;
}
.upload-zone .wrap .icon {
    color: #7c3aed !important;
}

/* ── Summarize button ── */
.summarize-btn button {
    background: linear-gradient(135deg, #4338ca 0%, #7c3aed 100%) !important;
    border: none !important;
    border-radius: 14px !important;
    color: white !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    padding: 16px !important;
    width: 100% !important;
    box-shadow: 0 6px 24px rgba(99, 102, 241, 0.45) !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.02em !important;
}
.summarize-btn button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 32px rgba(99, 102, 241, 0.55) !important;
}
.summarize-btn button:active {
    transform: translateY(0px) !important;
}

/* ── Output textbox ── */
.output-text textarea {
    font-size: 0.95rem !important;
    line-height: 1.75 !important;
    color: #1e293b !important;
    border-radius: 12px !important;
    border: 1.5px solid #e8edf5 !important;
    padding: 18px !important;
    background: #fafbff !important;
}
.output-text textarea:focus {
    border-color: #7c3aed !important;
    box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.12) !important;
}

/* ── Stats bar ── */
.stats-text textarea {
    font-size: 0.8rem !important;
    color: #6d7a8e !important;
    background: #f8fafc !important;
    border-radius: 10px !important;
    border: 1px solid #e8edf5 !important;
    padding: 10px 14px !important;
    font-family: 'SF Mono', 'Fira Code', monospace !important;
}

/* ── Settings sidebar ── */
.settings-panel {
    background: #ffffff;
    border-radius: 18px;
    padding: 24px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06), 0 8px 32px rgba(0,0,0,0.04);
    border: 1px solid #e8edf5;
    height: fit-content;
    position: sticky;
    top: 16px;
}
.settings-panel .gradio-radio label {
    border-radius: 10px !important;
    border: 1.5px solid #e2e8f0 !important;
    padding: 9px 14px !important;
    margin: 3px 0 !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
    font-size: 0.88rem !important;
}
.settings-panel .gradio-radio label:hover {
    border-color: #7c3aed !important;
    background: #f5f3ff !important;
    color: #4338ca !important;
}
.settings-panel .gradio-radio label.selected {
    border-color: #7c3aed !important;
    background: #f5f3ff !important;
    color: #4338ca !important;
    font-weight: 600 !important;
}

/* ── Tabs ── */
.tabs-area .tab-nav button {
    border-radius: 10px 10px 0 0 !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 10px 20px !important;
    color: #64748b !important;
    border-bottom: none !important;
}
.tabs-area .tab-nav button.selected {
    color: #4338ca !important;
    border-bottom: 2px solid #4338ca !important;
}

/* ── Info box (bottom) ── */
.info-box {
    background: linear-gradient(135deg, #f5f3ff, #ede9fe);
    border: 1px solid #ddd6fe;
    border-radius: 14px;
    padding: 18px 22px;
    margin-top: 8px;
    font-size: 0.83rem;
    color: #4c1d95;
    line-height: 1.8;
}
.info-box strong { color: #4338ca; }

/* ── Divider ── */
.divider {
    height: 1px;
    background: linear-gradient(to right, transparent, #e2e8f0, transparent);
    margin: 18px 0;
}
"""


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def create_interface(summarizer: PDFSummarizer):
    """Create a polished Gradio interface for the PDF Summarizer."""

    def process_pdf(pdf_file, summary_type, model_choice):
        """Main handler for the Summarize button."""
        if pdf_file is None:
            return "Please upload a PDF file first.", "", ""

        try:
            with open(pdf_file, "rb") as f:
                pdf_bytes = f.read()

            file_size_mb = len(pdf_bytes) / (1024 * 1024)
            if file_size_mb > 50:
                return (
                    f"File too large ({file_size_mb:.1f} MB). "
                    "Please split the PDF into smaller parts (under 50 MB) and try again.",
                    "", ""
                )

            # Extract text
            text, extraction_method = summarizer.extract_text(pdf_bytes)

            if not text.strip():
                return (
                    "Could not extract any text from this PDF. "
                    "It may be heavily encrypted or in an unsupported format.",
                    "", ""
                )

            word_count = len(text.split())
            page_count = text.count("--- Page Break ---") + 1
            char_count = len(text)

            # Summarize via AWS Bedrock
            summary = summarizer.summarize(text, summary_type, model_choice)

            stats = (
                f"  Extraction: {extraction_method}   |   "
                f"Words: {word_count:,}   |   "
                f"Pages: ~{page_count}   |   "
                f"Chars: {char_count:,}   |   "
                f"Model: {model_choice}   |   "
                f"Mode: {summary_type}"
            )

            text_preview = text[:3000] + ("...\n\n[Truncated — showing first 3,000 characters]" if len(text) > 3000 else "")
            return summary, stats, text_preview

        except NoCredentialsError:
            return (
                "AWS credentials not found.\n\n"
                "Run  aws configure  in your terminal and enter your Access Key ID and Secret Access Key.",
                "", ""
            )
        except ClientError as e:
            code = e.response["Error"]["Code"]
            msg = e.response["Error"]["Message"]
            if code == "AccessDeniedException":
                return (
                    f"AWS access denied.\n\n"
                    f"Make sure your IAM user has the 'bedrock:InvokeModel' permission "
                    f"and that Claude model access is enabled in the Bedrock console.\n\nDetails: {msg}",
                    "", ""
                )
            elif code == "ThrottlingException":
                return "AWS is rate-limiting requests. Please wait 30 seconds and try again.", "", ""
            elif code == "ValidationException":
                return f"Document may be too large for a single request. Try a shorter PDF.\n\nDetails: {msg}", "", ""
            else:
                return f"AWS error ({code}): {msg}", "", ""
        except RuntimeError as e:
            return str(e), "", ""
        except Exception as e:
            return f"Unexpected error: {str(e)}", "", ""

    # ── Build UI ──
    with gr.Blocks(
        title="PDF Summarizer — AWS Bedrock",
        css=CUSTOM_CSS,
        theme=gr.themes.Base(
            primary_hue="violet",
            secondary_hue="indigo",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Inter"),
        ),
    ) as demo:

        # Hero header
        gr.HTML("""
        <div class="hero">
            <h1>PDF Summarizer</h1>
            <p>Upload any PDF and get an instant AI-powered summary &mdash; powered by AWS Bedrock &amp; Claude 3</p>
            <div class="badges">
                <span class="badge">AWS Bedrock</span>
                <span class="badge">Claude 3</span>
                <span class="badge">AWS Textract</span>
                <span class="badge">Smart Chunking</span>
            </div>
        </div>
        """)

        with gr.Row(equal_height=False):

            # ── Left: Upload + Results ──
            with gr.Column(scale=3, min_width=500):

                # Upload card
                gr.HTML('<div class="card"><div class="section-label">📤 &nbsp;Upload Document</div>')
                pdf_input = gr.File(
                    label="",
                    file_types=[".pdf"],
                    type="filepath",
                    elem_classes="upload-zone",
                )
                gr.HTML('</div>')

                summarize_btn = gr.Button(
                    "✨  Summarize PDF",
                    elem_classes="summarize-btn",
                    size="lg",
                )

                # Results tabs
                gr.HTML('<div class="card" style="margin-top:16px"><div class="section-label">📋 &nbsp;Results</div>')
                with gr.Tabs(elem_classes="tabs-area"):
                    with gr.Tab("Summary"):
                        summary_output = gr.Textbox(
                            label="",
                            lines=18,
                            show_copy_button=True,
                            placeholder="Your AI-generated summary will appear here after you click Summarize...",
                            elem_classes="output-text",
                        )
                    with gr.Tab("Raw Text Preview"):
                        text_preview = gr.Textbox(
                            label="",
                            lines=18,
                            placeholder="Extracted text (first 3,000 characters) will appear here...",
                            elem_classes="output-text",
                        )
                gr.HTML('</div>')

                # Stats bar
                stats_bar = gr.Textbox(
                    label="Processing Info",
                    interactive=False,
                    placeholder="  Extraction method  |  Word count  |  Pages  |  Model  |  Summary mode",
                    elem_classes="stats-text",
                )

            # ── Right: Settings ──
            with gr.Column(scale=1, min_width=240, elem_classes="settings-panel"):

                gr.HTML('<div class="section-label">⚙️ &nbsp;Settings</div>')

                summary_type = gr.Radio(
                    choices=["Brief", "Detailed", "Bullet Points"],
                    value="Brief",
                    label="Summary Style",
                    elem_classes="gradio-radio",
                )

                gr.HTML('<div class="divider"></div>')

                model_choice = gr.Radio(
                    choices=list(PDFSummarizer.MODELS.keys()),
                    value="Claude 3 Haiku (Fast)",
                    label="Claude Model",
                    elem_classes="gradio-radio",
                )

                gr.HTML("""
                <div class="info-box">
                    <strong>Brief</strong> — Short executive summary<br>
                    <strong>Detailed</strong> — Full section breakdown<br>
                    <strong>Bullet Points</strong> — Key takeaways<br>
                    <div class="divider" style="margin:10px 0"></div>
                    <strong>Haiku</strong> — Fast &amp; cost-efficient<br>
                    <strong>Sonnet</strong> — Highest quality output
                </div>
                """)

                gr.HTML("""
                <div class="info-box" style="margin-top:12px; background:linear-gradient(135deg,#f0fdf4,#dcfce7); border-color:#bbf7d0; color:#14532d">
                    <strong style="color:#15803d">Tips</strong><br>
                    Scanned PDFs use AWS Textract automatically.<br>
                    Large PDFs are auto-chunked &amp; synthesized.<br>
                    Run <code>aws configure</code> to set credentials.
                </div>
                """)

        # Event handler
        summarize_btn.click(
            fn=process_pdf,
            inputs=[pdf_input, summary_type, model_choice],
            outputs=[summary_output, stats_bar, text_preview],
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print("PDF Summarizer - AWS Bedrock")
    print("=" * 55)
    print("Initializing AWS clients (us-east-1)...")

    summarizer = PDFSummarizer(region="us-east-1")
    print("AWS clients ready.")

    demo = create_interface(summarizer)
    demo.launch(share=True, server_name="0.0.0.0", server_port=7861)
