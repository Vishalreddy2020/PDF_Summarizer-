# -*- coding: utf-8 -*-
"""
PDF Summarizer  -  FastAPI Backend
AWS Bedrock (Claude 3) + Dedicated Web Frontend

Run:  python app.py
Open: http://localhost:8000
"""

import io
import json
import time
import uuid
import warnings
import boto3
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse
from botocore.exceptions import ClientError, NoCredentialsError

warnings.filterwarnings("ignore")

app = FastAPI(title="PDF Summarizer")
TEMPLATE = Path(__file__).parent / "templates" / "index.html"


# ─────────────────────────────────────────────
# PDF Summarizer core class
# ─────────────────────────────────────────────

class PDFSummarizer:
    """Handles PDF text extraction and AWS Bedrock summarization."""

    MODELS = {
        "haiku":  "anthropic.claude-3-haiku-20240307-v1:0",
        "sonnet": "anthropic.claude-3-sonnet-20240229-v1:0",
    }

    SUMMARY_PROMPTS = {
        "brief": (
            "You are a professional document summarizer. "
            "Provide a concise 2-3 paragraph executive summary of the document. "
            "Focus on the most important ideas, conclusions, and takeaways."
        ),
        "detailed": (
            "You are a professional document analyst. "
            "Provide a comprehensive, section-by-section summary covering all major topics, "
            "arguments, data points, and conclusions in detail."
        ),
        "bullets": (
            "You are a professional document analyst. "
            "Extract and present all key points, findings, arguments, and conclusions "
            "as a structured, hierarchical bullet-point list. Be thorough but concise."
        ),
    }

    MAX_SINGLE_CALL_CHARS = 360_000
    CHUNK_SIZE_CHARS      = 320_000
    CHUNK_OVERLAP_CHARS   = 8_000

    def __init__(self, region: str = "us-east-1"):
        self.region   = region
        self.bedrock  = boto3.client("bedrock-runtime", region_name=region)
        self.textract = boto3.client("textract",        region_name=region)
        self.s3       = boto3.client("s3",              region_name=region)

    # ── Text extraction ──────────────────────────────

    def extract_text(self, pdf_bytes: bytes) -> tuple[str, str]:
        """Try PyPDF2 → pdfplumber → AWS Textract. Return (text, method)."""
        text = self._extract_pypdf2(pdf_bytes)
        if len(text.strip()) > 100:
            return text, "PyPDF2"

        text = self._extract_pdfplumber(pdf_bytes)
        if len(text.strip()) > 100:
            return text, "pdfplumber"

        text = self._extract_textract(pdf_bytes)
        if text.strip():
            return text, "AWS Textract"

        return "", "none"

    def _extract_pypdf2(self, pdf_bytes: bytes) -> str:
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
            return "\n\n--- Page Break ---\n\n".join(
                page.extract_text() or "" for page in reader.pages
            )
        except Exception:
            return ""

    def _extract_pdfplumber(self, pdf_bytes: bytes) -> str:
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                return "\n\n--- Page Break ---\n\n".join(
                    page.extract_text() or "" for page in pdf.pages
                )
        except Exception:
            return ""

    def _extract_textract(self, pdf_bytes: bytes) -> str:
        try:
            size_mb = len(pdf_bytes) / (1024 * 1024)
            if size_mb < 5:
                resp = self.textract.detect_document_text(Document={"Bytes": pdf_bytes})
                return "\n".join(
                    b["Text"] for b in resp.get("Blocks", []) if b.get("BlockType") == "LINE"
                )
            return self._textract_async(pdf_bytes)
        except ClientError as e:
            if e.response["Error"]["Code"] == "AccessDeniedException":
                raise RuntimeError("Textract access denied. Add textract:DetectDocumentText to IAM.")
            raise

    def _textract_async(self, pdf_bytes: bytes) -> str:
        bucket = f"pdf-summarizer-{uuid.uuid4().hex[:8]}"
        key    = f"tmp_{uuid.uuid4().hex}.pdf"
        try:
            self.s3.create_bucket(Bucket=bucket)
            self.s3.put_object(Bucket=bucket, Key=key, Body=pdf_bytes)
            job_id = self.textract.start_document_text_detection(
                DocumentLocation={"S3Object": {"Bucket": bucket, "Name": key}}
            )["JobId"]

            for _ in range(60):
                r = self.textract.get_document_text_detection(JobId=job_id)
                if r["JobStatus"] == "SUCCEEDED":
                    break
                if r["JobStatus"] == "FAILED":
                    raise RuntimeError("Textract async job failed.")
                time.sleep(5)

            lines, token = [], None
            while True:
                kw = {"JobId": job_id}
                if token:
                    kw["NextToken"] = token
                page = self.textract.get_document_text_detection(**kw)
                lines += [b["Text"] for b in page.get("Blocks", []) if b.get("BlockType") == "LINE"]
                token = page.get("NextToken")
                if not token:
                    break
            return "\n".join(lines)
        finally:
            try:
                self.s3.delete_object(Bucket=bucket, Key=key)
                self.s3.delete_bucket(Bucket=bucket)
            except Exception:
                pass

    # ── Chunking ─────────────────────────────────────

    def chunk_text(self, text: str) -> list[str]:
        chunks, start = [], 0
        while start < len(text):
            end   = start + self.CHUNK_SIZE_CHARS
            chunk = text[start:end]
            if end < len(text):
                bp = chunk.rfind("\n\n")
                if bp > self.CHUNK_SIZE_CHARS * 0.8:
                    chunk = chunk[:bp]
            chunks.append(chunk)
            start += len(chunk) - self.CHUNK_OVERLAP_CHARS
        return chunks

    # ── Summarization ────────────────────────────────

    def summarize(self, text: str, summary_type: str, model_key: str) -> str:
        model_id = self.MODELS[model_key]
        if len(text) <= self.MAX_SINGLE_CALL_CHARS:
            return self._bedrock(text, summary_type, model_id)

        chunks = self.chunk_text(text)
        partials = [
            self._bedrock(c, "brief", model_id, note=f"Part {i+1}/{len(chunks)}")
            for i, c in enumerate(chunks)
        ]
        synthesis = (
            f"Synthesize these summaries of sequential parts into one '{summary_type}' summary:\n\n"
            + "\n\n---\n\n".join(partials)
        )
        return self._bedrock(synthesis, summary_type, model_id, raw=True)

    def _bedrock(self, text: str, summary_type: str, model_id: str,
                 note: str = "", raw: bool = False) -> str:
        system = self.SUMMARY_PROMPTS[summary_type]
        if note:
            system += f"\n\nNote: {note}"
        user = text if raw else f"Please summarize the following document:\n\n{text}"
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 4096,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        resp = self.bedrock.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        return json.loads(resp["body"].read())["content"][0]["text"]


# ─────────────────────────────────────────────
# Startup
# ─────────────────────────────────────────────

summarizer = PDFSummarizer(region="us-east-1")


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def home():
    return TEMPLATE.read_text(encoding="utf-8")


@app.post("/summarize")
async def summarize_pdf(
    file: UploadFile = File(...),
    summary_type: str = Form("brief"),
    model: str = Form("haiku"),
):
    try:
        pdf_bytes = await file.read()
        size_mb   = len(pdf_bytes) / (1024 * 1024)

        if size_mb > 50:
            return JSONResponse(
                {"error": f"File is too large ({size_mb:.1f} MB). Maximum allowed is 50 MB."},
                status_code=400,
            )

        # Sanitise inputs
        if summary_type not in PDFSummarizer.SUMMARY_PROMPTS:
            summary_type = "brief"
        if model not in PDFSummarizer.MODELS:
            model = "haiku"

        text, method = summarizer.extract_text(pdf_bytes)
        if not text.strip():
            return JSONResponse(
                {"error": "Could not extract text. The PDF may be encrypted or image-only (and Textract is unavailable)."},
                status_code=422,
            )

        summary = summarizer.summarize(text, summary_type, model)

        return JSONResponse({
            "summary": summary,
            "stats": {
                "extraction_method": method,
                "word_count":  len(text.split()),
                "page_count":  text.count("--- Page Break ---") + 1,
                "char_count":  len(text),
                "model":       model,
                "summary_type": summary_type,
            },
            "text_preview": text[:3000],
        })

    except NoCredentialsError:
        return JSONResponse(
            {"error": "AWS credentials not configured. Run 'aws configure' in your terminal."},
            status_code=500,
        )
    except ClientError as e:
        code = e.response["Error"]["Code"]
        msg  = e.response["Error"]["Message"]
        if code == "AccessDeniedException":
            return JSONResponse(
                {"error": f"AWS access denied. Ensure your IAM user has 'bedrock:InvokeModel' permission and Claude model access is enabled in Bedrock console.\n\n{msg}"},
                status_code=403,
            )
        if code == "ThrottlingException":
            return JSONResponse(
                {"error": "AWS is rate-limiting requests. Wait 30 seconds and try again."},
                status_code=429,
            )
        return JSONResponse({"error": f"AWS error ({code}): {msg}"}, status_code=500)
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    except Exception as e:
        return JSONResponse({"error": f"Unexpected error: {e}"}, status_code=500)


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("=" * 55)
    print("  PDF Summarizer  -  AWS Bedrock")
    print("  Open: http://localhost:8000")
    print("=" * 55)
    uvicorn.run(app, host="0.0.0.0", port=8000)
