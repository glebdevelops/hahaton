import unicodedata
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.core.models import DocumentDetail, DocumentSummary, IngestResult
from app.documents.parser import InvalidDocument

router = APIRouter(prefix="/api/documents", tags=["documents"])


def normalized_label(value: str) -> str:
    return unicodedata.normalize("NFC", value).strip()


@router.get("", response_model=list[DocumentSummary])
def list_documents(request: Request):
    return request.app.state.repository.list_documents()


@router.post("/ingest", response_model=IngestResult)
def ingest_document(
    request: Request,
    directorate: Annotated[str, Form(min_length=1, max_length=150)],
    file: Annotated[UploadFile, File()],
):
    directorate = normalized_label(directorate)
    filename = normalized_label(file.filename or "")
    if not directorate or any(ord(char) < 32 for char in directorate):
        raise HTTPException(422, "Provide a valid directorate")
    if (
        len(filename) > 255 or len(filename) <= 5 or not filename.lower().endswith(".docx")
        or "/" in filename or "\\" in filename or any(ord(char) < 32 for char in filename)
    ):
        raise HTTPException(422, "Provide a DOCX filename without path components")
    max_bytes = request.app.state.settings.max_upload_bytes
    if file.size is not None and file.size > max_bytes:
        raise HTTPException(413, "DOCX exceeds maximum upload size")
    content = file.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(413, "DOCX exceeds maximum upload size")
    try:
        return request.app.state.repository.ingest(filename, directorate, content)
    except InvalidDocument as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(request: Request, document_id: UUID):
    document = request.app.state.repository.get_document(str(document_id))
    if document is None:
        raise HTTPException(404, "Document not found")
    return document
