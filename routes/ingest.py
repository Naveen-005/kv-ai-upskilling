from fastapi import APIRouter, UploadFile, File

from services.ingest_service import ingest_data

router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("/")
async def ingest_documents( file: UploadFile = File(...)):
    """
    Ingest documents for RAG processing.
    Can accept either a file upload or raw text.
    """

    await ingest_data(file)

    return {"message": "Document ingested successfully"}


        
        
    
