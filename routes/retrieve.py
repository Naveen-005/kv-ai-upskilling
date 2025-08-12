from fastapi import APIRouter
from services.retrieval_service import retrieve_documents

router = APIRouter(prefix="/retrieve", tags=["ingest"])


@router.post("/")
async def answer_query(request: dict):
    """
    Ingest documents for RAG processing.
    Can accept either a file upload or raw text.
    """

    answer = await retrieve_documents(request["query"])


    return {"Reply": answer["answer"]}


        
        
    
