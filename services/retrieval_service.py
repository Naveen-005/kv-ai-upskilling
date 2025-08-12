from utils.qdrant_config import qdrant_client, COLLECTION_NAME, embedding_model
from utils.gemini_rag_chain import GeminiRAGChain
from langchain.schema import Document

# Initialize the Gemini RAG chain
rag_chain = GeminiRAGChain()

async def retrieve_documents(query: str):
    """
    Retrieve documents based on a query and generate an answer using Gemini RAG.
    
    Args:
        query (str): The search query to find relevant documents.
    
    Returns:
        dict: A dictionary containing the generated answer and metadata.
    """
    try:
        # Encode the query into an embedding
        query_embedding = embedding_model.encode([query])[0]
        
        # Search for top 5 similar chunks in Qdrant
        search_result = qdrant_client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_embedding,
            limit=5
        )
        
        # Extract the text content from search results and convert to Document objects
        retrieved_chunks = []
        documents = []
        for result in search_result:
            chunk_data = {
                "text": result.payload["text"],
                "score": result.score
            }
            retrieved_chunks.append(chunk_data)
            
            # Create Document object for the RAG chain
            doc = Document(
                page_content=result.payload["text"],
                metadata={"score": result.score, "id": result.id}
            )
            documents.append(doc)

        print(f"""
            "message": "Successfully retrieved documents",
            "query": {query},
            "chunks": {retrieved_chunks},
            "count": {len(retrieved_chunks)}
        """)
        
        # Generate answer using Gemini RAG chain
        rag_result = await rag_chain.agenerate_answer(query, documents)
        
        return {
            "message": "Successfully generated answer",
            "query": query,
            "answer": rag_result["answer"],
            "chunks": retrieved_chunks,
            "count": len(retrieved_chunks),
            "source_docs": rag_result["source_docs"]
        }
        
    except Exception as e:
        return {
            "message": f"Error during retrieval or answer generation: {str(e)}",
            "query": query,
            "answer": None,
            "chunks": [],
            "count": 0
        }