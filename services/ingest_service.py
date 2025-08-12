from pdf2image import convert_from_bytes
from utils.semantic_chunking import semantic_chunk
from utils.qdrant_config import qdrant_client, COLLECTION_NAME
import pytesseract
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid

def ensure_collection_exists():
    """Create collection if it doesn't exist"""
    try:
        qdrant_client.get_collection(COLLECTION_NAME)
    except:
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE)  # Adjust size based on your embedding model
        )

async def insert_to_qdrant(chunks):
    """Insert chunks with embeddings to Qdrant"""
    ensure_collection_exists()
    
    points = []
    for chunk_data in chunks:
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=chunk_data['embedding'],
            payload={"text": chunk_data['chunk']}
        )
        points.append(point)
    
    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )
    
    return len(points)

async def ingest_data(file):

    pdf_bytes = await file.read()

    images = convert_from_bytes(pdf_bytes)

    print(f"image={images[0]}")

    extracted_texts = []
    for i, image in enumerate(images):
        text = pytesseract.image_to_string(image)
        extracted_texts.append({
            "page": i + 1,
            "text": text.strip()
        })
    
    print("OCR extraction completed.")
    # Convert all extracted texts into a single string
    full_text = "".join([page["text"] for page in extracted_texts])
    
    # Process the text with semantic chunking
    chunks = semantic_chunk(full_text)
    print("chunking completed")
    # print(chunks)
    
    # Insert chunks into Qdrant vector database
    inserted_count = await insert_to_qdrant(chunks)
    print(f"Inserted {inserted_count} chunks into Qdrant")
    
    return chunks



