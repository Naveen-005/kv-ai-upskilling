from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# Qdrant configuration
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "document_chunks"

# Embedding model configuration
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"

# Initialize Qdrant client
qdrant_client = QdrantClient(QDRANT_HOST, port=QDRANT_PORT)

# Initialize embedding model
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=EMBEDDING_DEVICE)
