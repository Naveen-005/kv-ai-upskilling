from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from .qdrant_config import embedding_model


def semantic_chunk(text, similarity_threshold=0.35, max_sentences_per_chunk=15):
    """
    Splits text into semantic chunks using embeddings from all-MiniLM-L6-v2.

    Args:
        text (str): Input text to split.
        similarity_threshold (float): Cosine similarity threshold for deciding a new chunk.
        max_sentences_per_chunk (int): Maximum sentences per chunk to avoid overly long chunks.

    Returns:
        list: List of dictionaries with 'chunk' and 'embedding' keys.
    """
    # Use the common embedding model

    # Split text into sentences without Punkt
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    if not sentences:
        return []

    # Encode sentences
    embeddings = embedding_model.encode(sentences)

    chunks = []
    current_chunk = [sentences[0]]

    for i in range(1, len(sentences)):
        sim = cosine_similarity([embeddings[i - 1]], [embeddings[i]])[0][0]

        if sim < similarity_threshold or len(current_chunk) >= max_sentences_per_chunk:
            # Start a new chunk
            chunk_text = " ".join(current_chunk)
            chunks.append(chunk_text)
            current_chunk = [sentences[i]]
        else:
            # Continue the current chunk
            current_chunk.append(sentences[i])

    if current_chunk:
        chunk_text = " ".join(current_chunk)
        chunks.append(chunk_text)

    # Encode the final chunks and create dictionaries
    chunk_embeddings = embedding_model.encode(chunks)
    result = []
    for i, chunk in enumerate(chunks):
        result.append({
            'chunk': chunk,
            'embedding': chunk_embeddings[i]
        })

    return result
