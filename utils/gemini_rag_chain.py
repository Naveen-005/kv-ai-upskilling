from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.chains import LLMChain
from typing import List, Dict, Any
import os
from dotenv import load_dotenv

class GeminiRAGChain:
    def __init__(self, api_key: str = None, model_name: str = "gemini-1.5-flash"):
        """
        Initialize the Gemini RAG Chain
        
        Args:
            api_key: Google API key for Gemini
            model_name: Gemini model name
        """
        # Load environment variables from .env file
        load_dotenv()
        
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
        elif not os.getenv("GOOGLE_API_KEY"):
            raise ValueError("Google API key not found. Please provide it as parameter or set GOOGLE_API_KEY in .env file")
        
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.1
        )
        
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are a helpful AI assistant. Follow these instructions:

            1. Use the following context to answer the user's question
            2. Base your answer only on the information provided in the context
            3. If the answer cannot be found in the context, respond with: I don't have enough information to answer this question based on the provided context
            4. Provide clear and accurate answers
            5. Do not use markdown formatting, special characters, or any text formatting in your response. Provide plain text only.

            Context:
            {context}

            Question: {question}

            Answer:"""
        )
        
        self.chain = LLMChain(
            llm=self.llm,
            prompt=self.prompt_template
        )
    
    def format_documents(self, docs: List[Document]) -> str:
        """
        Format retrieved documents into a single context string
        
        Args:
            docs: List of retrieved documents
            
        Returns:
            Formatted context string
        """
        return "\n\n".join([f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
    
    def generate_answer(self, query: str, retrieved_docs: List[Document]) -> Dict[str, Any]:
        """
        Generate answer using user query and retrieved documents
        
        Args:
            query: User's question
            retrieved_docs: Top 5 retrieved documents
            
        Returns:
            Dictionary containing the answer and metadata
        """
        # Take only top 5 documents
        top_docs = retrieved_docs[:5]
        
        # Format documents as context
        context = self.format_documents(top_docs)
        
        # Generate answer using the chain
        result = self.chain.invoke({"context": context, "question": query})
        
        return {
            "answer": result["text"],
            "query": query,
            "num_docs_used": len(top_docs),
            "source_docs": [doc.metadata if hasattr(doc, 'metadata') else {} for doc in top_docs]
        }
    
    async def agenerate_answer(self, query: str, retrieved_docs: List[Document]) -> Dict[str, Any]:
        """
        Async version of generate_answer
        
        Args:
            query: User's question
            retrieved_docs: Top 5 retrieved documents
            
        Returns:
            Dictionary containing the answer and metadata
        """
        top_docs = retrieved_docs[:5]
        context = self.format_documents(top_docs)
        
        result = await self.chain.ainvoke({"context": context, "question": query})
        
        return {
            "answer": result["text"],
            "query": query,
            "num_docs_used": len(top_docs),
            "source_docs": [doc.metadata if hasattr(doc, 'metadata') else {} for doc in top_docs]
        }

# Convenience function for quick usage
def create_gemini_rag_chain(api_key: str = None) -> GeminiRAGChain:
    """
    Create and return a GeminiRAGChain instance
    
    Args:
        api_key: Google API key for Gemini
        
    Returns:
        GeminiRAGChain instance
    """
    return GeminiRAGChain(api_key=api_key)
