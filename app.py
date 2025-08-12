from fastapi import FastAPI
from routes.ingest import router as ingest_router
from routes.retrieve import router as retrieve_router


app = FastAPI()

# Include routers

@app.get("/")
def read_root():
    return {"Hello": "World", "message": "RAG API is running"}

app.include_router(ingest_router)
app.include_router(retrieve_router)
