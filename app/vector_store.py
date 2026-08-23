import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore


load_dotenv()


# Configuration

DATABASE_URL = os.getenv("DATABASE_URL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")

TABLE_NAME = "document_embeddings"
VECTOR_SIZE = 1536


if not DATABASE_URL:
    raise ValueError("DATABASE_URL is not configured in the .env file")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY or API_KEY is not configured in the .env file")


# PostgreSQL connection pool

pg_engine = PGEngine.from_connection_string(
    url=DATABASE_URL,
)


# Converts text into 1536-dimensional vectors

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    dimensions=VECTOR_SIZE,
    api_key=OPENAI_API_KEY,
)


def initialize_vector_table() -> None:
    """
    Create the document_embeddings table.

    Call this function only once during the initial database setup.
    Do not call it every time the application starts.
    """
    pg_engine.init_vectorstore_table(
        table_name=TABLE_NAME,
        vector_size=VECTOR_SIZE,
        schema_name="public",
        overwrite_existing=False,
    )


@lru_cache(maxsize=1)
def get_vector_store() -> PGVectorStore:
    """
    Return the vector store used by the application.
    """
    return PGVectorStore.create_sync(
        engine=pg_engine,
        table_name=TABLE_NAME,
        embedding_service=embeddings,
    )