from pydantic_settings import BaseSettings
from pydantic import Field
import os
from typing import Optional

class Settings(BaseSettings):
    # Existing settings
    APP_NAME: str = "FundChat RAG API"
    OPENAI_API_KEY: str = Field(..., env="OPENAI_API_KEY")
    DOCUMENTS_PATH: str = Field("./documents", env="DOCUMENTS_PATH")
    VECTORDB_PATH: str = Field("./vectordb", env="VECTORDB_PATH")
    
    PINECONE_API_KEY: str = Field(..., env="PINECONE_API_KEY")
    PINECONE_INDEX_NAME: str = Field("fundchat", env="PINECONE_INDEX_NAME")
    PINECONE_CLOUD: str = Field("aws", env="PINECONE_CLOUD") 
    PINECONE_REGION: str = Field("us-east-1", env="PINECONE_REGION")
    PINECONE_NAMESPACE: Optional[str] = Field("documents", env="PINECONE_NAMESPACE")
    
    MONGODB_URI: str = Field(..., env="MONGODB_URI")
    MONGODB_DB_NAME: str = Field("fundchat", env="MONGODB_DB_NAME")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True

settings = Settings()