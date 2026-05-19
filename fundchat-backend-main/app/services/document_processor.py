import os
import uuid
import base64
from typing import List, Dict, Any, Optional
import time
from pathlib import Path

from langchain.document_loaders import (
    TextLoader, 
    CSVLoader, 
    Docx2txtLoader
)

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.schema.document import Document
from unstructured.partition.pdf import partition_pdf
from unstructured.partition.auto import partition  # Import general partition

from app.config.settings import settings
from app.services.mongodb_service import MongoDBService

class DocumentProcessor:
    def __init__(self):
        self.documents_path = settings.DOCUMENTS_PATH
        self.vectordb_path = settings.VECTORDB_PATH
        
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=settings.OPENAI_API_KEY,
            chunk_size=1000
        )
        
        # Initialize MongoDB service
        self.mongodb = MongoDBService()
        
        os.makedirs(self.documents_path, exist_ok=True)
        # os.makedirs(self.vectordb_path, exist_ok=True) # This line might not be needed if vectordb_path is not for local FAISS etc.
        
        self.vectordb = self._load_or_create_vectordb()
    
    def get_image_data(self, image_path):
        """Retrieve image data from disk by path"""
        try:
            full_path = os.path.join(self.documents_path, image_path)
            if os.path.exists(full_path):
                with open(full_path, "rb") as f:
                    return base64.b64encode(f.read()).decode('utf-8')
            return None
        except Exception as e:
            print(f"Error retrieving image: {e}")
            return None

    def _load_or_create_vectordb(self):
        try:
            from pinecone import Pinecone, ServerlessSpec
            
            api_key = settings.PINECONE_API_KEY
            print(f"Connecting to Pinecone with API key of length: {len(api_key)}")
            
            pc = Pinecone(api_key=api_key)
            
            print(f"Checking for index: {settings.PINECONE_INDEX_NAME}")
            if not settings.PINECONE_INDEX_NAME in [idx['name'] for idx in pc.list_indexes()]:
                print(f"Index not found, creating: {settings.PINECONE_INDEX_NAME}")
                spec = ServerlessSpec(
                    cloud=settings.PINECONE_CLOUD, 
                    region=settings.PINECONE_REGION
                )
                pc.create_index(
                    name=settings.PINECONE_INDEX_NAME,
                    dimension=1024,
                    metric='cosine',
                    spec=spec
                )
                print(f"Created new Pinecone index: {settings.PINECONE_INDEX_NAME}")
            
            index = pc.Index(settings.PINECONE_INDEX_NAME)
            # index.delete(delete_all=True)
            print(f"Deleted all data in index: {settings.PINECONE_INDEX_NAME}")
            print(f"Successfully connected to index: {settings.PINECONE_INDEX_NAME}")

            return PineconeVectorStore(
                index=index,
                embedding=self.embeddings,
            )
            
        except Exception as e:
            import traceback
            print(f"Error loading Pinecone vector database: {e}")
            print(f"Detailed error: {traceback.format_exc()}")
            
    
    def process_file(self, file_path: str, fund_id: str) -> bool:
        """Process a file and add it to the vector database with fund_id"""
        try:
            # Check if vectordb is available
            if self.vectordb is None:
                print(f"Vector database not available, attempting to reinitialize")
                self.vectordb = self._load_or_create_vectordb()
                if self.vectordb is None:
                    print(f"Failed to initialize vector database")
                    return False
                
            file_path_obj = Path(file_path)
            filename = file_path_obj.name
            ext = file_path_obj.suffix.lower()
            
            # # Create or update fund in MongoDB
            # self.mongodb.create_or_update_fund(fund_id)
            
            documents = []
            
            #we will save it to mongo later
            def save_image_to_disk(image_base64, source_file, page_number):
                """Save base64 image to disk and return the file path"""
                try:
                    image_dir = os.path.join(self.documents_path, "images")
                    os.makedirs(image_dir, exist_ok=True)
                    
                    image_filename = f"img_{uuid.uuid4().hex[:8]}_{page_number}.jpg"
                    image_path = os.path.join(image_dir, image_filename)
                    
                    image_data = base64.b64decode(image_base64)
                    with open(image_path, "wb") as f:
                        f.write(image_data)
                    
                    return os.path.relpath(image_path, self.documents_path)
                except Exception as e:
                    print(f"Error saving image: {e}")
                    return None
            
            documents_to_index = []

            if ext == '.pdf':
                chunks = partition_pdf(
                    filename=file_path,
                    infer_table_structure=True,            
                    strategy="hi_res",                     
                    extract_image_block_types=["Image"],   
                    extract_image_block_to_payload=True,   
                    chunking_strategy="by_title",          
                    max_characters=4000,                   
                    combine_text_under_n_chars=1000,       
                    new_after_n_chars=3000,               
                )
                
                for chunk in chunks:
                    if "CompositeElement" in str(type(chunk)):
                        # Get the text content
                        documents.append(Document(
                            page_content=str(chunk),
                            metadata={
                                "source": os.path.basename(file_path),
                                "type": "text",
                                "page_number": chunk.metadata.page_number if hasattr(chunk.metadata, 'page_number') else None
                            }
                        ))
                        
                        # Modified image handling
                        if hasattr(chunk.metadata, 'orig_elements'):
                            for el in chunk.metadata.orig_elements:
                                if "Image" in str(type(el)) and hasattr(el.metadata, 'image_base64'):
                                    page_number = el.metadata.page_number if hasattr(el.metadata, 'page_number') else 'unknown'
                                    
                                    image_path = save_image_to_disk(
                                        el.metadata.image_base64, 
                                        os.path.basename(file_path),
                                        page_number
                                    )
                                    
                                    documents.append(Document(
                                        page_content=f"[IMAGE from page {page_number}]",
                                        metadata={
                                            "source": os.path.basename(file_path),
                                            "type": "image",
                                            "image_path": image_path,
                                            "page_number": page_number
                                        }
                                    ))
                documents_to_index.extend(documents) # Add processed PDF docs

            elif ext == '.xlsx':
                # Use unstructured partition for XLSX
                chunks = partition(
                    filename=file_path,
                    strategy="hi_res", # Use similar strategy as PDF where applicable
                    chunking_strategy="by_title",
                    max_characters=4000,
                    combine_text_under_n_chars=1000,
                    new_after_n_chars=3000,
                    # Note: Image extraction might not be supported or work the same way as PDF
                )
                for chunk in chunks:
                     # Simplified handling for XLSX elements (mainly text and tables)
                    content = str(chunk)
                    chunk_type = "text"
                    if "Table" in str(type(chunk)):
                        content = chunk.metadata.text_as_html if hasattr(chunk.metadata, 'text_as_html') else str(chunk)
                        chunk_type = "table"

                    documents.append(Document(
                        page_content=content,
                        metadata={
                            "source": os.path.basename(file_path),
                            "type": chunk_type,
                            # Page number might not be available or relevant for XLSX in the same way
                            "page_number": chunk.metadata.page_number if hasattr(chunk.metadata, 'page_number') else None
                        }
                    ))
                documents_to_index.extend(documents) # Add processed XLSX docs

            elif ext == '.txt':
                loader = TextLoader(file_path)
                documents = loader.load()
                documents_to_index.extend(documents)  # Add loaded text documents to index
            elif ext == '.csv':
                loader = CSVLoader(file_path)
                documents = loader.load()
                documents_to_index.extend(documents)  # Add loaded CSV documents to index
            elif ext in ['.docx', '.doc']:
                try:
                    print(f"Processing DOCX/DOC file: {file_path}")
                    loader = Docx2txtLoader(file_path)
                    documents = loader.load()
                    
                    # Apply text splitting to DOCX documents
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )
                    split_docs = text_splitter.split_documents(documents)
                    
                    # Add all split documents to the documents_to_index
                    documents_to_index.extend(split_docs)
                    print(f"Successfully processed DOCX/DOC file with {len(split_docs)} chunks")
                except Exception as docx_e:
                    import traceback
                    print(f"Error processing DOCX/DOC file: {docx_e}")
                    print(f"Detailed error: {traceback.format_exc()}")
                    raise
            else:
                # Try to use the unstructured partition for other file types
                try:
                    print(f"Attempting to process unknown file type {ext} using unstructured.partition")
                    chunks = partition(
                        filename=file_path,
                        strategy="hi_res"
                    )
                    
                    for chunk in chunks:
                        documents.append(Document(
                            page_content=str(chunk),
                            metadata={
                                "source": os.path.basename(file_path),
                                "type": "text"
                            }
                        ))
                    documents_to_index.extend(documents)
                except Exception as e:
                    print(f"Unstructured partition failed for {ext}: {e}")
                    raise ValueError(f"Unsupported file type: {ext}")

            # Create document metadata for MongoDB
            file_stats = os.stat(file_path)
            file_size = file_stats.st_size
            
            # Get page count for PDF, default to 0 otherwise
            page_count = 0
            if ext == '.pdf':
                try:
                    import fitz  # PyMuPDF
                    with fitz.open(file_path) as doc:
                        page_count = len(doc)
                except Exception as pdf_err:
                    print(f"Could not get page count for PDF {filename}: {pdf_err}")
                    pass # Keep page_count as 0 if error occurs
            
            # Extract a small preview of the content using the first document intended for indexing
            content_preview = ""
            if documents_to_index and len(documents_to_index) > 0:
                 # Ensure page_content is string before slicing
                preview_content = getattr(documents_to_index[0], 'page_content', '')
                if isinstance(preview_content, str):
                    content_preview = preview_content[:500]
                else:
                    content_preview = str(preview_content)[:500] # Fallback to string conversion

            # Add document to MongoDB
            doc_data = {
                "filename": filename,
                "type": ext.lstrip('.'),
                "size_bytes": file_size,
                "page_count": page_count,
                "content_preview": content_preview,
                "upload_timestamp": time.time(),
                "processed": True
            }
            
            doc_id = self.mongodb.add_document_to_fund(fund_id, doc_data)

            # Add fund_id and mongodb_doc_id to all document metadata for vector store
            for doc in documents_to_index:
                if not hasattr(doc, 'metadata'): # Ensure metadata exists
                    doc.metadata = {}
                doc.metadata["fund_id"] = fund_id
                doc.metadata["mongodb_doc_id"] = str(doc_id) # Ensure doc_id is string

            # Add documents to vector store
            if documents_to_index: # Check if there are documents to add
                try:
                    self.vectordb.add_documents(documents_to_index, batch_size=100) # Explicitly set batch_size for Pinecone upserts
                except Exception as e:
                    import traceback
                    print(f"Error adding documents to vector store: {e}")
                    print(f"Detailed error: {traceback.format_exc()}")
                    # Attempt to remove the MongoDB entry if vector store addition fails
                    try:
                        self.mongodb.remove_document_from_fund(fund_id, doc_id)
                        print(f"Removed MongoDB entry for failed document {filename} in fund {fund_id}")
                    except Exception as mongo_remove_err:
                        print(f"Failed to remove MongoDB entry after vector store error: {mongo_remove_err}")
                    return False
            else:
                print(f"No documents extracted from {filename} to add to vector store.")
                # Optionally, decide if the MongoDB entry should still exist if no content was indexed
                # For now, we'll leave it, assuming the file itself is relevant even if content extraction failed.

            return True
        except Exception as e: # This is the outer except block for process_file
            import traceback
            print(f"Error processing file {file_path}: {e}") # Correct indentation
            print(f"Detailed error: {traceback.format_exc()}") # Correct indentation
            return False # Correct indentation

    def save_file(self, file_content: bytes, original_filename: str) -> str:
        """Save an uploaded file to the documents directory"""
        # Generate a unique filename
        filename, ext = os.path.splitext(original_filename)
        unique_filename = f"{filename}_{uuid.uuid4().hex[:8]}{ext}"
        file_path = os.path.join(self.documents_path, unique_filename)
        
        # Write file
        with open(file_path, "wb") as f:
            f.write(file_content)
        
        return file_path
