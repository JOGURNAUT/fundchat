import os
from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any, Optional

import uvicorn
from app.config.settings import settings
from app.models.models import (
    QueryRequest, QueryResponse, 
    DocumentUploadResponse, 
    FundResponse, FundListResponse,
    ChatRequest, ChatResponse
)
from app.services.document_processor import DocumentProcessor
from app.services.rag_service import RAGService
from app.services.mongodb_service import MongoDBService
from openai import OpenAI

app = FastAPI(title=settings.APP_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],  
)

document_processor = DocumentProcessor()
rag_service = RAGService(document_processor)
mongodb_service = MongoDBService()
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)

@app.on_event("startup")
async def startup_db_client():
    """Check MongoDB connection on startup"""
    try:
        if mongodb_service.client:            
            mongodb_service.db.command('ping')
            print("Successfully connected to MongoDB Atlas!")
            print(f"Database: {settings.MONGODB_DB_NAME}")
            
            collections = mongodb_service.db.list_collection_names()
            if collections:
                print(f"   Collections: {', '.join(collections)}")
            else:
                print("   No collections found. They will be created automatically.")
        else:
            print("Failed to connect to MongoDB. Services requiring MongoDB may not work.")
    except Exception as e:
        print(f"MongoDB connection error: {e}")
        print("   Services requiring MongoDB may not work properly.")

@app.get("/")
def read_root():
    return {"message": "Welcome to the RAG API"}

@app.post("/api/upload", response_model=List[DocumentUploadResponse])
async def upload_document(
    files: List[UploadFile] = File(...),
    fund_name: str = Form(...)
):
    responses = []
    # Store file details including the path from the first save
    saved_file_details = [] # Will store dicts like {"original_filename": str, "path": str, "upload_file_obj": UploadFile}

    try:
        processed_documents_content = [] # Content for summary generation

        for file in files:
            original_filename = file.filename
            try:
                content = await file.read()
                # Save the file ONCE here
                saved_path = document_processor.save_file(content, original_filename)
                saved_file_details.append({
                    "original_filename": original_filename,
                    "path": saved_path,
                    "upload_file_obj": file # Retain for potential future use, or remove if not needed
                })

                file_extension = os.path.splitext(original_filename)[1].lower()
                file_content_for_summary = ""

                # Use the 'saved_path' for reading content for summary
                if file_extension == '.pdf':
                    try:
                        import PyPDF2
                        with open(saved_path, 'rb') as pdf_file:
                            pdf_reader = PyPDF2.PdfReader(pdf_file)
                            for page_num in range(len(pdf_reader.pages)):
                                file_content_for_summary += pdf_reader.pages[page_num].extract_text() + "\n"
                        processed_documents_content.append(file_content_for_summary)
                    except ImportError:
                        processed_documents_content.append(f"[Content from PDF file {original_filename} - install PyPDF2 to extract text]")
                elif file_extension == '.docx':
                    try:
                        from docx import Document
                        doc = Document(saved_path)
                        file_content_for_summary = "\n".join([paragraph.text for paragraph in doc.paragraphs])
                        processed_documents_content.append(file_content_for_summary)
                    except ImportError:
                        processed_documents_content.append(f"[Content from DOCX file {original_filename} - install python-docx to extract text]")
                    except Exception as docx_e:
                        processed_documents_content.append(f"[Could not extract text from DOCX {original_filename}: {docx_e}]")
                elif file_extension in ['.xlsx', '.xls']:
                    try:
                        import pandas as pd
                        excel_file = pd.ExcelFile(saved_path)
                        for sheet_name in excel_file.sheet_names:
                            df = excel_file.parse(sheet_name)
                            sheet_content = df.fillna('').astype(str).to_string(index=False, header=True)
                            file_content_for_summary += f"Sheet: {sheet_name}\n{sheet_content}\n\n"
                        processed_documents_content.append(file_content_for_summary.strip())
                    except ImportError:
                        processed_documents_content.append(f"[Content from Excel file {original_filename} - install pandas and openpyxl (for .xlsx) or xlrd (for .xls) to extract text]")
                    except Exception as excel_e:
                        processed_documents_content.append(f"[Could not extract text from Excel file {original_filename}: {excel_e}]")
                else: # For .txt and other attemptable files
                    try:
                        with open(saved_path, 'r', encoding='utf-8') as f:
                            file_content_for_summary = f.read()
                        processed_documents_content.append(file_content_for_summary)
                    except UnicodeDecodeError:
                        try:
                            with open(saved_path, 'r', encoding='latin-1') as f:
                                file_content_for_summary = f.read()
                            processed_documents_content.append(file_content_for_summary)
                        except:
                            processed_documents_content.append(f"[Could not extract text from {original_filename}]")
                    
                responses.append(DocumentUploadResponse(
                    filename=original_filename,
                    status="pending_processing", # Initial status
                    message="Document saved, pending full processing."
                ))
            except Exception as e:
                responses.append(DocumentUploadResponse(
                    filename=original_filename,
                    status="error",
                    message=f"Error during initial save/pre-processing: {str(e)}"
                ))
                saved_file_details.append({
                    "original_filename": original_filename, 
                    "path": None, 
                    "error": str(e),
                    "upload_file_obj": file
                })
        
        fund_summary = "No content available for summary"
        if processed_documents_content:
            try:
                import tiktoken
                
                encoding = tiktoken.get_encoding("cl100k_base")
                
                MAX_TOTAL_TOKENS = 90000 
                MAX_COMPLETION_TOKENS = 2000
                
                combined_content = ""
                total_tokens = 0
                
                for doc_content in processed_documents_content:
                    doc_tokens = encoding.encode(doc_content)
                    if total_tokens + len(doc_tokens) > MAX_TOTAL_TOKENS:
                        remaining_tokens = MAX_TOTAL_TOKENS - total_tokens
                        if remaining_tokens > 100: 
                            partial_content = encoding.decode(doc_tokens[:remaining_tokens])
                            combined_content += partial_content + "\n\n"
                        break
                    
                    combined_content += doc_content + "\n\n"
                    total_tokens += len(doc_tokens)
                
                context = combined_content.strip()
                
                if not context:
                    fund_summary = "No content available for summary from provided documents."
                else:
                    print(f"Sending {total_tokens} tokens to AI model")
                    response = openai_client.chat.completions.create(
                    model="o3",  # Update to current model name
                    messages=[
                        {"role": "system", "content": "You are an assistant that creates concise summaries. Please provide the summary in Markdown format."},
                        {"role": "user", "content": f"Create a brief summary of based on the following document excerpts:\n{context}"}
                    ],
                    max_completion_tokens=MAX_COMPLETION_TOKENS  # Correct parameter name
                    )
                    
                    ai_message_content = response.choices[0].message.content
                    if ai_message_content:
                        fund_summary = ai_message_content.strip()
                        fund_summary = fund_summary.encode('utf-8', 'replace')
                    else:
                        # Handle cases where the AI might not return content
                        fund_summary = "Summary content not provided by AI."
                        
                print(f"Generated summary: {fund_summary}")
            except Exception as summary_e:
                print(f"Error generating summary: {summary_e}")
                fund_summary = f"Error generating summary: {summary_e}" # Include error in summary for debugging
        
        fund_data = {
            "fund_name": fund_name,
            "summary": fund_summary
        }
        
        fund_id = mongodb_service.create_fund(fund_data)
        
        if not fund_id:
            raise HTTPException(status_code=500, detail="Failed to create fund in database")
        
        # Process each saved file for vector store using the path from the first save
        for idx, file_detail in enumerate(saved_file_details):
            # Ensure responses list is long enough, in case some files failed initial save
            if idx >= len(responses): # Should not happen if logic is correct
                responses.append(DocumentUploadResponse(filename=file_detail["original_filename"], status="error", message="Response entry missing"))

            if file_detail.get("error") or not file_detail["path"]:
                # If there was an error saving it initially, or path is None, ensure response reflects error
                responses[idx].status = "error"
                if not file_detail.get("error"): # if error message wasn't set before
                    responses[idx].message = "File not available for processing due to earlier error."
                continue # Skip processing if initial save failed

            try:
                # Use the already saved path: file_detail["path"]
                success = document_processor.process_file(file_detail["path"], fund_id)
                
                if success:
                    responses[idx].status = "success"
                    responses[idx].message = "Document processed successfully"
                else:
                    responses[idx].status = "error"
                    responses[idx].message = "Failed to process document for vector store"
            except Exception as e:
                responses[idx].status = "error"
                responses[idx].message = f"Error during document processing for vector store: {str(e)}"
        
        for response_item in responses: # Ensure fund_id is set for all, even those that failed early
            response_item.fund_id = fund_id
            
    except Exception as e:
        # General error handling
        # If responses are already populated, they might have specific errors.
        # This global error might indicate a problem like fund_id creation failure.
        # Consider logging 'e' for details.
        # If no responses were created, raise a general HTTP error.
        if not responses:
             raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")
        # If responses exist, they should have their fund_id set.
        # It might be that the error 'e' is a more global one than individual file errors.
        # For now, we assume individual responses carry their status.
        # A more robust error handling might be needed if 'e' can mask individual statuses.
        print(f"Overall error in upload_document: {str(e)}") # Log the error
        # If we reach here and responses exist, it implies an error after some processing.
        # The client will receive the list of responses, some of which might indicate errors.

    return responses

@app.post("/api/query", response_model=QueryResponse, response_model_exclude={"sources"})
async def query(request: QueryRequest):
    try:
        answer, sources = rag_service.query(
            request.query, 
            request.fund_id,
            request.top_k
        )
        return QueryResponse(answer=answer, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/funds", response_model=FundListResponse)
async def list_funds():
    """List all available funds"""
    try:
        funds_raw = mongodb_service.list_funds()
        funds_processed = []
        for fund in funds_raw:
            print(f"Processing fund: {fund['_id']}")
            fund_copy = fund.copy()
            # Rename _id to fund_id and convert ObjectId to string if needed
            if '_id' in fund_copy:
                fund_copy['fund_id'] = str(fund_copy['_id'])
                del fund_copy['_id']  # Remove the original _id field
            funds_processed.append(fund_copy)
        result = FundListResponse(funds=funds_processed)
        print(f"Funds processed: {result}")
        return result
    except Exception as e:
        print(f"Error listing funds: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/funds/{fund_id}", response_model=FundResponse)
async def get_fund(fund_id: str):
    """Get information about a specific fund, generating summary if needed"""
    try:
        fund = mongodb_service.get_fund(fund_id)
        if not fund:
            raise HTTPException(status_code=404, detail=f"Fund {fund_id} not found")

        if fund.get("summary") == "Empty":
            print(f"Generating summary for fund {fund_id}...")
            try:
                summary_query = "Provide a good summary of this fund based on the available documents."
                generated_summary, _ = rag_service.query(summary_query, fund_id)
                
                if generated_summary and generated_summary != "I don't have enough information to answer this question.":
                    update_success = mongodb_service.update_fund_summary(fund_id, generated_summary)
                    if update_success:
                        fund = mongodb_service.get_fund(fund_id)
                        if not fund:
                             raise HTTPException(status_code=500, detail="Failed to retrieve updated fund data after summary generation")
                    else:
                         print(f"Warning: Failed to update summary for fund {fund_id}")
                else:
                    print(f"Info: Could not generate summary for fund {fund_id}. Keeping original.")

            except Exception as summary_e:
                print(f"Error generating or updating summary for fund {fund_id}: {summary_e}")
                raise HTTPException(status_code=500, detail=f"Error during summary generation: {summary_e}")

        # Convert MongoDB document format to match FundResponse model
        fund_copy = fund.copy()
        if '_id' in fund_copy:
            fund_copy['fund_id'] = str(fund_copy['_id'])
            del fund_copy['_id']  # Remove the original _id field

        return FundResponse(**fund_copy)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/funds/{fund_id}/chat", response_model=ChatResponse)
async def chat_with_fund(fund_id: str, request: ChatRequest):
    """Chat with the documents associated with a specific fund"""
    try:
        # Check if fund exists (optional but good practice)
        fund = mongodb_service.get_fund(fund_id)
        if not fund:
            raise HTTPException(status_code=404, detail=f"Fund {fund_id} not found")

        answer, sources = rag_service.query(
            query=request.message, 
            fund_id=fund_id,
            top_k=request.top_k
        )
        return ChatResponse(answer=answer, sources=sources)
    except HTTPException:
        # Re-raise HTTPExceptions directly
        raise
    except Exception as e:
        print(f"Error during chat for fund {fund_id}: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred during chat: {str(e)}")


@app.get("/api/mongodb/status")
async def mongodb_status():
    """Check MongoDB connection status"""
    try:
        if mongodb_service.client:
            mongodb_service.db.command('ping')
            collections = mongodb_service.db.list_collection_names()
            return {
                "status": "connected",
                "database": settings.MONGODB_DB_NAME,
                "collections": collections
            }
        else:
            return {
                "status": "disconnected",
                "message": "MongoDB client not initialized"
            }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
