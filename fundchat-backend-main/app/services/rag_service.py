from typing import List, Dict, Tuple, Any

from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

from app.config.settings import settings
from app.services.document_processor import DocumentProcessor

class RAGService:
    def __init__(self, document_processor: DocumentProcessor):
        self.document_processor = document_processor
        self.llm = ChatOpenAI(
            model_name="o3",
            # temperature=0.4,
            openai_api_key=settings.OPENAI_API_KEY
        )
        
        # self.qa_prompt = PromptTemplate(
        #     template="""You are a helpful assistant that answers questions based on the provided context. 
        #     Context:{context}
        #     Question: {question}
        #     """,
        #     input_variables=["context", "question"]
        # )

        self.qa_prompt = PromptTemplate(
            template="""You are a helpful assistant. Answer the question strictly based on the provided context. If the information is not found in the context, say "I don't have enough information to answer this question based on the provided documents." Do not use any external knowledge.
            Context:{context}
            Question: {question}
            Answer:""",
            input_variables=["context", "question"]
        )
    
    def query(self, query: str, fund_id: str, top_k: int = 5) -> Tuple[str, List[Dict]]:
        """
        Process a query using RAG for a specific fund and return the answer with sources
        """
        print(f"Querying for fund_id: {fund_id} with query: '{query}' and top_k: {top_k}")
        
        # Print all chunks0 that match this fund_id first
        print(f"--- All chunks for fund_id: {fund_id} ---")
        all_fund_docs = self.document_processor.vectordb.similarity_search(
            query="",
            k=100,  # Get a larger number to see all chunks
            filter={"fund_id": fund_id}
        )
        print(f"Total chunks for fund_id {fund_id}: {len(all_fund_docs)}")
        for i, doc in enumerate(all_fund_docs):
            print(f"Fund chunk {i+1}:")
            print(f"  Metadata: {doc.metadata}")
            print(f"  Content preview: {doc.page_content[:100]}...")
            print("-" * 40)
        print("--- End of all fund chunks ---\n")
        
        retriever = self.document_processor.vectordb.as_retriever(
            search_kwargs={
                "k": top_k,
                "filter": {"fund_id": fund_id}
            }
        )
        
        print(f"DEBUG: Retriever config: {retriever.search_kwargs}")
        docs = retriever.get_relevant_documents(query)
        
        # --- Debug Print Start ---
        print(f"--- Retrieved {len(docs)} chunks for query: '{query}' ---")
        for i, doc in enumerate(docs):
            print(f"Chunk {i+1}:")
            print(f"  Metadata: {doc.metadata}")
            print(f"  Content: {doc.page_content[:200]}...") # Print first 200 chars
            print("-" * 20)
        print("--- End Retrieved Chunks ---")
        # --- Debug Print End ---
        
        sources = [doc.metadata for doc in docs]
        print(f"DEBUG: Sources count: {len(sources)}")
        
        for source in sources:
            if source.get('type') == 'image' and 'image_path' in source:
                image_data = self.document_processor.get_image_data(source['image_path'])
                print(f"DEBUG: Found image source at {source['image_path']}, data available: {image_data is not None}")
                if image_data:
                    source['image_base64'] = image_data
        
        formatted_docs = []
        for doc in docs:
            doc_type = doc.metadata.get("type", "text")
            source_name = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page_number", "Unknown page")
            
            if doc_type == "table":
                formatted_docs.append(f"[TABLE from {source_name}, page {page}]:\n{doc.page_content}")
            elif doc_type == "image":
                formatted_docs.append(f"[IMAGE from {source_name}, page {page}]")
            else:
                formatted_docs.append(f"[TEXT from {source_name}, page {page}]:\n{doc.page_content}")
        
        context = "\n\n".join(formatted_docs)
        print(f"DEBUG: Formatted context length: {len(context)} chars")
        print(f"DEBUG: Context preview: {context[:500]}...")
        
        chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": self.qa_prompt}
        )
        
        print("DEBUG: Invoking LLM chain...")
        answer = chain.invoke(query)
        print(f"DEBUG: Answer received, length: {len(answer['result'])} chars")
        print(f"DEBUG: Answer preview: {answer['result'][:200]}...")
        
        # Return answer and deduplicated sources
        # Use a dictionary for deduplication since metadata dictionaries aren't hashable
        unique_sources = []
        source_paths = set()
        for source in sources:
            source_id = f"{source.get('source', '')}-{source.get('page_number', '')}-{source.get('type', '')}"
            if source_id not in source_paths:
                source_paths.add(source_id)
                unique_sources.append(source)
        
        print(f"DEBUG: Unique sources count: {len(unique_sources)} out of {len(sources)}")
        
        return answer["result"], unique_sources