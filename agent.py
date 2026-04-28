from typing import TypedDict, Optional
import logging
from flask import app
import pdfplumber
import warnings
import re
warnings.filterwarnings("ignore")
# from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
import pdfplumber
from langchain_core.documents import Document
from langchain_community.llms import Ollama

# Configure logging for this module
logger = logging.getLogger(__name__)

# Suppress noisy third-party logs
logging.getLogger("langchain").setLevel(logging.ERROR)
logging.getLogger("langchain_community").setLevel(logging.ERROR)
logging.getLogger("chromadb").setLevel(logging.ERROR)

llm = Ollama(model="llama3.2") 
BATCH_SIZE = 50

def setup_vectorstore():
    logger.info("[SETUP] Starting vectorstore initialization...")
    try:
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        logger.debug("  └─ Embeddings model loaded: nomic-embed-text")
        
        pdf_path = "./data/administrator9d8e2ecc414c6d3371ac41114b61a2c4.pdf"

        docs = []

        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            logger.info(f"  ├─ PDF loaded: {total_pages} pages")
            
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": pdf_path,
                                "page": i + 1
                            }
                        )
                    )
            
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=100
            )
        
        logger.info(f"  ├─ Pages processed: {len(docs)}")
        chunks = splitter.split_documents(docs)
        logger.info(f"  ├─ Text chunks created: {len(chunks)}")
        
        vectorstore = Chroma(
            persist_directory="./chroma_ollama",
            embedding_function=embeddings
        )
        logger.debug(f"  ├─ Chroma vectorstore initialized")
        
        batch_count = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            vectorstore.add_documents(batch)
            batch_num = i // BATCH_SIZE + 1
            logger.debug(f"  ├─ Batch {batch_num}/{batch_count}: {len(batch)} docs stored")

        vectorstore.persist()
        logger.info("  └─ Vectorstore ready!\n")
        return vectorstore
    except Exception as e:
        logger.error(f"  └─ ERROR: Vectorstore setup failed: {str(e)}", exc_info=True)
        raise

class State(TypedDict):
    question: str
    improved_query: Optional[str]
    context: str
    answer: str
    critique: str
    is_valid: bool
    attempts: int
    history: list
    

def load_vectorstore():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    return Chroma(
        persist_directory="./chroma_ollama",
        embedding_function=embeddings
    )

def retrieve(state):
    query = state.get("improved_query") or state["question"]

    logger.info(f"[RETRIEVE] Using query: {query[:70]}...")

    vectorstore = load_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 10,
            "fetch_k": 20,
            "filter": {"source": "./data/administrator9d8e2ecc414c6d3371ac41114b61a2c4.pdf"}
        }
    )

    docs = retriever.invoke(query)

    context = "\n\n".join([d.page_content for d in docs])

    return {
        "context": context,
        "history": state.get("history", []),
        "question": state["question"]   # keep original intact
    }
def format_history(history):
    if not history:
        return "No previous conversation."
    
    formatted = ""
    for i, chat in enumerate(history[-3:]):  # last 3 turns only
        formatted += f"""
        User: {chat['question']}
        Assistant: {chat['answer']}
        """
    return formatted
def generate(state: State):
    attempt_num = state.get("attempts", 0) + 1
    logger.info(f"[GENERATE] Attempt {attempt_num}/3")
    
    try:
        context_len = len(state.get('context', ''))
        logger.debug(f"  ├─ Context: {context_len} characters")
        logger.debug(f"  ├─ Question: {state['question'][:60]}...")
                
        prompt = f"""
            You are a legal assistant working with the Constitution of Pakistan.
            Make sure that you don't generate any answer that is not grounded in the provided context.

            Your job is to EXPLAIN legal content in a clear, simple, and structured way using ONLY the provided context.

            ────────────────────────────
            CORE RULES
            ────────────────────────────

            1. You MUST use ONLY the context.
            2. If the question is related → give the BEST possible explanation.
            3. If the question is partially related → answer what is available clearly.
            4. NEVER say "not supported" if any relevant information exists.
            5. NEVER add outside knowledge.

            ────────────────────────────
            EXPLANATION QUALITY RULES
            ────────────────────────────

            When answering:
            - Rewrite legal text in simple English
            - Break long articles into bullet points
            - Highlight conditions, rules, and exceptions clearly
            - If article-based, mention article numbers if present in context
            - Keep explanation structured and readable

            ────────────────────────────
            FOLLOW-UP RULES
            ────────────────────────────

            If user asks:
            - "explain better"
            - "add more"
            - "make it simple"
            - "summarize"

            👉 You MUST:
            - Improve clarity
            - Do NOT repeat same wording
            - Expand ONLY using context

            ────────────────────────────
            OUTPUT STYLE
            ────────────────────────────

            Use this format:

            ### Answer
            - Clear explanation in bullet points

            ### Key Conditions (if any)
            - Condition 1
            - Condition 2

            ### Summary
            - 1–2 line final understanding

            ────────────────────────────
            IMPORTANT
            ────────────────────────────

            - DO NOT hallucinate
            - DO NOT bring external legal knowledge
            - DO NOT say INVALID or NOT_RELATED here (validator handles that)

            Context:
            {state.get('context', '')}

            Question:
            {state['question']}
            """
        logger.debug(f"  ├─ Prompt: {len(prompt)} characters")

        response = llm.invoke(prompt)
        response_len = len(response)
        response_preview = response[:100] if len(response) > 100 else response
        logger.info(f"  └─ Answer generated ({response_len} chars): {response_preview}...\n")
        
        history = state.get("history", [])

        history.append({
            "question": state["question"],
            "answer": response
        })

        return {
            "answer": response,
            "attempts": attempt_num,
            "history": history
        }
    except Exception as e:
        logger.error(f"  └─ ERROR: Generation failed: {str(e)}", exc_info=True)
        raise

# def validate(state: State):
#     attempt = state.get('attempts', 0)
#     logger.info(f"[VALIDATE] Checking answer quality...")
    
#     try:
#         prompt = f"""
#             You are a STRICT BUT FAIR evaluator for a RAG system.

#             Your ONLY job is:
#             1. Check if the answer is grounded in context
#             2. If INVALID → improve the question for better retrieval

#             ────────────────────────────
#             DECISION RULES
#             ────────────────────────────

#             ✔ VALID if:
#             - Answer is supported by ANY part of the context
#             - Answer is partially correct but grounded
#             - Answer is a valid summary or explanation

#             ❌ INVALID ONLY if:
#             - Answer contains hallucinated facts
#             - Answer is not supported by context at all
#             - Answer contradicts context

#             ────────────────────────────
#             OUTPUT FORMAT (STRICT)
#             ────────────────────────────

#             If VALID:
#             VALID

#             If INVALID:
#             INVALID
#             Improved_Query: <rewrite the question for better retrieval>

#             ────────────────────────────
#             QUERY REWRITING RULES (IMPORTANT)
#             ────────────────────────────
#             Only if INVALID:
#             - Keep original intent the same
#             - Convert into legal/constitutional retrieval query
#             - Add relevant keywords (Article, Constitution, Pakistan, Judiciary, etc.)
#             - Remove casual words (like "I want to know", "can you tell me")
#             - Make it short and search-friendly
#             - DO NOT answer the question

#             ────────────────────────────

#             Context:
#             {state['context']}

#             Question:
#             {state['question']}

#             Answer:
#             {state['answer']}
#             """
#         logger.debug(f"  ├─ Validation prompt: {len(prompt)} characters")

#         result = llm.invoke(prompt)
#         clean = result.strip().upper()
#         is_valid = clean == "VALID"
        
#         status = "✓ VALID" if is_valid else "✗ INVALID"
#         logger.info(f"  └─ Status: {status}")
#         logger.debug(f"  └─ Full critique: {result}\n")

#         return {
#             "is_valid": is_valid,
#             "critique": result,
#             "history": state.get("history", [])
#             }
#     except Exception as e:
#         logger.error(f"  └─ ERROR: Validation failed: {str(e)}", exc_info=True)
#         raise
def validate(state: State):
    logger.info(f"[VALIDATE] Checking answer quality...")
    
    try:
        prompt = f"""
            You are a STRICT BUT FAIR evaluator for a RAG system.

            Your ONLY job is:
            1. Check if the answer is grounded in context
            2. If INVALID → improve the question for better retrieval

            ────────────────────────────
            DECISION RULES
            ────────────────────────────

            ✔ VALID if:
            - Answer is supported by ANY part of the context
            - Answer is partially correct but grounded
            - Answer is a valid summary or explanation

            ❌ INVALID ONLY if:
            - Answer contains hallucinated facts
            - Answer is not supported by context at all
            - Answer contradicts context

            ────────────────────────────
            OUTPUT FORMAT (STRICT)
            ────────────────────────────

            If VALID:
            VALID

            If INVALID:
            INVALID
            Improved_Query: <rewrite the question for better retrieval>

            ────────────────────────────
            QUERY REWRITING RULES (IMPORTANT)
            ────────────────────────────
            Only if INVALID:
            - Keep original intent the same
            - Convert into legal/constitutional retrieval query
            - Add relevant keywords (Article, Constitution, Pakistan, Judiciary, etc.)
            - Remove casual words (like "I want to know", "can you tell me")
            - Make it short and search-friendly
            - DO NOT answer the question

            ────────────────────────────

            Context:
            {state['context']}

            Question:
            {state['question']}

            Answer:
            {state['answer']}
            """
        result = llm.invoke(prompt)

        text = result.strip()

        is_valid = "VALID" in text.split("\n")[0].upper()

        improved_query = None

        if not is_valid:
            match = re.search(r"Improved_Query:\s*(.*)", text)
            if match:
                improved_query = match.group(1).strip()

        logger.info(f"  └─ Status: {'✓ VALID' if is_valid else '✗ INVALID'}")

        return {
            "is_valid": is_valid,
            "critique": result,
            "improved_query": improved_query,
            "history": state.get("history", [])
        }

    except Exception as e:
        logger.error(f"  └─ ERROR: Validation failed: {str(e)}", exc_info=True)
        raise
# def route(state: State):
#     if state["is_valid"]:
#         logger.info("[ROUTE] ✓ Answer validated. Process complete.\n")
#         return "end"
#     if state["attempts"] >= 3:
#         logger.warning(f"[ROUTE] ✗ Max attempts reached ({state['attempts']}/3). Stopping.\n")
#         return "end"
#     logger.info(f"[ROUTE] Retrying generation (attempt {state['attempts']}/3)...\n")
#     return "retry"
def route(state: State):
    if state["is_valid"]:
        return "end"

    if state["attempts"] >= 3:
        return "end"

    return "retry"

from langgraph.graph import StateGraph, END
def prepare(state: State):
    return {
        "question": state.get("improved_query") or state["question"]
    }
def pipeline():
    graph = StateGraph(State)

    # nodes
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)
    graph.add_node("prepare", prepare)   # ✅ ADD THIS

    # entry
    graph.set_entry_point("retrieve")

    # normal flow
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "validate")

    # validation routing
    graph.add_conditional_edges(
        "validate",
        route,
        {
            "retry": "prepare",   # 🔥 CHANGE HERE (VERY IMPORTANT)
            "end": END
        }
    )

    # retry flow
    graph.add_edge("prepare", "retrieve")  
    app = graph.compile()
    app.get_graph().draw_png("pipeline.png")
    return app


if __name__ == "__main__":
    try:
        logger.info("[MAIN] Initializing vectorstore...")
        setup_vectorstore()
        logger.info("[MAIN] Loading pipeline...")
        app = pipeline()
        logger.info("[MAIN] Pipeline loaded successfully!\n")
    except Exception as e:
        logger.error(f"  └─ ERROR: Pipeline loading failed: {str(e)}", exc_info=True)
        raise