import streamlit as st
import logging
from agent import pipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S',
    handlers=[
        logging.FileHandler('legal_assistant.log'),
        logging.StreamHandler()
    ]
)

# Suppress noisy third-party logs
logging.getLogger("streamlit").setLevel(logging.ERROR)
logging.getLogger("langchain").setLevel(logging.ERROR)
logging.getLogger("langchain_community").setLevel(logging.ERROR)
logging.getLogger("chromadb").setLevel(logging.ERROR)

logger = logging.getLogger(__name__)

# Page config
logger.info("[APP] Starting Legal Assistant (Streamlit)")
st.set_page_config(
    page_title="Legal Assistant",
    page_icon="⚖️",
    layout="wide"
)
def build_history(messages, max_turns=3):
    history = []
    
    user_msg = None
    for msg in messages:
        if msg["role"] == "user":
            user_msg = msg["content"]
        elif msg["role"] == "assistant" and user_msg:
            history.append({
                "question": user_msg,
                "answer": msg["content"]
            })
            user_msg = None

    return history[-max_turns:]
logger.debug("  └─ Page config initialized")

st.title("⚖️ Legal Assistant (RAG + LangGraph)")
st.markdown("Ask questions based on your legal document")

# Initialize pipeline (cache it so it doesn't rebuild every time)
@st.cache_resource
def load_pipeline():
    logger.info("[PIPELINE] Loading and caching pipeline...")
    try:
        pipeline_obj = pipeline()
        logger.info("  └─ Pipeline loaded successfully\n")
        return pipeline_obj
    except Exception as e:
        logger.error(f"  └─ ERROR: Pipeline loading failed: {str(e)}", exc_info=True)
        raise

app = load_pipeline()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
    logger.info("[SESSION] Chat history initialized")

# Display previous messages
logger.debug(f"[SESSION] Displaying {len(st.session_state.messages)} previous messages")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if prompt := st.chat_input("Ask your legal question..."):
    
    question_preview = prompt[:70]
    logger.info(f"[INPUT] Question received: {question_preview}...")
    
    # Save user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run pipeline
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            logger.info("[EXECUTION] Starting pipeline invocation...\n")
            
            try:
                initial_state = {
                    "question": prompt,
                    "context": "",
                    "answer": "",
                    "critique": "",
                    "is_valid": False,
                    "attempts": 0,
                    "history": build_history(st.session_state.messages)
                }

                result = app.invoke(initial_state)

                answer = result["answer"]
                critique = result["critique"]
                
                logger.info(f"[EXECUTION] Pipeline completed successfully")
                logger.info(f"  ├─ Answer length: {len(answer)} characters")
                logger.info(f"  └─ Critique: {critique}\n")

                st.markdown(answer)

                # Optional: expandable debug info
                with st.expander("🔍 Validation Details"):
                    st.write(critique)
                    
            except Exception as e:
                logger.error(f"[EXECUTION] Pipeline invocation failed: {str(e)}", exc_info=True)
                st.error(f"❌ Error: {str(e)}")
                raise

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
    logger.info("[SESSION] Response saved to history")