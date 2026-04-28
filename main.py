import logging
from agent import generate, retrieve, pipeline

# Configure logging with better formatting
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
logging.getLogger("langchain").setLevel(logging.ERROR)
logging.getLogger("langchain_community").setLevel(logging.ERROR)
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("🚀 LEGAL ASSISTANT PIPELINE STARTED")
    logger.info("=" * 60 + "\n")
    
    try:
        logger.info("[INIT] Building pipeline...")
        app = pipeline()
        logger.info("[INIT] Pipeline ready!\n")
        
        QUERY = input("❓ Enter your legal question: ")
        
        initial_state = {
            "question": QUERY,
            "context": "",
            "answer": "",
            "critique": "",
            "is_valid": False,
            "attempts": 0,
            "history": [] 
        }
        logger.info(f"[INPUT] Question received: {QUERY[:60]}...\n")
        
        result = app.invoke(initial_state)
        logger.info("[COMPLETE] Pipeline execution finished!\n")
        
        logger.info("=" * 60)
        logger.info("📋 FINAL ANSWER:")
        logger.info("=" * 60)
        logger.info(result["answer"])
        logger.info("\n" + "=" * 60)
        logger.info("✅ VALIDATION FEEDBACK:")
        logger.info("=" * 60)
        logger.info(result["critique"])
        logger.info("=" * 60 + "\n")
        
        print("\n" + "=" * 60)
        print("📋 FINAL ANSWER:")
        print("=" * 60)
        print(result["answer"])
        print("\n" + "=" * 60)
        print("✅ VALIDATION:")
        print("=" * 60)
        print(result["critique"])
        print("=" * 60)
        
    except Exception as e:
        logger.error(f"❌ Pipeline execution failed: {str(e)}", exc_info=True)
        print(f"\n❌ ERROR: {str(e)}")
        raise
