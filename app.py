
from flask import Flask, request, jsonify, render_template

from chatbot.retrieval import FAQRetriever
from chatbot.rag_pipeline import RAGPipeline
from chatbot import config
from chatbot.ollama_client import OllamaClient


app = Flask(__name__)


retriever = FAQRetriever(data_path=config.DEFAULT_DATA_PATH)


rag_pipeline = RAGPipeline(retriever)


if OllamaClient().is_available():
    print("[startup] Ollama reachable -- LLM synthesis active.")
else:
    print(
        "[startup] WARNING: Ollama not reachable. The bot will still work "
        "-- it will fall back to raw FAQ answers (no LLM phrasing) until "
        "Ollama is running."
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    query = payload.get("message", "")

    if not query or not query.strip():
        return jsonify({"error": "Message is required"}), 400

    try:
        result = rag_pipeline.answer(query)
    except Exception as e:
       
        app.logger.exception("Unhandled error in rag_pipeline.answer()")
        return jsonify(
            {
                "error": "Something went wrong processing your request.",
                "answer": config.FALLBACK_EN,
            }
        ), 500

    return jsonify(
        {
            "answer": result.answer,
            "matched_question": result.matched_question,
            "confidence": round(result.score, 3),
            "language": result.language,
            "is_confident": result.is_confident,
            "is_small_talk": result.is_small_talk,
            "needs_clarification": result.needs_clarification,
            "clarification_options": result.clarification_options,
            "llm_synthesized": result.llm_synthesized,
            "raw_answer": result.raw_answer,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)