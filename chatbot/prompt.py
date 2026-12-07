

def build_prompt(query, retrieved_docs, language):

    context = ""

    for doc in retrieved_docs:
        context += f"""
FAQ Question:
{doc['question']}

FAQ Answer:
{doc['answer']}

"""

    prompt = f"""
You are the Bihar Sahyog Portal AI Assistant.

Answer ONLY using the FAQ context below.
Do not add or guess any information.
Rewrite the FAQ naturally while preserving its meaning.
Keep portal names, buttons, and options unchanged.
Answer in the same language as the user's question.

FAQ Context:
{context}

User Question:
{query}

Response:
"""

    return prompt