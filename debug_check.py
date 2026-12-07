from chatbot.retrieval import FAQRetriever

r = FAQRetriever()

queries = [
    "I want to create a new account on Bihar Sahyog",
    "registration process",
    "create account",
    "register",
    "payment",
    "payment failed",
    "complaint status",
    "i want to file a complain"
]

for q in queries:
    print("\n" + "=" * 100)
    print("QUERY:", q)
    print("=" * 100)

    result = r.get_answer(q)

    print("\nSelected FAQ")
    print("Matched Question :", result.matched_question)
    print("Confidence       :", result.score)
    print("Answer           :", result.answer)