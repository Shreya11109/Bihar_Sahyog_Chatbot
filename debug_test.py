from chatbot.retrieval import FAQRetriever

r = FAQRetriever("data/faq.xlsx")

print("Results for: 'how to file a complaint'")
for c in r.debug_top_matches("how to file a complaint", k=8):
    print(c)