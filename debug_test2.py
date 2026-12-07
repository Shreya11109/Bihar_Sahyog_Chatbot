from chatbot.retrieval import FAQRetriever

r = FAQRetriever("data/faq.xlsx")

print("Results for: 'how to file complain'")
for c in r.debug_top_matches("how to file complain", k=8):
    print(c)