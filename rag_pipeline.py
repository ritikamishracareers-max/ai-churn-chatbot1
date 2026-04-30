import os
import pandas as pd
from llama_index.core import Document, VectorStoreIndex, Settings

# ---------- SIMPLE LOCAL ENGINE ----------
class SimpleChurnEngine:
    def __init__(self, df):
        self.df = df

    def query(self, question):
        q = question.lower()

        if "churn rate" in q:
            churn_rate = (self.df["Churn"] == "Yes").mean() * 100
            return {
                "answer": f"Churn rate is {churn_rate:.2f}%",
                "sources": []
            }

        if "likely" in q or "risk" in q:
            risky = self.df[
                (self.df["tenure"] < 12) |
                (self.df["MonthlyCharges"] > 80) |
                (self.df["Contract"] == "Month-to-month")
            ]
            return {
                "answer": f"{len(risky)} customers are high risk based on tenure, charges, and contract.",
                "sources": []
            }

        return {
            "answer": "Try asking about churn rate, risk customers, or churn reasons.",
            "sources": []
        }


# ---------- OPENAI ENGINE ----------
def build_openai_engine(df):
    if not os.getenv("OPENAI_API_KEY"):
        return None

    try:
        from llama_index.llms.openai import OpenAI
        from llama_index.embeddings.openai import OpenAIEmbedding

        Settings.llm = OpenAI(model="gpt-4o-mini")
        Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

        documents = [
            Document(text=str(row.to_dict()))
            for _, row in df.iterrows()
        ]

        index = VectorStoreIndex.from_documents(documents)
        return index.as_query_engine(similarity_top_k=3)

    except Exception as e:
        print("OpenAI failed:", e)
        return None


# ---------- MAIN FUNCTION ----------
def build_query_engine(df):

    # Try OpenAI first
    engine = build_openai_engine(df)

    if engine:
        print("Using OpenAI engine")
        return engine

    print("Using Simple engine")
    return SimpleChurnEngine(df)