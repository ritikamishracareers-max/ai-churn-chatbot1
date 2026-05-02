import os

import pandas as pd
from llama_index.core import Document, Settings, VectorStoreIndex


def find_col(df, options):
    lower_map = {str(col).lower(): col for col in df.columns}
    for opt in options:
        if opt.lower() in lower_map:
            return lower_map[opt.lower()]
    return None


def churn_flag(series):
    return series.astype(str).str.strip().str.lower().isin(
        ["yes", "1", "true", "churn", "churned", "exited", "left"]
    )


class QueryResponse:
    def __init__(self, answer, sources=None, metrics=None, recommendations=None):
        self.answer = answer
        self.sources = sources or []
        self.metrics = metrics or {}
        self.recommendations = recommendations or []

    def to_dict(self):
        return {
            "answer": self.answer,
            "sources": self.sources,
            "metrics": self.metrics,
            "recommendations": self.recommendations,
        }


class SimpleChurnEngine:
    def __init__(self, df):
        self.df = df.copy()
        self.churn_col = find_col(df, ["Churn", "churn", "is_churn", "attrition", "target"])
        self.tenure_col = find_col(df, ["tenure", "tenure_months"])
        self.charges_col = find_col(df, ["MonthlyCharges", "monthly_charges"])
        self.contract_col = find_col(df, ["Contract", "contract_type"])
        self.support_col = find_col(df, ["SupportCalls", "support_calls"])
        self.customer_col = find_col(df, ["customerID", "customer_id", "customerid"])
        self.internet_col = find_col(df, ["InternetService", "internet_service"])
        self._summary_docs = self._build_summary_documents()

    def query(self, question):
        q = question.lower().strip()

        if any(term in q for term in ["churn rate", "attrition rate", "overall churn"]):
            return self._answer_churn_rate().to_dict()

        if any(term in q for term in ["likely", "risk", "high risk", "at risk"]):
            return self._answer_high_risk().to_dict()

        if any(term in q for term in ["reason", "driver", "why churn", "cause"]):
            return self._answer_drivers().to_dict()

        if "contract" in q:
            return self._answer_contract_impact().to_dict()

        if any(term in q for term in ["charge", "revenue", "pricing"]):
            return self._answer_pricing_impact().to_dict()

        if any(term in q for term in ["tenure", "new customer", "onboarding"]):
            return self._answer_tenure_impact().to_dict()

        return self._answer_general_guidance().to_dict()

    def _answer_general_guidance(self):
        available_topics = [
            "overall churn rate",
            "high-risk customers",
            "top churn drivers",
            "contract impact",
            "pricing impact",
            "tenure impact",
        ]
        return QueryResponse(
            answer=(
                "I can help with churn analytics from this dataset. Try asking about "
                + ", ".join(available_topics[:-1])
                + f", or {available_topics[-1]}."
            ),
            sources=self._summary_docs[:2],
        )

    def _answer_churn_rate(self):
        if not self.churn_col:
            return QueryResponse("No churn column was detected in the dataset.")

        churn_rate = churn_flag(self.df[self.churn_col]).mean() * 100
        answer = f"Observed churn rate is {churn_rate:.2f}% across {len(self.df)} customers."
        recommendations = []

        if churn_rate >= 30:
            recommendations.append("Prioritize a save campaign for the highest-risk segment immediately.")
        elif churn_rate >= 15:
            recommendations.append("Review high-risk cohorts and launch targeted retention offers.")
        else:
            recommendations.append("Retention looks relatively stable; monitor shifts by segment and tenure.")

        return QueryResponse(
            answer=answer,
            sources=self._summary_docs[:2],
            metrics={"churn_rate": round(churn_rate, 2), "customer_count": int(len(self.df))},
            recommendations=recommendations,
        )

    def _answer_high_risk(self):
        risky = self._build_risky_subset()
        if risky is None:
            return QueryResponse(
                "Not enough risk-related columns were found to estimate likely churn customers."
            )

        share = (len(risky) / len(self.df)) * 100 if len(self.df) else 0
        sample_text = self._format_customer_sample(risky.head(5))
        recommendations = [
            "Target high-risk customers with proactive outreach and retention offers.",
            "Review support friction and pricing sensitivity for this cohort.",
        ]

        return QueryResponse(
            answer=(
                f"{len(risky)} customers ({share:.1f}% of the dataset) appear high risk based on "
                "tenure, charges, support, and contract signals."
            ),
            sources=self._summary_docs[2:4] + sample_text,
            metrics={"high_risk_count": int(len(risky)), "high_risk_share": round(share, 1)},
            recommendations=recommendations,
        )

    def _answer_drivers(self):
        parts = []
        recommendations = []

        if self.tenure_col is not None:
            short_tenure_pct = (self.df[self.tenure_col] < 12).mean() * 100
            parts.append(f"{short_tenure_pct:.1f}% of customers have tenure below 12 months")
            if short_tenure_pct >= 25:
                recommendations.append("Strengthen onboarding journeys for first-year customers.")

        if self.charges_col is not None:
            high_charge_pct = (self.df[self.charges_col] > self.df[self.charges_col].median()).mean() * 100
            parts.append(f"{high_charge_pct:.1f}% of customers are above the median monthly charge")
            recommendations.append("Test pricing, bundle, or loyalty interventions for high-charge customers.")

        if self.contract_col is not None:
            month_to_month_pct = (
                self.df[self.contract_col].astype(str).str.strip().str.lower().eq("month-to-month").mean() * 100
            )
            parts.append(f"{month_to_month_pct:.1f}% of customers are on month-to-month contracts")
            if month_to_month_pct >= 20:
                recommendations.append("Promote annual contract conversion for month-to-month users.")

        if self.support_col is not None:
            high_support_pct = (self.df[self.support_col] > 5).mean() * 100
            parts.append(f"{high_support_pct:.1f}% of customers have more than 5 support calls")
            if high_support_pct > 10:
                recommendations.append("Investigate service issues driving repeat support interactions.")

        if not parts:
            return QueryResponse("No strong churn driver hints could be generated from the available schema.")

        return QueryResponse(
            answer="Potential churn drivers include: " + "; ".join(parts) + ".",
            sources=self._summary_docs[:4],
            recommendations=recommendations[:3],
        )

    def _answer_contract_impact(self):
        if not self.contract_col or not self.churn_col:
            return QueryResponse(
                "Contract impact cannot be calculated because contract or churn columns are missing."
            )

        temp = self.df[[self.contract_col, self.churn_col]].copy()
        temp["_churn_flag"] = churn_flag(temp[self.churn_col])
        contract_summary = temp.groupby(self.contract_col)["_churn_flag"].mean().sort_values(ascending=False) * 100

        if contract_summary.empty:
            return QueryResponse("Contract impact could not be calculated.")

        top_contract = contract_summary.index[0]
        top_rate = contract_summary.iloc[0]
        sources = [
            f"{contract}: churn {rate:.2f}%"
            for contract, rate in contract_summary.head(3).items()
        ]

        return QueryResponse(
            answer=f"Customers on `{top_contract}` have the highest churn rate at {top_rate:.2f}%.",
            sources=sources,
            metrics={"highest_contract_churn": round(top_rate, 2)},
            recommendations=[
                "Build contract-specific retention offers for the most vulnerable plan type.",
                "Encourage long-term contract migration where value can be clearly shown.",
            ],
        )

    def _answer_pricing_impact(self):
        if not self.charges_col:
            return QueryResponse("Monthly charge data is not available in this dataset.")

        median_charge = self.df[self.charges_col].median()
        high_charge_pct = (self.df[self.charges_col] > median_charge).mean() * 100
        return QueryResponse(
            answer=(
                f"The median monthly charge is {median_charge:.2f}, and {high_charge_pct:.1f}% "
                "of customers sit above that level."
            ),
            sources=self._summary_docs[1:3],
            metrics={"median_monthly_charge": round(float(median_charge), 2)},
            recommendations=[
                "Review whether premium-priced customers need stronger bundled value or loyalty benefits."
            ],
        )

    def _answer_tenure_impact(self):
        if not self.tenure_col:
            return QueryResponse("Tenure data is not available in this dataset.")

        short_tenure_pct = (self.df[self.tenure_col] < 12).mean() * 100
        avg_tenure = self.df[self.tenure_col].mean()
        return QueryResponse(
            answer=(
                f"Average tenure is {avg_tenure:.1f} months, and {short_tenure_pct:.1f}% "
                "of customers have been with the company for less than 12 months."
            ),
            sources=self._summary_docs[0:2],
            metrics={"average_tenure": round(float(avg_tenure), 1)},
            recommendations=[
                "Improve first-year onboarding and proactive check-ins for newer customers."
            ],
        )

    def _build_risky_subset(self):
        risky_mask = None

        if self.tenure_col is not None:
            tenure_mask = self.df[self.tenure_col] < 12
            risky_mask = tenure_mask if risky_mask is None else (risky_mask | tenure_mask)

        if self.charges_col is not None:
            charges_mask = self.df[self.charges_col] > self.df[self.charges_col].median()
            risky_mask = charges_mask if risky_mask is None else (risky_mask | charges_mask)

        if self.support_col is not None:
            support_mask = self.df[self.support_col] > 5
            risky_mask = support_mask if risky_mask is None else (risky_mask | support_mask)

        if self.contract_col is not None:
            contract_mask = self.df[self.contract_col].astype(str).str.strip().str.lower().eq("month-to-month")
            risky_mask = contract_mask if risky_mask is None else (risky_mask | contract_mask)

        if risky_mask is None:
            return None

        return self.df[risky_mask]

    def _build_summary_documents(self):
        docs = []

        if self.churn_col is not None:
            churn_rate = churn_flag(self.df[self.churn_col]).mean() * 100
            docs.append(f"Dataset churn rate is {churn_rate:.2f}% across {len(self.df)} customers.")

        if self.tenure_col is not None:
            avg_tenure = self.df[self.tenure_col].mean()
            low_tenure_pct = (self.df[self.tenure_col] < 12).mean() * 100
            docs.append(
                f"Average tenure is {avg_tenure:.1f} months, with {low_tenure_pct:.1f}% of customers below 12 months."
            )

        if self.charges_col is not None:
            median_charge = self.df[self.charges_col].median()
            docs.append(f"Median monthly charge is {median_charge:.2f}.")

        if self.contract_col is not None:
            top_contract = self.df[self.contract_col].astype(str).value_counts().head(1)
            if not top_contract.empty:
                docs.append(
                    f"Most common contract type is {top_contract.index[0]} with {int(top_contract.iloc[0])} customers."
                )

        return docs

    def _format_customer_sample(self, sample_df):
        if sample_df.empty or not self.customer_col:
            return []

        items = []
        for _, row in sample_df.iterrows():
            items.append(f"High-risk sample customer: {row[self.customer_col]}")
        return items


class OpenAIChurnEngine:
    def __init__(self, df):
        self.df = df
        self.index = self._build_index(df)
        self.analytics_engine = SimpleChurnEngine(df)

    def query(self, question):
        analytics_response = self.analytics_engine.query(question)

        if self.index is None:
            return analytics_response

        try:
            response = self.index.as_query_engine(similarity_top_k=4).query(question)
            answer = str(response)
            source_nodes = getattr(response, "source_nodes", []) or []
            sources = []
            for node in source_nodes[:4]:
                text = getattr(getattr(node, "node", None), "text", "")
                if text:
                    sources.append(text[:220])

            return {
                "answer": answer or analytics_response["answer"],
                "sources": sources or analytics_response.get("sources", []),
                "metrics": analytics_response.get("metrics", {}),
                "recommendations": analytics_response.get("recommendations", []),
            }
        except Exception as exc:
            print("OpenAI query failed:", exc)
            return analytics_response

    def _build_index(self, df):
        documents = self._build_documents(df)
        if not documents:
            return None
        return VectorStoreIndex.from_documents(documents)

    def _build_documents(self, df):
        docs = []
        analytics_engine = SimpleChurnEngine(df)
        for text in analytics_engine._summary_docs:
            docs.append(Document(text=text, metadata={"doc_type": "dataset_summary"}))

        customer_col = analytics_engine.customer_col
        preview_columns = [col for col in [customer_col, analytics_engine.contract_col, analytics_engine.charges_col] if col]
        if analytics_engine.churn_col:
            preview_columns.append(analytics_engine.churn_col)

        if preview_columns:
            for _, row in df[preview_columns].head(150).iterrows():
                customer_name = str(row.get(customer_col, "unknown_customer")) if customer_col else "unknown_customer"
                row_text = ", ".join(f"{col}={row[col]}" for col in preview_columns)
                docs.append(
                    Document(
                        text=f"Customer profile for {customer_name}: {row_text}",
                        metadata={"doc_type": "customer_profile", "customer_id": customer_name},
                    )
                )

        return docs


def build_openai_engine(df):
    if not os.getenv("OPENAI_API_KEY"):
        return None

    try:
        from llama_index.embeddings.openai import OpenAIEmbedding
        from llama_index.llms.openai import OpenAI

        Settings.llm = OpenAI(model="gpt-4o-mini")
        Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
        return OpenAIChurnEngine(df)
    except Exception as exc:
        print("OpenAI engine setup failed:", exc)
        return None


def build_query_engine(df):
    engine = build_openai_engine(df)
    if engine:
        print("Using OpenAI analytics engine")
        return engine

    print("Using local analytics engine")
    return SimpleChurnEngine(df)
