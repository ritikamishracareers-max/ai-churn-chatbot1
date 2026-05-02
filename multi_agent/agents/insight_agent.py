"""Agent responsible for business-facing insights."""


class InsightAgent:
    """Convert technical churn analysis into business-friendly application output."""

    def summarize(self, prepared_data, risk_result):
        """Build the final response payload for dashboards and AI experiences."""
        profile = prepared_data["profile"]
        summary = risk_result["summary"]
        top_drivers = risk_result["top_drivers"]

        return {
            "status": "success",
            "dataset_profile": profile,
            "risk_summary": summary,
            "high_risk_preview": risk_result["high_risk_preview"],
            "top_drivers": top_drivers,
            "scored_dataset": risk_result["scored_dataset"],
            "insights": self._build_insights(profile, summary, top_drivers),
            "business_summary": self._build_business_summary(profile, summary, top_drivers),
            "recommended_actions": self._build_recommended_actions(summary, top_drivers),
        }

    def _build_insights(self, profile, summary, top_drivers):
        """Generate short, app-friendly insight sentences."""
        insights = [
            f"Dataset contains {profile['row_count']} rows and {profile['column_count']} columns.",
        ]

        churn_rate = summary.get("observed_churn_rate")
        if churn_rate is not None:
            insights.append(f"Observed churn rate is {churn_rate}%.")

        high_risk_share = summary.get("high_risk_share")
        if high_risk_share is not None:
            insights.append(f"{high_risk_share}% of records are currently flagged as high risk.")

        if top_drivers:
            top_driver = top_drivers[0]
            insights.append(
                f"Strongest churn driver detected: {top_driver['feature']} ({top_driver['reason']})."
            )
        else:
            insights.append("No strong numeric or categorical churn drivers could be inferred.")

        return insights

    def _build_business_summary(self, profile, summary, top_drivers):
        """Create a concise business-facing overview for executive use."""
        churn_rate = summary.get("observed_churn_rate")
        high_risk_share = summary.get("high_risk_share")

        headline_parts = [f"{profile['row_count']} customers analyzed"]
        if churn_rate is not None:
            headline_parts.append(f"{churn_rate}% observed churn")
        if high_risk_share is not None:
            headline_parts.append(f"{high_risk_share}% high-risk segment")

        summary_text = " | ".join(headline_parts)

        if top_drivers:
            lead_driver = top_drivers[0]
            driver_text = f"Primary driver: {lead_driver['feature']} ({lead_driver['reason']})."
        else:
            driver_text = "Primary churn driver could not be confidently identified."

        return {
            "headline": summary_text,
            "driver_summary": driver_text,
        }

    def _build_recommended_actions(self, summary, top_drivers):
        """Translate churn signals into practical next-step business actions."""
        actions = []

        high_risk_share = summary.get("high_risk_share")
        if high_risk_share is not None:
            if high_risk_share >= 30:
                actions.append("Launch an immediate retention campaign for the high-risk segment.")
            elif high_risk_share >= 15:
                actions.append("Prioritize outreach for medium and high-risk customers.")

        if top_drivers:
            lead_driver = top_drivers[0]
            feature_name = str(lead_driver.get("feature", "")).lower()

            if "contract" in feature_name:
                actions.append("Offer incentives for customers to move to longer-term contracts.")
            elif "charge" in feature_name or "price" in feature_name:
                actions.append("Review pricing sensitivity and create loyalty or bundle offers.")
            elif "tenure" in feature_name:
                actions.append("Improve onboarding and first-year customer engagement journeys.")
            else:
                actions.append("Review the leading churn driver and align a targeted retention playbook.")

        if not actions:
            actions.append("Monitor the current dataset and refine churn signals with more business features.")

        return actions
