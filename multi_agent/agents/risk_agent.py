"""Agent responsible for churn risk analysis."""

from multi_agent.tools.risk_tools import build_risk_result


class RiskAgent:
    """Generate customer risk scoring outputs from prepared churn data."""

    def __init__(self, risk_threshold=60.0) -> None:
        self.risk_threshold = float(risk_threshold)

    def analyze(self, prepared_data):
        """Create a structured churn risk result for downstream insight generation."""
        risk_result = self._build_risk_result(prepared_data)
        return self._attach_risk_metadata(risk_result)

    def _build_risk_result(self, prepared_data):
        """Run the core risk scoring logic using the shared risk tools."""
        return build_risk_result(prepared_data, risk_threshold=self.risk_threshold)

    def _attach_risk_metadata(self, risk_result):
        """Attach lightweight configuration context to the final risk result."""
        enriched = dict(risk_result)
        enriched["risk_metadata"] = {
            "risk_threshold": self.risk_threshold,
            "scoring_mode": "rule_based",
            "agent": "RiskAgent",
        }
        return enriched
