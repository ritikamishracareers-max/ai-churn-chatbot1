"""Coordinator for the multi-agent churn analysis workflow."""

from multi_agent.agents.data_agent import DataAgent
from multi_agent.agents.insight_agent import InsightAgent
from multi_agent.agents.risk_agent import RiskAgent


class MultiAgentOrchestrator:
    """Coordinate dataset preparation, risk scoring, and insight generation."""

    def __init__(self, required_columns=None, risk_threshold=60.0) -> None:
        self.required_columns = required_columns
        self.risk_threshold = risk_threshold

        self.data_agent = DataAgent(required_columns=required_columns)
        self.risk_agent = RiskAgent(risk_threshold=risk_threshold)
        self.insight_agent = InsightAgent()

    def run(self, data_source):
        """Run the full analysis pipeline and return the final business summary."""
        prepared_data = self._prepare_data(data_source)
        risk_result = self._score_risk(prepared_data)
        final_result = self._generate_insights(prepared_data, risk_result)
        return self._attach_pipeline_metadata(final_result)

    def _prepare_data(self, data_source):
        """Load and validate the input dataset."""
        return self.data_agent.load(data_source)

    def _score_risk(self, prepared_data):
        """Generate customer-level churn risk analysis."""
        return self.risk_agent.analyze(prepared_data)

    def _generate_insights(self, prepared_data, risk_result):
        """Convert analytical output into insight-ready business summaries."""
        return self.insight_agent.summarize(prepared_data, risk_result)

    def _attach_pipeline_metadata(self, result):
        """Add lightweight pipeline context without breaking the existing response shape."""
        enriched = dict(result)
        enriched["pipeline_metadata"] = {
            "workflow": "data_preparation -> risk_scoring -> insight_generation",
            "risk_threshold": self.risk_threshold,
            "required_columns": self.required_columns or [],
            "agents_used": ["DataAgent", "RiskAgent", "InsightAgent"],
        }
        return enriched
