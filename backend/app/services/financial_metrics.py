import re


class FinancialMetricDetector:

    METRICS = {
        "revenue": [
            "revenue",
            "net sales",
            "sales",
        ],
        "net_income": [
            "net income",
            "profit",
            "earnings",
        ],
        "operating_income": [
            "operating income",
            "operating profit",
        ],
        "eps": [
            "eps",
            "earnings per share",
        ],
        "cash_flow": [
            "cash flow",
            "operating cash flow",
        ],
        "assets": [
            "assets",
            "total assets",
        ],
        "liabilities": [
            "liabilities",
            "total liabilities",
        ],
    }

    def detect_metric(self, question: str):
        """
        Return the first configured metric mentioned in the question.

        A keyword that only appears inside a longer keyword of another
        metric is ignored, so "earnings per share" maps to eps rather
        than to net_income via "earnings", and "operating profit" maps
        to operating_income rather than to net_income via "profit".
        When several metrics are genuinely mentioned, the configured
        metric order still decides.
        """

        question = question.lower()

        matches: list[tuple[str, int, int]] = []

        for metric, keywords in self.METRICS.items():
            for keyword in keywords:
                for match in re.finditer(
                    rf"\b{re.escape(keyword)}\b",
                    question,
                ):
                    matches.append(
                        (metric, match.start(), match.end())
                    )

        detected_metrics = {
            metric
            for metric, start, end in matches
            if not any(
                other_metric != metric
                and other_start <= start
                and end <= other_end
                and (other_end - other_start) > (end - start)
                for other_metric, other_start, other_end in matches
            )
        }

        for metric in self.METRICS:
            if metric in detected_metrics:
                return metric

        return None


if __name__ == "__main__":

    detector = FinancialMetricDetector()

    tests = [
        "What was Apple's revenue?",
        "Show Microsoft's net income.",
        "Compare operating income.",
        "What is EPS?",
        "Cash flow?",
        "How many employees does Apple have?",
    ]

    for question in tests:
        print(question)
        print(detector.detect_metric(question))
        print()