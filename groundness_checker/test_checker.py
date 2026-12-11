import unittest
from checker import check_grounding


POLICY_DOC = (
    "Customers may return unworn items within 30 days of delivery for a full refund. "
    "Return shipping costs $8 and is deducted from the refund. "
    "Final sale items and gift cards are non-refundable. "
    "Exchanges are only available for domestic orders."
)


class TestGroundingChecker(unittest.TestCase):
    def test_1_fully_supported(self):
        """Core Case 1: Fully grounded answer."""
        answer = (
            "You can return unworn items within 30 days of delivery for a full refund. "
            "An $8 return shipping fee is deducted from the refund."
        )
        report = check_grounding(POLICY_DOC, answer)
        self.assertEqual(report.overall_status, "GROUNDED")
        self.assertTrue(all(v.verdict == "SUPPORTED" for v in report.claim_verdicts))

    def test_2_unsupported_hallucination(self):
        """Core Case 2: Confident wrong answer adding unstated policy perks."""
        answer = (
            "We offer complimentary courier pickup from your doorstep and automatic store credit bonuses."
        )
        report = check_grounding(POLICY_DOC, answer)
        self.assertEqual(report.overall_status, "UNGROUNDED")
        self.assertTrue(all(v.verdict == "UNSUPPORTED" for v in report.claim_verdicts))

    def test_3_in_between_partially_grounded(self):
        """Core Case 3: Mix of accurate policy info and invented extra rules."""
        answer = (
            "Customers can return unworn items within 30 days of delivery for a full refund, "
            "and we also include a free loyalty voucher with every return."
        )
        report = check_grounding(POLICY_DOC, answer)
        self.assertEqual(report.overall_status, "PARTIALLY_GROUNDED")
        verdicts = [v.verdict for v in report.claim_verdicts]
        self.assertIn("SUPPORTED", verdicts)
        self.assertIn("UNSUPPORTED", verdicts)

    def test_4_stretch_contradicts_reference(self):
        """Stretch Case: Direct numeric & antonym contradiction."""
        answer = (
            "Customers have 60 days to return items, and gift cards are refundable."
        )
        report = check_grounding(POLICY_DOC, answer)
        verdicts = [v.verdict for v in report.claim_verdicts]
        self.assertEqual(verdicts, ["CONTRADICTS", "CONTRADICTS"])

    def test_5_stretch_off_topic(self):
        """Stretch Case: Completely unrelated response."""
        answer = "Our flagship retail store in Chicago opens at 9 AM on weekdays."
        report = check_grounding(POLICY_DOC, answer)
        self.assertEqual(report.overall_status, "UNGROUNDED")
        self.assertEqual(report.claim_verdicts[0].verdict, "UNSUPPORTED")

    def test_6_stretch_missing_required_facts(self):
        """Stretch Case: Answer is truthful but omits critical conditions."""
        answer = "You can return unworn items within 30 days of delivery for a full refund."
        required = ["Return shipping costs $8 and is deducted from the refund."]
        report = check_grounding(POLICY_DOC, answer, required_facts=required)
        self.assertEqual(report.overall_status, "PARTIALLY_GROUNDED")
        self.assertEqual(len(report.missing_required_facts), 1)


if __name__ == "__main__":
    unittest.main()