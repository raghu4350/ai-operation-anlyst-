"""
Unit tests for src/generate_tickets.py

Tests cover:
- Helper functions (clamp_int, sla_target_days, sample_aging_days)
- Expected columns in generated output
- Priority distribution roughly matches configured weights
- SLA targets match expected values per priority/type combo
- Breach labels are consistent with aging vs target (within noise tolerance)
"""

import random

import pytest

from generate_tickets import clamp_int, sla_target_days, sample_aging_days


# ---------- Expected schema ----------

EXPECTED_COLUMNS = [
    "ticket_id", "opened_date", "region", "site", "technician",
    "ticket_type", "category", "priority", "aging_days",
    "sla_target_days", "sla_breach", "description",
]


# ---------- clamp_int ----------

class TestClampInt:
    def test_within_range(self):
        assert clamp_int(5.4, 0, 10) == 5

    def test_below_lower_bound(self):
        assert clamp_int(-3.0, 0, 45) == 0

    def test_above_upper_bound(self):
        assert clamp_int(100.0, 0, 45) == 45

    def test_rounds_correctly(self):
        assert clamp_int(2.5, 0, 10) == 2  # banker's rounding
        assert clamp_int(3.5, 0, 10) == 4


# ---------- sla_target_days ----------

class TestSLATargetDays:
    @pytest.mark.parametrize("priority,expected", [
        ("Critical", 2), ("High", 5), ("Medium", 10), ("Low", 15),
    ])
    def test_incident_targets(self, priority, expected):
        assert sla_target_days(priority, "Incident") == expected

    @pytest.mark.parametrize("priority,expected", [
        ("Critical", 5), ("High", 7), ("Medium", 14), ("Low", 21),
    ])
    def test_quote_targets(self, priority, expected):
        assert sla_target_days(priority, "Quote") == expected


# ---------- sample_aging_days ----------

class TestSampleAgingDays:
    def test_always_within_bounds(self):
        """aging_days must be clamped to [0, 45]."""
        for _ in range(1000):
            priority = random.choice(["Low", "Medium", "High", "Critical"])
            ticket_type = random.choice(["Incident", "Quote"])
            days = sample_aging_days(priority, ticket_type)
            assert 0 <= days <= 45

    def test_critical_tends_low(self):
        """Critical tickets should average fewer aging days than Low tickets."""
        random.seed(42)
        critical_days = [sample_aging_days("Critical", "Incident") for _ in range(500)]
        low_days = [sample_aging_days("Low", "Incident") for _ in range(500)]
        assert sum(critical_days) / len(critical_days) < sum(low_days) / len(low_days)

    def test_quotes_age_longer(self):
        """Quotes should average more aging days than Incidents for the same priority."""
        random.seed(42)
        incident_days = [sample_aging_days("Medium", "Incident") for _ in range(500)]
        quote_days = [sample_aging_days("Medium", "Quote") for _ in range(500)]
        assert sum(quote_days) / len(quote_days) > sum(incident_days) / len(incident_days)


# ---------- Dataset-level tests ----------

class TestDatasetColumns:
    def test_has_expected_columns(self, dataset):
        for col in EXPECTED_COLUMNS:
            assert col in dataset.columns, f"Missing column: {col}"

    def test_no_extra_columns(self, dataset):
        extra = set(dataset.columns) - set(EXPECTED_COLUMNS)
        assert not extra, f"Unexpected columns: {extra}"

    def test_row_count(self, dataset):
        assert len(dataset) == 15000


class TestPriorityDistribution:
    """Priority weights are [52, 30, 16, 2] for [Low, Medium, High, Critical].
    With 15K rows, allow +/- 3 percentage points of tolerance."""

    EXPECTED_PCT = {"Low": 52, "Medium": 30, "High": 16, "Critical": 2}
    TOLERANCE = 3.0

    def test_priority_distribution(self, dataset):
        actual_pct = (dataset["priority"].value_counts(normalize=True) * 100)
        for priority, expected in self.EXPECTED_PCT.items():
            actual = actual_pct.get(priority, 0)
            assert abs(actual - expected) < self.TOLERANCE, (
                f"{priority}: expected ~{expected}%, got {actual:.1f}%"
            )


class TestSLATargetsInDataset:
    """Every row's sla_target_days should match the function output for its priority/type."""

    def test_sla_targets_match(self, dataset):
        for _, row in dataset.sample(n=500, random_state=42).iterrows():
            expected = sla_target_days(row["priority"], row["ticket_type"])
            assert row["sla_target_days"] == expected, (
                f"Ticket {row['ticket_id']}: expected SLA target {expected}, "
                f"got {row['sla_target_days']} (priority={row['priority']}, type={row['ticket_type']})"
            )


class TestBreachLabels:
    """Breach labels should be mostly consistent with aging > target,
    but noise means up to ~15% of would-breach and ~5% of safe tickets can flip."""

    def test_breach_values_are_binary(self, dataset):
        assert set(dataset["sla_breach"].unique()).issubset({0, 1})

    def test_most_breaches_are_over_target(self, dataset):
        """Of tickets labeled breach=1, the vast majority should have aging > target."""
        breached = dataset[dataset["sla_breach"] == 1]
        over_target = (breached["aging_days"] > breached["sla_target_days"]).mean()
        # At most 5% noise flips safe->breach, so >= 80% of breach=1 should be genuinely over target
        assert over_target >= 0.80, f"Only {over_target:.1%} of breached tickets are over target"

    def test_most_non_breaches_are_under_target(self, dataset):
        """Of tickets labeled breach=0, the vast majority should have aging <= target."""
        non_breached = dataset[dataset["sla_breach"] == 0]
        under_or_at_target = (non_breached["aging_days"] <= non_breached["sla_target_days"]).mean()
        # At most 15% noise flips breach->safe, so >= 80% of breach=0 should be genuinely under target
        assert under_or_at_target >= 0.80, f"Only {under_or_at_target:.1%} of non-breached tickets are at/under target"

    def test_noise_is_present(self, dataset):
        """Verify that at least some noise flips exist (breach label disagrees with deterministic rule)."""
        deterministic = (dataset["aging_days"] > dataset["sla_target_days"]).astype(int)
        mismatches = (dataset["sla_breach"] != deterministic).sum()
        # With 15K rows and ~10-15% / 5% flip rates, expect at least a few hundred mismatches
        assert mismatches > 50, f"Only {mismatches} noise flips found — noise may not be working"
