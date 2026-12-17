# Generates a synthetic ITSM ticket dataset (15K rows) with realistic
# distributions for priority, ticket type, category, aging, and SLA targets.
# Noise is injected into breach labels to simulate real-world variance.

import pandas as pd
import random
from pathlib import Path
from faker import Faker
from datetime import datetime, timedelta

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

fake = Faker()

# Categorical value pools
regions = ["East", "Central", "West"]
ticket_types = ["Incident", "Quote"]
priorities = ["Low", "Medium", "High", "Critical"]
categories = ["Print", "VTC", "Network", "Endpoint", "Access", "Other"]

# Scale: 75 technicians across 500 sites
technicians = [f"Tech_{i:03d}" for i in range(1, 76)]
sites = [f"Site_{i:04d}" for i in range(1, 501)]

# Weighted distributions — modeled after real enterprise ITSM queues
priority_weights = [52, 30, 16, 2]  # Critical is very rare (2%)
ticket_type_weights = [78, 22]      # Incidents far more common than Quotes

category_weights = {
    "Print": 28, "VTC": 18, "Network": 15, "Endpoint": 20, "Access": 8, "Other": 11
}

def clamp_int(x: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(x))))

def sample_aging_days(priority: str, ticket_type: str) -> int:
    """
    More realistic: priority influences aging distribution.
    Critical tends to be handled fast; Low can sit longer; Quotes often sit longer than Incidents.
    """
    # Base mean & std by priority
    if priority == "Critical":
        mean, std = 2.0, 2.0
    elif priority == "High":
        mean, std = 5.0, 3.0
    elif priority == "Medium":
        mean, std = 9.0, 5.0
    else:  # Low
        mean, std = 14.0, 6.0

    # Quotes typically age longer than incidents
    if ticket_type == "Quote":
        mean += 4.0

    # Gaussian adds natural clustering + variability
    days = random.gauss(mean, std)

    # Occasional long-tail outliers (real queues always have these)
    if random.random() < 0.03:
        days += random.randint(10, 25)

    return clamp_int(days, 0, 45)

def sla_target_days(priority: str, ticket_type: str) -> int:
    """
    Optional: SLA targets depend on priority and type.
    """
    if ticket_type == "Quote":
        return {"Critical": 5, "High": 7, "Medium": 14, "Low": 21}[priority]
    return {"Critical": 2, "High": 5, "Medium": 10, "Low": 15}[priority]

def generate_dataset(n=15000):
    """Build n synthetic tickets with weighted random attributes and noisy breach labels."""
    rows = []
    now = datetime.now()

    for _ in range(n):
        region = random.choice(regions)
        ticket_type = random.choices(ticket_types, weights=ticket_type_weights)[0]
        priority = random.choices(priorities, weights=priority_weights)[0]
        category = random.choices(categories, weights=[category_weights[c] for c in categories])[0]

        aging_days = sample_aging_days(priority, ticket_type)

        tech = random.choice(technicians)
        site = random.choice(sites)

        target = sla_target_days(priority, ticket_type)

        # Deterministic baseline
        should_breach = aging_days > target

        # Add realistic noise: technician intervention can save ~10-15% of
        # would-breach tickets, while dependency chains / missed escalations
        # cause ~5% of safe tickets to breach unexpectedly.
        if should_breach and random.random() < random.uniform(0.10, 0.15):
            breach = 0  # Saved by technician intervention or customer escalation
        elif not should_breach and random.random() < 0.05:
            breach = 1  # Missed due to dependency chains or workload spikes
        else:
            breach = 1 if should_breach else 0

        # Back-date opened_date from now by aging_days (plus random hours/minutes for realism)
        opened_date = (now - timedelta(days=aging_days, hours=random.randint(0, 23), minutes=random.randint(0, 59))).date().isoformat()

        clean_note = fake.sentence(nb_words=12).replace("\r", " ").replace("\n", " ")
        description = f"{category} issue reported at {site}. Notes: {clean_note}"

        rows.append({
            "ticket_id": fake.uuid4(),
            "opened_date": opened_date,
            "region": region,
            "site": site,
            "technician": tech,
            "ticket_type": ticket_type,
            "category": category,
            "priority": priority,
            "aging_days": aging_days,
            "sla_target_days": target,
            "sla_breach": breach,
            "description": description
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(DATA_DIR / "synthetic_tickets.csv", index=False)
    print("Created synthetic_tickets.csv with", len(df), "rows")
    print("Priority distribution (%):")
    print((df["priority"].value_counts(normalize=True) * 100).round(2).to_string())

