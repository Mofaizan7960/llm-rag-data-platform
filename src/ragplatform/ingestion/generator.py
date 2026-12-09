"""Synthetic source-system generator for support tickets.

Simulates a helpdesk (think Zendesk/Freshdesk) that exports a JSON-lines file per day into
a landing zone. The data is *deliberately messy* so the silver layer has real work to do:

* inconsistent casing / synonyms for enums (``"E-mail"``, ``"Live Chat"``, ``"PRO "``)
* three different timestamp formats
* CDC-style updates: the same ticket re-appears in a later export with a new status
* exact duplicate records (replayed events)
* records without a primary key, corrupt JSON lines, impossible timestamps
* invalid CSAT values (``"N/A"``, 0, 7)
* PII in free text: emails, phone numbers, card numbers, API tokens, IPs, names
"""

from __future__ import annotations

import json
import random
import string
from dataclasses import dataclass
from datetime import datetime, timedelta

from ragplatform.config import Settings

FIRST_NAMES = [
    "Aisha", "Liam", "Mei", "Carlos", "Fatima", "Noah", "Priya", "Lukas", "Sofia", "Kenji",
    "Amara", "Ethan", "Zara", "Mateo", "Ingrid", "Omar", "Chloe", "Ravi", "Elena", "Kwame",
]
LAST_NAMES = [
    "Khan", "Murphy", "Chen", "Silva", "Hassan", "Walker", "Patel", "Schmidt", "Rossi", "Tanaka",
    "Okafor", "Brown", "Ali", "Garcia", "Larsen", "Haddad", "Dubois", "Iyer", "Popescu", "Mensah",
]

CHANNEL_VARIANTS = {
    "email": ["email", "Email", "E-mail", "EMAIL"],
    "chat": ["chat", "Live Chat", "CHAT"],
    "phone": ["phone", "Phone", "call"],
    "web": ["web", "Web Form", "webform"],
}
PLAN_VARIANTS = {
    "free": ["free", "Free", "FREE"],
    "pro": ["pro", "Pro", "PRO "],
    "business": ["business", "Business", "biz"],
}
STATUS_VARIANTS = {
    "open": ["open", "Open"],
    "pending": ["pending", "In Progress"],
    "resolved": ["resolved", "Resolved", "solved"],
    "closed": ["closed", "Closed"],
}
PRIORITY_VARIANTS = ["low", "medium", "high", "urgent", "High", "URGENT", None]

NEGATIVE_CLOSERS = [
    "This is really frustrating.",
    "Honestly this is unacceptable for a paid product.",
    "I'm seriously considering switching to another provider and cancelling.",
    "Very disappointed with the service lately.",
]
POSITIVE_CLOSERS = [
    "Thanks so much for your help!",
    "Love the product otherwise, thanks!",
    "Appreciate the quick support as always.",
]
NEUTRAL_CLOSERS = ["Thanks.", "Let me know what you need from me.", ""]

# category -> list of (subject, [body variants], resolution note)
TEMPLATES: dict[str, list[tuple[str, list[str], str]]] = {
    "billing": [
        (
            "Charged twice for my {plan} subscription",
            [
                "I was charged twice this month for my {plan} plan. Please refund the duplicate "
                "charge.",
                "My bank statement shows two identical charges from AcmeCloud on the same day "
                "for the {plan} plan.",
            ],
            "Confirmed a duplicate charge caused by a billing error and issued a full refund "
            "(5-10 business days).",
        ),
        (
            "Refund request for annual renewal",
            [
                "My annual plan renewed {n} days ago but I no longer need it. Can I get a refund?",
                "I forgot to cancel before the yearly renewal. Is a refund possible?",
            ],
            "Renewal was within the 14-day window for annual plans, so a full refund was issued.",
        ),
        (
            "Payment failed and account downgraded",
            [
                "My card expired, the payment failed and now my account says it was downgraded "
                "to Free and is read-only.",
                "I got emails about a failed payment and now I can't upload anything.",
            ],
            "Customer updated the card; payment succeeded and the plan was restored. Explained "
            "the 7-day grace period.",
        ),
        (
            "How do I add a VAT ID to invoices?",
            [
                "Our finance team needs our VAT ID and company address on every invoice. Where "
                "do I add it?",
            ],
            "Pointed to Settings > Billing > Invoices to add VAT ID; regenerated past invoices.",
        ),
        (
            "Cancel monthly plan and prorated refund",
            [
                "I want to cancel my monthly {plan} plan today and get a prorated refund for the "
                "rest of the month.",
            ],
            "Explained monthly payments are not prorated; cancellation set for end of cycle.",
        ),
    ],
    "sync": [
        (
            "Desktop client shows error {code}",
            [
                "The desktop app keeps showing error {code} and nothing is syncing on my laptop.",
                "Since this morning I get {code} on my work PC and files are not uploading.",
            ],
            "Walked through the fix for {code} from the sync troubleshooting guide; sync "
            "resumed.",
        ),
        (
            "Sync stuck on indexing for days",
            [
                "Sync has been stuck on 'Indexing' for {n} days. I have around 400,000 files.",
                "The client says Preparing... forever and never finishes indexing.",
            ],
            "Rebuilt the sync index from Preferences > Advanced; indexing completed overnight.",
        ),
        (
            "Lots of conflicted copy files",
            [
                "My folders are full of files called '(conflicted copy)'. What is going on?",
                "Every time my colleague and I edit the spreadsheet we get a conflicted copy.",
            ],
            "Explained conflicted copies and advised letting sync finish before editing on "
            "another device.",
        ),
        (
            "Large video file will not upload",
            [
                "I am trying to sync a 70 GB video project and it fails with error E3003.",
            ],
            "Files above 50 GB cannot sync; customer split the project into smaller archives.",
        ),
    ],
    "sharing": [
        (
            "Share link stopped working",
            [
                "A share link I sent to a client stopped working, they get an expired page.",
                "Clients say my shared folder link is dead, I never deleted it.",
            ],
            "Link had an expiry date configured; created a new link with a later expiry.",
        ),
        (
            "Cannot transfer ownership to client",
            [
                "I want to transfer ownership of a project folder to my client's account but it "
                "is not allowed.",
            ],
            "Business plans only allow ownership transfer inside the organization; advised "
            "sharing a copy.",
        ),
        (
            "External sharing is disabled message",
            [
                "When I try to share with a partner I see 'External sharing is disabled by your "
                "administrator'.",
            ],
            "Admin had disabled external sharing; customer contacted their admin to allow the "
            "partner domain.",
        ),
    ],
    "security": [
        (
            "Need SAML SSO with Okta",
            [
                "We are rolling out Okta company-wide and need SAML single sign-on for our "
                "{n} users.",
                "How do we configure SSO with Microsoft Entra ID for our Business account?",
            ],
            "Shared SSO configuration steps in Admin Console > Security > Single sign-on; SSO "
            "is live.",
        ),
        (
            "Suspicious login alert",
            [
                "I received a suspicious login alert from a country I have never been to. My IP "
                "is {ip}. Was my account hacked?",
            ],
            "Customer changed password, signed out all sessions and enabled 2FA; no data "
            "accessed.",
        ),
        (
            "SOC 2 report for vendor review",
            [
                "Our security team needs your latest SOC 2 Type II report and a DPA for GDPR "
                "before we sign.",
            ],
            "Provided Trust Center access after NDA; DPA signed.",
        ),
        (
            "Is our data stored in the EU?",
            [
                "We are a German company and need all of our data stored in the EU. Where is it "
                "stored now?",
            ],
            "Organization was created in the US region; scheduled a region migration (up to "
            "14 days).",
        ),
    ],
    "api": [
        (
            "Getting 429 Too Many Requests",
            [
                "Our integration gets HTTP 429 errors constantly when syncing files through the "
                "API.",
                "The API keeps rate limiting our backup job with 429 responses.",
            ],
            "Explained per-plan rate limits and Retry-After header; customer added backoff.",
        ),
        (
            "Webhook signature validation failing",
            [
                "We cannot validate the X-Acme-Signature header on webhooks, the HMAC never "
                "matches.",
            ],
            "Customer was hashing re-serialized JSON; switched to the raw request body and "
            "validation passed.",
        ),
        (
            "API token stopped working",
            [
                "Our API token {token} suddenly returns 401 unauthorized after working for months.",
            ],
            "Token had reached the 90-day expiry; customer created a new token and rotated "
            "secrets.",
        ),
    ],
    "account": [
        (
            "Lost phone with 2FA app",
            [
                "I lost my phone with my authenticator app and I don't have recovery codes. I "
                "can't log in at all!",
            ],
            "Started identity verification; access restored after 4 business days.",
        ),
        (
            "Account locked after failed logins",
            [
                "My account says it is locked after too many failed sign-in attempts.",
            ],
            "Explained the 30-minute lockout; customer reset password to unlock immediately.",
        ),
        (
            "Please delete my account and data",
            [
                "Please permanently delete my account and all my data under GDPR.",
            ],
            "Processed GDPR erasure request; account scheduled for deletion after 30-day grace "
            "period.",
        ),
        (
            "Password reset email never arrives",
            [
                "I requested a password reset three times but the email never arrives.",
            ],
            "Reset emails were in spam; customer reset password within the 1-hour window.",
        ),
    ],
    "mobile": [
        (
            "Camera uploads stopped on Android",
            [
                "Camera uploads stopped working on my Android phone about a week ago.",
                "My photos are not backing up anymore from my phone.",
            ],
            "Set battery usage to Unrestricted for the app; camera uploads resumed.",
        ),
        (
            "iOS app crashes on launch",
            [
                "After the latest update the iPhone app crashes immediately when I open it.",
            ],
            "Customer updated to the latest version and reinstalled; crash resolved.",
        ),
        (
            "Offline files will not open",
            [
                "Files I marked as available offline don't open on the plane.",
            ],
            "Files had not finished downloading; advised waiting for the check mark before "
            "going offline.",
        ),
    ],
}

SYNC_CODES = ["E1001", "E2002", "E4004", "E5005"]
TS_FORMATS = ["%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M"]


@dataclass
class GenerationSummary:
    files: list[str]
    records: int
    unique_tickets: int


def _fmt_ts(rng: random.Random, dt: datetime) -> str:
    return dt.strftime(rng.choice(TS_FORMATS))


def _random_token(rng: random.Random) -> str:
    return "acme_" + "".join(rng.choices(string.ascii_letters + string.digits, k=24))


def _build_body(rng: random.Random, template_body: str, ctx: dict, sentiment: str) -> str:
    body = template_body.format(**ctx)
    closer = rng.choice(
        {"negative": NEGATIVE_CLOSERS, "positive": POSITIVE_CLOSERS}.get(sentiment, NEUTRAL_CLOSERS)
    )
    extras = []
    if rng.random() < 0.35:
        extras.append(f"You can reach me at {ctx['email']}.")
    if rng.random() < 0.20:
        extras.append(f"My phone number is {ctx['phone']}.")
    if rng.random() < 0.04:
        extras.append("The card I used is 4111 1111 1111 1111.")
    parts = [body, *extras, closer]
    if rng.random() < 0.5:
        parts.append(f"Thanks, {ctx['name']}")
    return " ".join(p for p in parts if p)


def generate_tickets(
    settings: Settings, n_tickets: int = 240, n_batches: int = 3, seed: int = 42
) -> GenerationSummary:
    if n_batches < 2 or n_tickets < 10 * n_batches:
        raise ValueError("need n_batches >= 2 and at least 10 tickets per batch")
    rng = random.Random(seed)
    out_dir = settings.landing_dir / "tickets"
    out_dir.mkdir(parents=True, exist_ok=True)

    start = datetime(2026, 9, 1, 8, 0, 0)
    span_minutes = int(timedelta(days=90).total_seconds() // 60)
    categories = list(TEMPLATES)

    tickets = []
    for i in range(1, n_tickets + 1):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        name = f"{first} {last}"
        category = rng.choices(categories, weights=[22, 26, 12, 12, 10, 11, 7])[0]
        subject_t, bodies, resolution_t = rng.choice(TEMPLATES[category])
        sentiment = rng.choices(["negative", "neutral", "positive"], weights=[35, 45, 20])[0]
        plan = rng.choices(["free", "pro", "business"], weights=[30, 45, 25])[0]
        ctx = {
            "name": name,
            "email": f"{first}.{last}{rng.randint(1, 99)}@example.com".lower(),
            "phone": f"+1 555-01{rng.randint(0, 9)}-{rng.randint(1000, 9999)}",
            "plan": plan.capitalize(),
            "code": rng.choice(SYNC_CODES),
            "n": rng.randint(2, 60),
            "ip": f"203.0.113.{rng.randint(1, 254)}",
            "token": _random_token(rng),
        }
        created = start + timedelta(minutes=rng.randint(0, span_minutes))
        final_status = rng.choices(
            ["resolved", "closed", "pending", "open"], weights=[55, 20, 10, 15]
        )[0]
        resolved_at = None
        if final_status in ("resolved", "closed"):
            resolved_at = created + timedelta(minutes=rng.randint(20, 60 * 24 * 6))
        csat: object = None
        if resolved_at is not None:
            roll = rng.random()
            if roll < 0.70:
                base = {"negative": 2, "neutral": 4, "positive": 5}[sentiment]
                csat = max(1, min(5, base + rng.choice([-1, 0, 0, 1])))
            elif roll < 0.80:
                csat = "N/A"
            elif roll < 0.85:
                csat = rng.choice([0, 7])

        tickets.append(
            {
                "ticket_id": f"TCK-{i:05d}",
                "customer_id": f"CUST-{rng.randint(1, 120):04d}",
                "customer_name": name,
                "customer_email": ctx["email"],
                "plan": rng.choice(PLAN_VARIANTS[plan]),
                "channel": rng.choice(CHANNEL_VARIANTS[rng.choice(list(CHANNEL_VARIANTS))]),
                "subject": subject_t.format(**ctx),
                "body": _build_body(rng, rng.choice(bodies), ctx, sentiment),
                "priority": rng.choice(PRIORITY_VARIANTS),
                "_final_status": final_status,
                "_created": created,
                "_resolved": resolved_at,
                "csat": csat,
                "resolution_note": resolution_t.format(**ctx),
            }
        )

    tickets.sort(key=lambda t: t["_created"])
    batch_size = -(-len(tickets) // n_batches)  # ceil division
    batches: list[list[dict]] = [[] for _ in range(n_batches)]
    batch_last_created = [start] * n_batches

    for idx, t in enumerate(tickets):
        b = idx // batch_size
        created, resolved = t["_created"], t["_resolved"]
        batch_last_created[b] = max(batch_last_created[b], created)
        base = {k: v for k, v in t.items() if not k.startswith("_")}
        base["created_at"] = _fmt_ts(rng, created)
        is_done = t["_final_status"] in ("resolved", "closed")

        # CDC: some finished tickets first appear "open" and get resolved in a later export.
        if is_done and b < n_batches - 1 and rng.random() < 0.30:
            first = dict(base, status=rng.choice(STATUS_VARIANTS["open"]), csat=None,
                         resolution_note=None, resolved_at=None,
                         updated_at=_fmt_ts(rng, created))
            batches[b].append(first)
            later = dict(base, status=rng.choice(STATUS_VARIANTS[t["_final_status"]]),
                         resolved_at=_fmt_ts(rng, resolved), updated_at=_fmt_ts(rng, resolved))
            batches[rng.randint(b + 1, n_batches - 1)].append(later)
        else:
            rec = dict(base, status=rng.choice(STATUS_VARIANTS[t["_final_status"]]),
                       resolved_at=_fmt_ts(rng, resolved) if resolved else None,
                       updated_at=_fmt_ts(rng, resolved or created))
            if not is_done:
                rec["resolution_note"] = None
            batches[b].append(rec)

        if rng.random() < 0.03:  # replayed event -> exact duplicate
            batches[b].append(dict(batches[b][-1]))

    # Data-quality landmines.
    batches[0].append(dict(batches[0][0], ticket_id=None))  # missing primary key
    batches[1].append(dict(batches[1][0], ticket_id="", subject="(no subject)"))
    bad = dict(batches[1][1], ticket_id="TCK-90001", status="resolved")
    bad["created_at"], bad["resolved_at"] = "2026-11-25 10:00:00", "2026-09-01 00:00:00"
    batches[1].append(bad)  # resolved before created

    files = []
    for b, records in enumerate(batches):
        export_day = batch_last_created[b] + timedelta(days=1)
        path = out_dir / f"tickets_{export_day:%Y-%m-%d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
            if b == n_batches - 1:  # truncated JSON lines from a flaky exporter
                f.write('{"ticket_id": "TCK-99998", "subject": "Broken rec\n')
                f.write('{"ticket_id": "TCK-99999", "body": \n')
        files.append(str(path))

    return GenerationSummary(
        files=files,
        records=sum(len(b) for b in batches) + 2,
        unique_tickets=len(tickets),
    )


def clean_landing(settings: Settings) -> None:
    for p in (settings.landing_dir / "tickets").glob("*.jsonl"):
        p.unlink()
