"""Synthetic, self-labelled payment-scam messages for the scam-type classifier.

Why synthetic: there is no public, labelled dataset of Indian payment-scam
messages that is safe to redistribute. Every phone number, UPI ID and link
generated here is invented. See docs/labelling_guide.md for the label rules.

Each class has several "bodies" (message skeletons). A body is a *template*:
all messages generated from the same body share a `template_id`, and the
train/validation/test split is done by `template_id`, so the model is always
tested on message skeletons it has never seen.

Slots are filled with random values, and openers / closers are shared across
all classes (including `legitimate`) so they carry no label signal.
"""
from __future__ import annotations

import random

LABELS = ["fake_kyc", "refund", "job_offer", "upi_collect", "other_scam", "legitimate"]

# --------------------------------------------------------------------------- #
# Bodies. {brand} {url} {phone} {upi} {amount} {small} {salary} etc. are slots.
# --------------------------------------------------------------------------- #

BODIES: dict[str, list[str]] = {
    "fake_kyc": [
        "Your {brand} KYC will expire today. Update immediately at {url} or your account will be blocked.",
        "KYC verification pending for your {brand} account. Pay Rs {small} to {upi} to complete it.",
        "Your {brand} account is suspended due to incomplete KYC. Call {phone} now to reactivate.",
        "Complete your e-KYC within 24 hours to avoid account freeze. Click {url}",
        "{brand} user, PAN card update required. Failure to update will lead to account closure. Visit {url}",
        "Your {brand} wallet limit is reduced as KYC is not done. Send your Aadhaar and PAN to {phone} on WhatsApp.",
        "Re-KYC mandatory as per RBI guidelines. Verify your details here: {url} otherwise services will be discontinued.",
        "{brand}: your KYC documents were rejected. Re-upload at {url} and pay a verification fee of Rs {small} to {upi}.",
        "Urgent: your {brand} debit card will be deactivated tonight due to pending KYC. Contact our officer on {phone}.",
        "Your account KYC is not updated. Download the {brand} KYC app from {url} to avoid a penalty.",
        "Final reminder: link your Aadhaar to your {brand} account today or it will be locked. Update: {url}",
        "KYC expired. Share the OTP you receive with our executive at {phone} to renew your {brand} account.",
        "Your {brand} net banking will be blocked today. Update your PAN here {url}",
        "Your video KYC is scheduled. Join using {url} and keep your card and OTP ready.",
        "{brand} alert: mobile number not linked with KYC. Send Rs {small} to {upi} to link it and avoid a block.",
        "To keep your {brand} account active, complete KYC verification now. Helpline {phone}",
        "Your {brand} reward points will expire. Complete KYC at {url} to redeem them.",
        "Account will be frozen in 2 hours: KYC update pending. Tap {url} to verify immediately.",
    ],
    "refund": [
        "Your refund of Rs {amount} from {brand} is ready. Claim it at {url}",
        "An excess charge of Rs {amount} was debited. To get a refund, share your card details at {url}",
        "Your {brand} order was cancelled. Refund of Rs {amount} is pending. Call {phone} to receive it.",
        "Income tax refund of Rs {amount} approved. Verify your bank account at {url} to receive it.",
        "We could not process your refund of Rs {amount}. Enter your UPI PIN at {url} to receive the money.",
        "Refund initiated for a failed transaction of Rs {amount}. Accept the request from {upi} to get your money back.",
        "You are eligible for a cashback refund of Rs {amount}. Click {url} to claim now.",
        "{brand} refund team: your refund of Rs {amount} is on hold. Pay a processing fee of Rs {small} to {upi}.",
        "Your electricity bill overpayment of Rs {amount} will be refunded. Contact {phone} with your account number.",
        "Rs {amount} was credited to your account by mistake. Please return it to {upi}.",
        "GST refund of Rs {amount} pending. Submit your bank details at {url} within 24 hours.",
        "{brand} has issued a refund for your undelivered order. Install the support app from {url} to receive Rs {amount}.",
        "Your insurance premium refund of Rs {amount} is ready for release. Call {phone} to confirm your details.",
        "Cancelled ticket refund of Rs {amount} failed. Re-enter your card number and CVV at {url}.",
        "To receive your refund of Rs {amount}, scan the QR code sent by our agent and enter your PIN.",
        "Refund alert: Rs {amount} will be credited back soon. Verify with your OTP at {url} to avoid reversal.",
        "Your {brand} subscription refund of Rs {amount} is waiting. Reply with your account number or call {phone}.",
        "Government subsidy refund of Rs {amount} approved. Claim now at {url}.",
    ],
    "job_offer": [
        "Work from home and earn Rs {salary} daily. Just like videos. Message {phone} on WhatsApp to join.",
        "Part time job offer: earn Rs {salary} per day. Registration fee Rs {small} to {upi}.",
        "{brand} is hiring data entry staff. Salary Rs {salary} per month. Apply at {url}",
        "Congratulations, you are shortlisted for a job at {brand}. Pay Rs {amount} security deposit to {upi} to confirm.",
        "Earn Rs {salary} by rating products online. No experience needed. Contact HR on {phone}.",
        "Urgent hiring! Typing work from home. Pay Rs {small} for your ID card at {upi}. Details: {url}",
        "Your resume was selected by {brand}. Join our Telegram group via {url} to get daily tasks and earn Rs {salary}.",
        "Make Rs {salary} daily from home by completing simple online tasks. Apply now {url}",
        "Offer letter from {brand}: salary Rs {salary}. Pay Rs {amount} training fee to {upi} before joining.",
        "Hiring part-time assistants. Work 2 hours a day and get paid Rs {salary}. WhatsApp {phone} today.",
        "Invest Rs {small} to unlock Rs {salary} per day task income. Join {url}",
        "Your interview with {brand} is scheduled. Pay an interview fee of Rs {small} to {upi} to confirm your slot.",
        "Earn money by liking YouTube videos. Rs {salary} per day guaranteed. Message {phone}.",
        "Job vacancy at {brand} warehouse. Salary Rs {salary}. Send Rs {small} registration to {upi} and call {phone}.",
        "Freelance online job with daily payment of Rs {salary}. Deposit Rs {amount} to start tasks at {url}",
        "{brand} work from home opening. Fill the form at {url}; a refundable deposit of Rs {amount} is required.",
        "Get a government job without an exam. Pay Rs {amount} to {upi}. Contact {phone}.",
        "Prepaid tasks available: earn commission on each order. Join the channel {url} and contact {phone}.",
    ],
    "upi_collect": [
        "You have received a payment request of Rs {amount} from {upi}. Approve it to receive the money.",
        "Enter your UPI PIN to receive Rs {amount} sent by {upi}.",
        "Collect request from {upi} for Rs {amount}. Accept to claim your prize.",
        "I sent Rs {amount} to you by mistake. Please approve the collect request from {upi} to reverse it.",
        "Your item was sold on the marketplace. Approve the request from {upi} to get Rs {amount} in your account.",
        "To receive payment for your advertisement, accept the Rs {small} collect request {upi} and enter your PIN.",
        "Pay Rs {small} to {upi} to unlock your lottery winnings of Rs {amount}.",
        "Send Rs {small} to {upi} to confirm your booking. The booking will be cancelled in 10 minutes.",
        "Advance payment of Rs {amount} for your product is ready. Scan this QR and enter your UPI PIN to receive it. {upi}",
        "Your parcel is held. Pay the customs fee of Rs {amount} to {upi} immediately.",
        "Pay Rs {small} to {upi} to avoid electricity disconnection tonight. Call {phone}.",
        "Click {url} and approve the UPI request of Rs {amount} to claim your reward.",
        "You won a prize of Rs {amount}! Accept the collect request from {upi} to claim.",
        "Your mobile will be disconnected. Pay Rs {small} to {upi} to continue service. Helpline {phone}",
        "Army officer here, selling furniture. Pay an advance of Rs {amount} to {upi} and I will send the delivery.",
        "Receive money: open the link {url} and enter your UPI PIN to credit Rs {amount}.",
        "Rs {amount} payment pending from {upi}. Approve it in your UPI app and confirm with your PIN.",
        "Pay Rs {small} to {upi} as a token amount for the flat. Call {phone} for details.",
    ],
    "other_scam": [
        "Congratulations! You have won Rs {amount} in the lucky draw. Call {phone} to claim your prize.",
        "Instant loan of Rs {amount} approved without documents. Apply at {url}",
        "Invest in crypto and double your money in 7 days. Join {url}",
        "Your parcel is stuck at customs. Call {phone} immediately or it will be returned.",
        "Your SIM card will be blocked in 24 hours. Call {phone} to avoid disconnection.",
        "Share the OTP sent to your mobile to confirm your delivery. Call {phone}.",
        "Stock tips with 100% guaranteed profit. Join our VIP group at {url}",
        "Your {brand} card was used at an unknown location. Call {phone} and share the OTP to cancel it.",
        "Your electricity connection will be cut tonight due to an unpaid bill. Call {phone}.",
        "Your {brand} account shows suspicious activity. Login at {url} to secure it.",
        "Win a free iPhone! Click {url} to claim. Limited time.",
        "Pre-approved credit limit increase of Rs {amount}. Share your card details at {url}",
        "Customs officer: a package in your name contains illegal items. Contact {phone} to settle it.",
        "Your {brand} delivery failed. Reschedule and pay Rs {small} at {url}",
        "Trading bot gives 5% daily returns. Deposit Rs {amount} at {url}",
        "Download the {brand} support app from {url} to resolve your complaint. Call {phone}.",
        "A traffic challan of Rs {amount} was issued on your vehicle. Pay now at {url} to avoid court action.",
        "Lucky customer! Your mobile number won Rs {amount}. Send your bank details to {phone}.",
    ],
    # Hard negatives: genuine-looking bank / payment messages that contain the
    # same vocabulary as scams (KYC, refund, interview, payment request).
    "legitimate": [
        "Rs {amount} debited from A/c XX{last4} on {date}. Avl Bal Rs {bal}. If this was not you, call the number on the back of your card.",
        "Your OTP for a transaction of Rs {amount} at {merchant} is {otp}. Do not share it with anyone. {brand} never asks for your OTP.",
        "Rs {amount} credited to your A/c XX{last4} on {date}. Ref no {ref}.",
        "Your {brand} credit card statement for {month} is generated. Total due Rs {amount} by {date}. Pay via the official app.",
        "UPI txn of Rs {amount} to {merchant} successful. UPI Ref {ref}.",
        "Your EMI of Rs {amount} will be debited on {date}. Please ensure sufficient balance.",
        "Your KYC is up to date. No action is required. Thank you for banking with {brand}.",
        "Beware of fraud. {brand} never asks for your PIN, OTP or CVV on call or SMS. Report suspicious messages to the bank.",
        "Your refund of Rs {amount} for order {ref} has been processed to your original payment method and will reflect in 5-7 working days.",
        "Your {brand} order {ref} has been shipped and will be delivered by {date}.",
        "Bill payment of Rs {amount} for electricity received. Thank you. Receipt no {ref}.",
        "Your mobile recharge of Rs {amount} is successful. Validity till {date}.",
        "Reminder: your KYC documents are due for periodic update by {date}. Please visit your nearest branch or use the official app.",
        "Your interview with {brand} is on {date}. Please carry your resume and ID. No fee is charged at any stage.",
        "Your cheque no {ref} for Rs {amount} has been cleared.",
        "New login to your {brand} net banking from a new device on {date}. If this was not you, call the number on the back of your card.",
        "Your salary of Rs {amount} has been credited on {date}.",
        "A payment request of Rs {amount} from {merchant} is pending. Open the official {brand} app to review it. Customer care {tollfree}",
    ],
}

OPENERS = [
    "", "", "", "Dear customer, ", "Dear user, ", "Alert: ", "Notice: ", "Hello, ",
    "Hi, ", "Important: ", "Attention: ", "Dear sir/madam, ",
]
CLOSERS = [
    "", "", "", " Thank you.", " Regards.", " Team support.", " Do not ignore.",
    " T&C apply.", " Ignore if already done.",
]

# --------------------------------------------------------------------------- #
# Slot fillers (all invented)
# --------------------------------------------------------------------------- #

_BRANDS = [
    "HDFC Bank", "SBI", "ICICI Bank", "Axis Bank", "Kotak", "Paytm", "PhonePe",
    "Google Pay", "Amazon", "Flipkart", "Airtel", "Jio", "Punjab National Bank",
    "Bank of Baroda", "Example Bank",
]
_UPI_NAMES = [
    "kyc-update", "refund.desk", "support", "helpdesk", "payment-care", "rewards",
    "verify", "customer.care", "hr-recruit", "claim-now", "prize", "ordersupport",
    "kycverify", "cashback", "easyjobs", "seller.pay",
]
_UPI_PROVIDERS = ["examplebank", "demopay", "testupi", "sampleupi", "okaxis", "ybl", "paytm", "oksbi"]
_URL_WORDS = [
    "kyc-update", "secure-verify", "refund-claim", "bank-support", "quick-loan",
    "jobs-apply", "reward-center", "pay-now", "account-safe", "verify-id", "claim-prize",
    "update-pan", "tasks-earn", "festival-offer",
]
_URL_TLDS = ["xyz", "top", "link", "in", "online", "site", "club", "info", "cc"]
_MERCHANTS = ["Amazon", "Swiggy", "Zomato", "BigBasket", "Uber", "Metro Mart", "City Pharmacy", "Fuel Point"]
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
_OFFICIAL_BRANDS_FOR_LEGIT = _BRANDS


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def _phone(rng: random.Random) -> str:
    number = rng.choice("6789") + _digits(rng, 9)
    style = rng.choice(["plain", "split", "plus91", "dash"])
    if style == "split":
        return f"{number[:5]} {number[5:]}"
    if style == "plus91":
        return f"+91 {number[:5]} {number[5:]}"
    if style == "dash":
        return f"{number[:5]}-{number[5:]}"
    return number


def _upi(rng: random.Random) -> str:
    name = rng.choice(_UPI_NAMES)
    if rng.random() < 0.5:
        name += _digits(rng, rng.choice([2, 3]))
    handle = f"{name}@{rng.choice(_UPI_PROVIDERS)}"
    return handle.upper() if rng.random() < 0.05 else handle


def _url(rng: random.Random) -> str:
    domain = f"{rng.choice(_URL_WORDS)}{rng.choice(['', '-' + _digits(rng, 2), _digits(rng, 3)])}.{rng.choice(_URL_TLDS)}"
    path = rng.choice(["", "", "/" + rng.choice(["kyc", "claim", "verify", "apply", "pay"]), "/" + _digits(rng, 4)])
    style = rng.choice(["https://", "http://", "", "www."])
    return f"{style}{domain}{path}"


def _amount(rng: random.Random) -> str:
    value = rng.choice([499, 999, 1500, 2350, 4999, 7500, 12000, 15000, 25000, 49999, 75000])
    return f"{value:,}" if rng.random() < 0.5 else str(value)


def _fill(body: str, rng: random.Random, overrides: dict[str, str] | None = None) -> str:
    slots = {
        "brand": rng.choice(_BRANDS),
        "url": _url(rng),
        "phone": _phone(rng),
        "upi": _upi(rng),
        "amount": _amount(rng),
        "small": str(rng.choice([1, 2, 5, 10, 11, 21, 49, 99, 199, 499])),
        "salary": rng.choice(["3000", "5000", "8000", "15000", "3000-5000", "20000"]),
        "merchant": rng.choice(_MERCHANTS),
        "month": rng.choice(_MONTHS),
        "date": f"{rng.randint(1, 28):02d}-{rng.randint(1, 12):02d}-{rng.choice([2025, 2026])}",
        "last4": _digits(rng, 4),
        "bal": f"{rng.randint(500, 90000):,}",
        "otp": _digits(rng, rng.choice([4, 6])),
        "ref": _digits(rng, rng.choice([8, 10, 12])),
        "tollfree": f"1800 {_digits(rng, 3)} {_digits(rng, 4)}",
    }
    if overrides:  # fixed values (e.g. the entities of a scam ring), used as given
        slots.update(overrides)
    text = body.format(**slots)
    opener = rng.choice(OPENERS)
    # After a comma opener ("Dear customer, ") start lower-case, unless the next
    # word is an acronym or number (KYC, SBI, Rs, 24 ...).
    if opener.endswith(", ") and len(text) > 1 and text[0].isupper() and text[1].islower() and not text.startswith("Rs"):
        text = text[0].lower() + text[1:]
    text = opener + text + rng.choice(CLOSERS)
    # Light noise so the model does not rely on perfect casing / spacing.
    roll = rng.random()
    if roll < 0.06:
        text = text.upper()
    elif roll < 0.12:
        text = text.lower()
    if rng.random() < 0.1:
        text = text.replace(". ", ".  ", 1)
    return text.strip()


def generate_synthetic(per_template: int = 25, seed: int = 13) -> list[dict]:
    """Return a list of dicts: text, label, source, template_id."""
    rng = random.Random(seed)
    rows: list[dict] = []
    for label, bodies in BODIES.items():
        for i, body in enumerate(bodies):
            template_id = f"{label}_{i:02d}"
            seen: set[str] = set()
            attempts = 0
            while len(seen) < per_template and attempts < per_template * 20:
                attempts += 1
                text = _fill(body, rng)
                if text not in seen:
                    seen.add(text)
                    rows.append(
                        {
                            "text": text,
                            "label": label,
                            "source": "synthetic_bank" if label == "legitimate" else "synthetic_scam",
                            "template_id": template_id,
                        }
                    )
    return rows
