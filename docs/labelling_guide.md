# Labelling guide

This guide defines the six labels used by the scam-type classifier and explains
how the training data for it was produced.

## Where the data comes from

| Source | Used for | Notes |
|---|---|---|
| `synthetic_scam` | The five scam classes | Written by hand as message skeletons ("templates") in `src/data/templates.py`, then filled with invented phone numbers, UPI IDs and links |
| `synthetic_bank` | `legitimate` | Hard negatives: genuine-style bank and payment messages that reuse scam vocabulary (KYC, refund, interview, payment request) |
| `uci_ham` | `legitimate` | A random sample of ham messages from the UCI SMS Spam Collection (general everyday SMS) |

**The scam and bank messages are synthetic.** There is no public, labelled set of
Indian payment-scam messages that is safe to redistribute, and the project must not
store real victim data. Scores measured on this data show that the pipeline works
and that the model can generalise to unseen message skeletons. They do **not**
predict accuracy on real-world scam traffic, which is more varied (see "Limitations"
in the README).

All phone numbers, UPI IDs and URLs are randomly generated. Some random strings may
coincide with real ones by chance; none was taken from a real case.

## Labels

Apply the rules **in order**; the first rule that matches decides the label.

1. **`legitimate`** – the message is a genuine notification or ordinary conversation
   and does not ask the reader to send money, share a secret, install an app or open
   an unknown link. A genuine message may *mention* KYC, refunds or interviews; what
   matters is whether it asks the reader to take a risky action. Typical signs:
   transaction alerts, OTP messages that warn "do not share", statements, "no action
   is required", advice to use the official app or the number on the card.
2. **`fake_kyc`** – claims the reader's KYC, PAN, Aadhaar or account verification is
   pending, expired or rejected, and threatens a block or closure unless they act
   (click, call, pay a "fee", share OTP or documents).
3. **`refund`** – promises a refund, cashback, tax or subsidy return, or says money
   was credited by mistake, and asks for card details, PIN, OTP, a "processing fee"
   or a call/app install to receive it.
4. **`job_offer`** – offers a job, task income or interview and asks for a
   registration, training, ID-card or security fee, or recruits to a chat group for
   "tasks".
5. **`upi_collect`** – the central trick is a UPI payment request, PIN entry or a
   small "token" payment to a UPI ID (including prize, booking, parcel and
   disconnection pretexts) rather than a KYC, refund or job story.
6. **`other_scam`** – any other message that tries to obtain money, credentials or
   remote access: lottery and prize, loans, investment and trading, customs/parcel,
   SIM or electricity threats, fake delivery or challan, tech-support apps.

### Tie-breaks

- Mentions both a refund and a UPI ID: choose **`refund`** if the pretext is a refund;
  choose **`upi_collect`** if the pretext is only a payment request.
- A message that mentions KYC but is **informational** and asks for nothing risky is
  **`legitimate`**.
- Prize or lottery that asks for a UPI payment: **`upi_collect`** if the message is
  built around the payment request, otherwise **`other_scam`**.

## Quality controls

- Messages are split into train / validation / test **by template**, so the test
  set only contains message skeletons the model has never seen.
- No exact duplicate text appears on both sides of a split (checked in
  `python -m src.data.prepare`).
- The validation set is used to choose hyper-parameters, the best epoch and the
  calibration temperature. The test set is used once, for reporting.

## Known weaknesses of this data

- Templates are written by one author, so style and vocabulary are narrower than in
  real scam traffic.
- Several scam classes overlap in practice (e.g. a "refund" that asks for a UPI
  payment). The tie-breaks above are a simplification.
- English only. Hindi and Hinglish are a planned extension.
