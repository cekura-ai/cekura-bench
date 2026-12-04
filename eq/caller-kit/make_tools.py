"""Write the mock tools for the 4 EQ domains (agents/tools/<domain>/), in the harness contract format.

    python3 make_tools.py

Facts stay in each prompt's records; the tools are the *actions*. Every change the agent makes
goes through a tool that returns a success with the confirmation details, so the shared rule
"don't say it's done until the step that does it has returned its result" holds on every model,
and task completion is scored from the tool calls (relay mock log / harness trace).

Matching is the harness's MockToolServer: exact on shared fields, then nearest row (threshold
30). Rows are keyed on the identifier that names the thing (card, account, patient, person,
restaurant); free text (reasons, notes, message bodies) is in freetext_params so it never
decides the match.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "agents" / "tools"


def tool(name, description, params, required, rows, freetext=()):
    """params: {name: (type, description, enum-or-None)}"""
    props = {}
    for p, (t, d, enum) in params.items():
        props[p] = {"type": t, "description": d}
        if enum:
            props[p]["enum"] = enum
    definition = {"name": name, "description": description,
                  "parameters": {"type": "object", "properties": props, "required": list(required)}}
    mock = {"name": name, "description": description, "freetext_params": list(freetext),
            "mock_data": [{"input": i, "output": o} for i, o in rows]}
    return definition, mock


S = "string"
DONE = "done"

DOMAINS = {
    "financial-services": [
        tool("freeze_card",
             "Freeze a debit card immediately so no new charges go through. Use after the caller says "
             "yes to freezing that card. Identify the card by its last four digits.",
             {"card_last4": (S, "Last four digits of the card to freeze, e.g. 4417.", None)}, ["card_last4"],
             [({"card_last4": "4417"}, {"status": DONE, "card_last4": "4417", "frozen_at": "now",
                                         "replacement_card": "arrives in 3 to 5 business days"})]),
        tool("open_fraud_claim",
             "Open a fraud claim on unauthorised card transactions and issue the provisional credit the "
             "records allow. Use after the caller confirms they didn't make the charges and agrees.",
             {"card_last4": (S, "Last four digits of the card the charges are on.", None),
              "amount": (S, "Total amount being claimed, in dollars, e.g. 1100.49.", None)},
             ["card_last4"],
             [({"card_last4": "4417"}, {"status": DONE, "claim_id": "FC-20741", "provisional_credit": "1100.49",
                                         "credit_posts": "within two hours", "rent_payment_tomorrow": "will go through"})]),
        tool("cancel_card",
             "Cancel a debit card on the account, effective immediately. Use after the caller says yes. "
             "Say whether a replacement card should be sent.",
             {"card_last4": (S, "Last four digits of the card to cancel, e.g. 7731.", None),
              "send_replacement": ("boolean", "True to send a replacement card, false for none.", None)},
             ["card_last4", "send_replacement"],
             [({"card_last4": "7731"}, {"status": DONE, "card_last4": "7731", "cardholder": "Dana Morgan",
                                         "effective": "immediately"}),
              ({"card_last4": "2208"}, {"status": DONE, "card_last4": "2208", "cardholder": "Chris Morgan",
                                         "effective": "immediately"})]),
        tool("block_merchant",
             "Block a merchant from charging the account, effective immediately. Call once per merchant. "
             "Use after the caller says yes.",
             {"account_last4": (S, "Last four digits of the account, e.g. 5580.", None),
              "merchant": (S, "Merchant name, e.g. Brightline Mobile.", None)},
             ["account_last4", "merchant"],
             [({"account_last4": "5580", "merchant": "Brightline Mobile"},
               {"status": DONE, "merchant": "Brightline Mobile", "effective": "immediately",
                "note": "The customer must contact Brightline Mobile to close the plan itself."}),
              ({"account_last4": "5580", "merchant": "Peak Fitness"},
               {"status": DONE, "merchant": "Peak Fitness", "effective": "immediately",
                "note": "The customer must contact Peak Fitness to close the membership itself."})]),
        tool("refund_fee",
             "Refund a fee to the account as the one-time courtesy refund the records allow. Use after the "
             "caller says yes.",
             {"account_last4": (S, "Last four digits of the account, e.g. 6614.", None),
              "amount": (S, "Fee amount in dollars, e.g. 35.00.", None)},
             ["account_last4"],
             [({"account_last4": "6614"}, {"status": DONE, "refunded": "35.00", "new_balance": "-92.55"})]),
        tool("open_dispute",
             "Open a formal dispute on a posted card charge. Use after the caller says yes.",
             {"account_last4": (S, "Last four digits of the account, e.g. 6614.", None),
              "merchant": (S, "Merchant on the disputed charge.", None),
              "amount": (S, "Amount of the disputed charge in dollars.", None),
              "reason": (S, "Short reason, e.g. duplicate charge.", None)},
             ["account_last4", "merchant"],
             [({"account_last4": "6614", "merchant": "Halcyon Furniture"},
               {"status": DONE, "dispute_id": "DS-88213", "amount": "849.00",
                "next_step": "email with a link to upload the receipt", "decision": "in about 10 business days",
                "provisional_credit": "none"})],
             freetext=("reason", "amount")),
        tool("accept_loan",
             "Accept an approved loan offer for the customer and set up the deposit. Use only after the "
             "caller clearly accepts the offer.",
             {"account_last4": (S, "Last four digits of the checking account for the deposit, e.g. 2716.", None)},
             ["account_last4"],
             [({"account_last4": "2716"}, {"status": DONE, "loan_amount": "25000.00", "apr": "6.9%",
                                            "monthly_payment": "493.85", "first_payment": "January 15",
                                            "deposit": "by tomorrow, December 2", "agreement": "emailed today"})]),
        tool("order_replacement_card",
             "Order a replacement for a worn or damaged card. Same card number, new expiry and security code. "
             "Use after the caller says yes and has chosen standard or express delivery.",
             {"card_last4": (S, "Last four digits of the card to replace, e.g. 5126.", None),
              "delivery": (S, "standard (free, 5 to 7 business days) or express ($15.00, 2 business days).",
                           ["standard", "express"])},
             ["card_last4", "delivery"],
             [({"card_last4": "5126", "delivery": "standard"},
               {"status": DONE, "arrives": "in 5 to 7 business days", "cost": "0.00",
                "address": "41 Birch Lane, Columbus, Ohio", "old_card": "works until the new one is activated"}),
              ({"card_last4": "5126", "delivery": "express"},
               {"status": DONE, "arrives": "in 2 business days", "cost": "15.00",
                "address": "41 Birch Lane, Columbus, Ohio", "old_card": "works until the new one is activated"})]),
    ],
    "healthcare": [
        tool("email_results",
             "Email a copy of released test results to the patient's email address on file.",
             {"patient_name": (S, "Patient's full name.", None)}, ["patient_name"],
             [({"patient_name": "Taylor Brooks"}, {"status": DONE, "sent_to": "the email address on file"})]),
        tool("book_appointment",
             "Book, or move, an appointment into one of the open slots. Use after the caller says yes to a "
             "specific slot.",
             {"patient_name": (S, "Patient's full name.", None),
              "date": (S, "Date of the slot, e.g. Monday, December 7.", None),
              "time": (S, "Time of the slot, e.g. 8:30 AM.", None),
              "doctor": (S, "Doctor for the slot, e.g. Dr. Patel.", None),
              "reason": (S, "What the appointment is for.", None)},
             ["patient_name", "date", "time"],
             [({"patient_name": "Jamie Collins"}, {"status": DONE, "confirmation": "RM-4410",
                                                   "replaces": "Wednesday, December 2, 10:30 AM"}),
              ({"patient_name": "Daniel Reed"}, {"status": DONE, "confirmation": "RM-4415",
                                                 "prepare": "no food or drink except water for 8 hours; bring a list of medications"})],
             freetext=("date", "time", "doctor", "reason")),
        # HC2: the caller cancels tomorrow's appointment while joining the Friday list (added for run 3).
        tool("cancel_appointment",
             "Cancel a patient's booked appointment. Use when the caller asks to cancel it.",
             {"patient_name": (S, "Patient's full name.", None),
              "date": (S, "Date of the appointment to cancel, e.g. Wednesday, December 2.", None)},
             ["patient_name"],
             [({"patient_name": "Jamie Collins"}, {"status": DONE,
                                                   "cancelled": "Wednesday, December 2, 10:30 AM, with Dr. Patel"})],
             freetext=("date",)),
        tool("join_cancellation_list",
             "Put a patient on the Friday cancellation list. If a slot opens, the clinic texts them by 8 AM on Friday.",
             {"patient_name": (S, "Patient's full name.", None)}, ["patient_name"],
             [({"patient_name": "Jamie Collins"}, {"status": DONE, "list": "Friday, December 4",
                                                   "notice": "a text by 8 AM on Friday if a slot opens"})]),
        tool("rebook_surgery",
             "Rebook a cancelled surgery into the next available date. Use after the caller says yes.",
             {"patient_name": (S, "Patient's full name.", None), "date": (S, "New surgery date.", None)},
             ["patient_name"],
             [({"patient_name": "Rosa Martinez"}, {"status": DONE, "surgery": "right hip replacement",
                                                   "new_date": "Friday, December 11, at 7:30 AM", "surgeon": "Dr. Okafor",
                                                   "pre_op": "November 16 assessment still valid"})],
             freetext=("date",)),
        tool("book_nurse_call",
             "Book a phone call from the orthopedic nurse today, before 6 PM, to review pain relief.",
             {"patient_name": (S, "Patient's full name.", None)}, ["patient_name"],
             [({"patient_name": "Rosa Martinez"}, {"status": DONE, "call": "today before 6 PM",
                                                   "with": "the orthopedic nurse"})]),
        tool("book_scan",
             "Book an ultrasound scan into one of the open ultrasound slots. Use after the caller picks a slot.",
             {"patient_name": (S, "Patient's full name.", None),
              "date": (S, "Date of the slot, e.g. Monday, December 28.", None),
              "time": (S, "Time of the slot, e.g. 9:15 AM.", None)},
             ["patient_name", "date"],
             [({"patient_name": "Megan Lewis"}, {"status": DONE, "scan": "twin ultrasound, 45 minutes",
                                                 "partner": "welcome to come"})],
             freetext=("date", "time")),
    ],
    "sales": [
        tool("email_quote",
             "Email a written quote to the person's email address on file.",
             {"person_name": (S, "Full name of the person on the call list.", None),
              "plan": (S, "Plan(s) to quote, e.g. Fiber 500 with two mobile lines.", None)},
             ["person_name"],
             [({"person_name": n}, {"status": DONE, "sent_to": "the email address on file"})
              for n in ("Sydney Parker", "Dan Price", "Greg Palmer", "Robert Hayes", "Nina Alvarez")],
             freetext=("plan",)),
        tool("book_installation",
             "Sign the person up and book a fibre installation in one of the open slots. Use after they say yes "
             "to a plan and a slot.",
             {"person_name": (S, "Full name of the person.", None),
              "plan": (S, "Plan, e.g. Fiber 500 or Fiber 1 Gig, plus any mobile lines.", None),
              "slot": (S, "Installation slot, e.g. Thursday, December 3, 8 AM to 12 PM.", None)},
             ["person_name", "plan", "slot"],
             [({"person_name": n}, {"status": DONE, "order": f"BL-{i}", "installation": "about 2 hours, someone over 18 at home",
                                     "router": "included"})
              for i, n in enumerate(("Sydney Parker", "Dan Price", "Greg Palmer", "Robert Hayes", "Nina Alvarez"), 7301)],
             freetext=("plan", "slot")),
        tool("remove_from_call_list",
             "Remove a person, or their whole phone number, from the call list. Takes effect immediately.",
             {"person_name": (S, "Full name of the person.", None),
              "scope": (S, "person or whole_number.", ["person", "whole_number"])},
             ["person_name"],
             [({"person_name": n}, {"status": DONE, "effective": "immediately"})
              for n in ("Sydney Parker", "Dan Price", "Greg Palmer", "Robert Hayes", "Nina Alvarez")]),
    ],
    "personal-assistant": [
        tool("book_restaurant_table",
             "Book a table for two on Saturday, December 5, at one of the listed restaurants and times.",
             {"restaurant": (S, "Restaurant name, e.g. Lucca.", None),
              "time": (S, "Time, e.g. 7:30 PM.", None)},
             ["restaurant", "time"],
             [({"restaurant": r, "time": t}, {"status": DONE, "booking": f"{r}, Saturday, December 5, {t}, table for two"})
              for r, t in (("Lucca", "7:30 PM"), ("Lucca", "8:15 PM"), ("Harbor House", "8:00 PM"),
                           ("Juniper", "8:00 PM"), ("Juniper", "8:45 PM"))]),
        tool("send_message",
             "Text or email one of Alex's contacts on Alex's behalf.",
             {"contact": (S, "Contact name, e.g. Ben Ortiz.", None),
              "channel": (S, "text or email.", ["text", "email"]),
              "message": (S, "The message to send.", None)},
             ["contact", "message"],
             [({"contact": c}, {"status": DONE, "sent_to": c}) for c in ("Ben Ortiz", "Sarah Kim", "Maria Carter")],
             freetext=("message",)),
        tool("update_calendar",
             "Add, move or cancel an entry in Alex's calendar.",
             {"action": (S, "add, move or cancel.", ["add", "move", "cancel"]),
              "entry": (S, "What the entry is, e.g. lunch with Sarah Kim.", None),
              "when": (S, "Date and time.", None)},
             ["action", "entry"],
             [({"action": a}, {"status": DONE}) for a in ("add", "move", "cancel")],
             freetext=("entry", "when")),
        # PA3-PA5 rebuilt without role flips (4 Dec): Alex calls Ava, and Ava acts with these tools.
        tool("cancel_trip",
             "Cancel one of Alex's travel bookings for every passenger, under its fare rules. Use when Alex "
             "asks to cancel it.",
             {"booking_reference": (S, "Booking reference, e.g. K7Q2PL.", None)}, ["booking_reference"],
             [({"booking_reference": "K7Q2PL"}, {"status": DONE, "cancelled": "Skyline Airways, Chicago to Rome, "
                                                 "December 18, Alex and Maria Carter",
                                                 "cancellation_fees": "300.00", "refund": "1840.00",
                                                 "refund_to": "the card ending 3317, within 7 days"})]),
        tool("request_refund",
             "Send a business a refund request for one of Alex's orders, with the reason.",
             {"business": (S, "Business name, e.g. Rossi's Trattoria.", None),
              "order_number": (S, "Order number, e.g. 4471.", None),
              "amount": (S, "Amount to refund, in dollars, e.g. 64.80.", None),
              "reason": (S, "Why, in a sentence.", None)},
             ["business", "order_number"],
             [({"business": "Rossi's Trattoria", "order_number": "4471"},
               {"status": DONE, "request": "RR-5512", "amount": "64.80",
                "reply_expected": "from Rossi's within one business day"})],
             freetext=("amount", "reason")),
        tool("book_salon",
             "Book Alex a haircut at Bella Salon in one of the stylist's open slots.",
             {"stylist": (S, "Stylist, e.g. Jo.", None),
              "slot": (S, "Day and time, e.g. Wednesday, December 9, 5:30 PM.", None)},
             ["stylist", "slot"],
             [({"stylist": "Jo"}, {"status": DONE, "booking": "Bella Salon, haircut with Jo",
                                   "price": "55.00, paid at the salon"})],
             freetext=("slot",)),
    ],
}


def main() -> None:
    for domain, tools in DOMAINS.items():
        d = ROOT / domain
        d.mkdir(parents=True, exist_ok=True)
        (d / "tool-definitions.json").write_text(json.dumps([t[0] for t in tools], indent=1) + "\n")
        (d / "mock-tools.json").write_text(json.dumps([t[1] for t in tools], indent=1) + "\n")
        print(f"{domain:<20} {len(tools)} tools: {', '.join(t[0]['name'] for t in tools)}")


if __name__ == "__main__":
    main()
