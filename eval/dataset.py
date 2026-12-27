"""Fictional mailbox, queries and graded relevance judgments. No real mail is used.

Each topic holds deliberately confusable messages. Seeded filler adds realistic noise.
Grades: 2 = answers the query, 1 = related and useful context, unlisted = not relevant.
"""

import random

# id: (sender, subject, body)
TOPIC_MAIL = {
    # Appliances
    "fridge-order": ("orders@homeware.example", "Order HW-48213 confirmed", "Thanks for your purchase. One Polar 300 refrigerator, stainless. Total $1,249.00. Delivery is booked for March 4 between 8 and noon."),
    "fridge-repair": ("service@homeware.example", "Technician visit summary", "We replaced the evaporator fan on your Polar 300. The unit was not cooling because the fan had seized. Parts are covered for 90 days."),
    "fridge-recall": ("safety@homeware.example", "Important notice about your ice maker", "Certain Polar 300 units may leak water from the ice maker line. Book a free fix before June."),
    "dishwasher-order": ("orders@homeware.example", "Order HW-48231 confirmed", "Thanks for your purchase. One Tide 12 dishwasher, white. Total $689.00. Delivery is booked for April 9."),
    # Travel
    "flight-lisbon": ("bookings@skyline.example", "Your itinerary QX7RTM", "Chicago to Lisbon, departing May 12 at 18:40, seat 23A. One checked bag included. Return May 26."),
    "flight-change": ("bookings@skyline.example", "Schedule change for QX7RTM", "Your departure moved from 18:40 to 21:15. If the new time does not work you may cancel for a full refund."),
    "hotel-lisbon": ("stay@miradouro.example", "Reservation at Casa Miradouro", "We look forward to hosting you May 13 to 17. Breakfast is served on the roof. Free cancellation until May 6."),
    "flight-denver": ("bookings@skyline.example", "Your itinerary QX7RTN", "Chicago to Denver, departing February 2 at 07:10, seat 9C. Carry-on only."),
    # Health
    "eye-rx": ("frontdesk@clearview.example", "Your prescription is attached", "Right eye -2.25, left eye -2.75, pupillary distance 63. Valid for two years from your exam."),
    "eye-appt": ("frontdesk@clearview.example", "Appointment reminder", "You are due for your annual eye exam on Tuesday at 3 pm. Bring your current glasses."),
    "dentist": ("office@brightsmile.example", "After your visit", "Avoid hot drinks until the numbness fades. The filling on the lower left molar may feel tender for a week. Call us if it hurts to bite."),
    "bloodwork": ("results@lakeclinic.example", "Your lab results are ready", "Cholesterol is slightly above range at 212. Vitamin D is low. Dr. Example suggests a supplement and a retest in six months."),
    # Pets
    "cat-vet": ("care@pawsclinic.example", "Biscuit's visit notes", "Biscuit weighs 11 pounds. Early kidney changes were found. Switch to the renal diet and encourage drinking. Recheck in three months."),
    "cat-vaccine": ("care@pawsclinic.example", "Vaccination certificate", "Rabies and FVRCP boosters were given to Biscuit on October 3. Next due in one year."),
    "cat-sitter": ("mara@sitters.example", "Notes while you were away", "Biscuit hid the first night but ate well after that. I left the spare key with your neighbor."),
    "pet-insurance": ("claims@petcover.example", "Claim PC-7741 decision", "We approved $318 of the $402 you submitted for the kidney panel. The remainder is your deductible."),
    # Home
    "roof-quote": ("bids@summitroof.example", "Estimate for shingle replacement", "Tear-off and new architectural shingles for 1,800 square feet: $14,600. Includes ice shield. Price holds for 30 days."),
    "roof-leak": ("sam@friends.example", "that stain on your ceiling", "Went up with a flashlight. Water is getting in around the chimney flashing, not through the shingles. A tube of sealant buys you a season."),
    "furnace": ("service@warmair.example", "Annual tune-up complete", "Burners cleaned and filter changed. The heat exchanger looks fine. The igniter is wearing out, so expect to replace it next winter."),
    "water-heater": ("service@warmair.example", "Installation record WH-9920", "Installed a 50 gallon gas water heater. Tank warranty is ten years, labor is one year. Register the serial number within 60 days."),
    # Mortgage and tax
    "refi-close": ("closing@harbortitle.example", "Final settlement figures", "Your new loan is $210,000 at 4.125 percent for 15 years. Bring a cashier's check for $3,184 to signing."),
    "property-tax": ("notices@county.example", "Second installment due", "The second half of your property tax, $2,911, is due August 1. Late payments accrue 1.5 percent a month."),
    "tax-refund": ("status@taxes.example", "Your return was accepted", "The federal return was accepted. Expect a refund of $1,372 by direct deposit within 21 days."),
    "tax-missing-form": ("nina@ledger.example", "Need one more thing before I file", "I have your W-2 but not the 1099 from the brokerage. Without it I will have to request an extension."),
    # Jobs
    "offer": ("people@brightdata.example", "We would love to have you", "We are delighted to offer you the senior analyst role at $138,000 with a $10,000 signing bonus. Please reply by Friday."),
    "reject": ("people@northlab.example", "Update on your application", "Thank you for the time you spent with our team. We have decided to move forward with another candidate."),
    "interview": ("people@brightdata.example", "Onsite schedule", "You will meet four people on Thursday from 10 to 2. Expect a SQL exercise and a case discussion."),
    "reference": ("prof.lane@college.example", "Happy to write for you", "Yes, I can send a recommendation letter. Give me your resume and the deadline."),
    # Car
    "car-service": ("service@autohaus.example", "Invoice 55120", "Replaced front brake pads and rotors at 61,400 miles. Rear pads have about 40 percent left. Total $612."),
    "car-recall": ("safety@autohaus.example", "Open recall on your vehicle", "The passenger airbag inflator must be replaced at no cost. Do not let anyone sit in the front passenger seat until this is done."),
    "car-insurance": ("policy@shieldmutual.example", "Policy SM-300871 renewal", "Your six month auto premium is rising from $540 to $611. Coverage limits are unchanged."),
    "parking-ticket": ("noreply@cityparking.example", "Citation 8830017", "Vehicle parked in a street cleaning zone. Fine $60, doubling after 21 days. You may contest online."),
    # Music
    "band-rehearsal": ("leo@band.example", "Thursday", "Can we start at 7 instead? The opening of the last song drags, so let us try it a little faster. Bring the spare amp."),
    "band-gig": ("booking@redlantern.example", "Your set on the 18th", "Load in at 5, sound check at 6, you play at 9. Pay is $300 plus door split."),
    "piano-tuner": ("hello@finetune.example", "Tuning follow up", "The upright had slipped almost a quarter tone. Keep the room near 45 percent humidity so it holds."),
    "guitar-order": ("shop@stringhouse.example", "Order SH-1093 shipped", "Your baritone guitar has left our warehouse. Tracking ZX449102US."),
    # Subscriptions and security
    "stream-price": ("billing@streambox.example", "Changes to your plan", "Starting next month the premium plan goes from $15.99 to $19.99. No action is needed to continue."),
    "gym-cancel": ("members@ironworks.example", "We are sorry to see you go", "Your membership ends on the 30th. You will not be billed again. Your locker must be emptied by then."),
    "login-alert": ("security@mailhost.example", "New sign-in from Windows", "We noticed a login from a device we do not recognize in Warsaw. If this was not you, change your password now."),
    "breach": ("security@shopmart.example", "Notice of data incident", "An unauthorized party accessed customer names and hashed passwords. Payment cards were not affected. We are offering a year of credit monitoring."),
    # Family and friends
    "wedding": ("ana@friends.example", "Save the date!", "We are finally doing it. September 20 at the lake house. Kids welcome. Tell us about any allergies."),
    "dad-recipe": ("dad@family.example", "the chili", "Brown the beef first, then toast the cumin. Two cans of tomatoes, one bottle of dark beer, three hours on low. Never beans."),
    "moving-help": ("sam@friends.example", "Saturday", "I can bring the truck at 9. You owe me pizza. Wrap the lamp yourself this time."),
    "sister-loan": ("jo@family.example", "paying you back", "Sending $200 now and the other $300 after the first. Thank you for covering me when my hours got cut."),
    # Work and school
    "project-postmortem": ("ops@work.example", "What went wrong on Tuesday", "A config change removed the cache, so the database took every request and fell over for 47 minutes. We will add a staged rollout."),
    "contract-renewal": ("legal@client.example", "Statement of work, version 3", "The engagement extends through December at 20 hours a week. Either side may end it with 30 days notice."),
    "course-grade": ("registrar@college.example", "Final grades posted", "Statistical Learning: A minus. Your cumulative average is 3.81. Transcripts can be ordered online."),
    "library-fine": ("desk@citylibrary.example", "Overdue item", "The Night Gardener was due on the 4th. It is 25 cents a day until you bring it back."),
}

# (id, type, query, {message id: grade})
QUERIES = [
    ("q01", "identifier", "HW-48213", {"fridge-order": 2}),
    ("q02", "identifier", "itinerary QX7RTM", {"flight-lisbon": 2, "flight-change": 2}),
    ("q03", "identifier", "claim PC-7741", {"pet-insurance": 2}),
    ("q04", "identifier", "citation 8830017", {"parking-ticket": 2}),
    ("q05", "identifier", "ZX449102US", {"guitar-order": 2}),
    ("q06", "identifier", "WH-9920", {"water-heater": 2}),
    ("q07", "identifier", "policy SM-300871", {"car-insurance": 2}),
    ("q08", "identifier", "invoice 55120", {"car-service": 2}),
    ("q09", "keyword", "Polar 300 evaporator fan", {"fridge-repair": 2, "fridge-order": 1, "fridge-recall": 1}),
    ("q10", "keyword", "rabies booster certificate", {"cat-vaccine": 2}),
    ("q11", "keyword", "pupillary distance prescription", {"eye-rx": 2}),
    ("q12", "keyword", "property tax installment", {"property-tax": 2}),
    ("q13", "keyword", "brake pads rotors", {"car-service": 2}),
    ("q14", "keyword", "shingles estimate", {"roof-quote": 2, "roof-leak": 1}),
    ("q15", "keyword", "signing bonus senior analyst", {"offer": 2}),
    ("q16", "keyword", "statement of work December", {"contract-renewal": 2}),
    ("q17", "keyword", "Lisbon reservation breakfast", {"hotel-lisbon": 2, "flight-lisbon": 1}),
    ("q18", "keyword", "vitamin D cholesterol", {"bloodwork": 2}),
    ("q19", "paraphrase", "why did my refrigerator stop getting cold", {"fridge-repair": 2, "fridge-order": 1}),
    ("q20", "paraphrase", "airline pushed my trip to Portugal later in the evening", {"flight-change": 2, "flight-lisbon": 1}),
    ("q21", "paraphrase", "what special food should the cat be eating", {"cat-vet": 2}),
    ("q22", "paraphrase", "accountant waiting on a document from me", {"tax-missing-form": 2}),
    ("q23", "paraphrase", "company that turned me down for a job", {"reject": 2}),
    ("q24", "paraphrase", "where is the rain coming into the house", {"roof-leak": 2, "roof-quote": 1}),
    ("q25", "paraphrase", "how much money is the government sending back to me", {"tax-refund": 2}),
    ("q26", "paraphrase", "someone may have broken into my email account", {"login-alert": 2, "breach": 1}),
    ("q27", "paraphrase", "how moist should the air be for the piano", {"piano-tuner": 2}),
    ("q28", "paraphrase", "what time do we go on stage", {"band-gig": 2}),
    ("q29", "paraphrase", "interest rate on the house loan", {"refi-close": 2}),
    ("q30", "paraphrase", "monthly TV service is getting more expensive", {"stream-price": 2}),
    ("q31", "paraphrase", "tooth sore after getting a cavity fixed", {"dentist": 2}),
    ("q32", "paraphrase", "relative who borrowed money from me", {"sister-loan": 2}),
    ("q33", "conceptual", "safety defects I need to get fixed for free", {"car-recall": 2, "fridge-recall": 2}),
    ("q34", "conceptual", "causes of the outage at work", {"project-postmortem": 2}),
    ("q35", "conceptual", "things that will need replacing at home soon", {"furnace": 2, "roof-quote": 1}),
    ("q36", "conceptual", "friends getting married", {"wedding": 2}),
    ("q37", "conceptual", "family cooking instructions", {"dad-recipe": 2}),
    ("q38", "conceptual", "feedback about the tempo of our song", {"band-rehearsal": 2}),
    ("q39", "conceptual", "how did I do in my classes", {"course-grade": 2}),
    ("q40", "conceptual", "who looked after my pet during vacation", {"cat-sitter": 2}),
]

FILLER = [
    ("deals@{shop}.example", "{pct}% off {item} this week", "Our {season} sale is on. Save {pct}% on {item} and get free delivery on orders over ${amount}. Offer ends Sunday."),
    ("orders@{shop}.example", "Order {code} confirmed", "Thanks for your purchase of {item}. Total ${amount}.00. We will email you when it ships."),
    ("news@{shop}.example", "The {season} edit", "Five ways to refresh your home with {item}. Read the guide and see what our customers love."),
    ("billing@{shop}.example", "Your receipt {code}", "We received your payment of ${amount}.00. Your next bill is due on the {day}th."),
    ("noreply@{shop}.example", "Reminder for the {day}th", "This is a reminder about your appointment on the {day}th. Reply to reschedule. Reference {code}."),
    ("updates@{shop}.example", "We updated our terms", "We changed our privacy policy and terms of service, effective on the {day}th. No action is needed."),
    ("jobs@{shop}.example", "New roles matching your search", "{pct} new analyst and engineer positions were posted near you. Apply early to stand out."),
    ("travel@{shop}.example", "{season} fares from ${amount}", "Fly to Lisbon, Denver or Rome this {season}. Book a flight and hotel together and save {pct}%."),
]
SHOPS = ["acorn", "bluebird", "cobalt", "driftwood", "ember", "foxglove", "granite", "harvest"]
ITEMS = ["refrigerators", "cat food", "guitar strings", "roof gutters", "eyeglass frames", "brake cleaner",
         "piano lamps", "kitchen knives", "air filters", "running shoes", "tax software", "bath towels"]


def corpus(filler=450, seed=7):
    """Return {id: (sender, subject, body)} with topic mail plus seeded noise."""
    rng = random.Random(seed)
    mail = dict(TOPIC_MAIL)
    for number in range(filler):
        sender, subject, body = FILLER[number % len(FILLER)]
        values = {"shop": rng.choice(SHOPS), "item": rng.choice(ITEMS), "pct": rng.randrange(10, 70, 5),
                  "season": rng.choice(["spring", "summer", "fall", "winter"]), "amount": rng.randrange(20, 900),
                  "day": rng.randrange(4, 29), "code": f"{rng.choice('ABCDEFG')}{rng.randrange(10000, 99999)}"}
        mail[f"filler-{number:03d}"] = tuple(part.format(**values) for part in (sender, subject, body))
    return mail
