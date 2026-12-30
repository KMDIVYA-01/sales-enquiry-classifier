import csv
import io
import json
import os
import re
from datetime import datetime
import joblib
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, Response

app = Flask(__name__)
app.secret_key = "change-this-secret-key-for-demo"

# 1. Load the trained ML pipeline
MODEL_PATH = "sales_enquiry_model.joblib"
model = joblib.load(MODEL_PATH)

# 2. Permanent JSON file storage (no database needed)
SUBMISSIONS_FILE = "submissions.json"


def load_submissions():
    """Load saved customer enquiries from submissions.json if it exists."""
    if os.path.exists(SUBMISSIONS_FILE):
        try:
            with open(SUBMISSIONS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []
    return []


def save_submissions(data):
    """Save customer enquiries to submissions.json."""
    with open(SUBMISSIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# Load existing submissions when the app starts
contact_submissions = load_submissions()

# 3. Simple demo admin credentials
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "password123"

# 4. Suggested replies for all 9 categories
SUGGESTED_REPLIES = {
    "Price Enquiry": "Thank you for reaching out! Could you confirm the exact product model and quantity so we can share our latest price quote?",
    "Product Information": "We would be happy to share full product details, colors, warranty info, and specifications. Which specific item are you asking about?",
    "Purchase Enquiry": "Great! We can help you place your order right away. Please share the product name, quantity, and your preferred delivery address.",
    "Discount Enquiry": "Great timing! Let us know the items you are interested in and we will check the best available festive, student, or bulk discount for you.",
    "Delivery Enquiry": "We deliver across major cities with fast shipping options. Please share your pin code or city and we will confirm the estimated delivery timeline.",
    "Stock & Availability": "Let us check our live inventory for your requested size, color, or model right away. We will confirm availability shortly!",
    "Return & Refund": "We are sorry to hear there was an issue! Please share your order ID and a brief description so we can arrange a return, exchange, or refund.",
    "Payment & Billing": "We support UPI, Credit/Debit Cards, Net Banking, and Cash on Delivery. If a payment failed or was debited, please share your transaction reference ID.",
    "Order Tracking": "Please share your order ID or registered phone number and we will pull up your live shipping status and tracking link right away.",
    "Unclear Enquiry (Please rephrase)": "Could you please rephrase your question with more details about the product, price, order, discount, or delivery?"
}


def preprocess_text(text: str) -> str:
    """Clean incoming text to match training preprocessing."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def classify_message(raw_text: str):
    """Run prediction, compute probabilities, secondary intents, and reply."""
    cleaned = preprocess_text(raw_text)
    probs = model.predict_proba([cleaned])[0]
    classes = model.classes_

    ranked = sorted(
        [{"label": cls, "score": round(float(p) * 100, 1)} for cls, p in zip(classes, probs)],
        key=lambda x: x["score"],
        reverse=True
    )

    top_label = ranked[0]["label"]
    max_prob = ranked[0]["score"] / 100.0

    # Fallback if confidence is very low
    if max_prob < 0.22:
        prediction = "Unclear Enquiry (Please rephrase)"
    else:
        prediction = top_label

    # Multi-intent detection: any secondary category scoring >= 14%
    secondary_intents = [
        p["label"] for p in ranked[1:]
        if p["score"] >= 14
    ]

    reply = SUGGESTED_REPLIES.get(prediction, SUGGESTED_REPLIES["Unclear Enquiry (Please rephrase)"])

    return prediction, round(max_prob * 100, 1), ranked, secondary_intents, reply


@app.route("/")
def index():
    return render_template(
        "index.html",
        logged_in=session.get("logged_in", False),
        username=session.get("username", ""),
        submissions=contact_submissions
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Please enter a customer enquiry message."}), 400

    prediction, confidence, probabilities, secondary_intents, reply = classify_message(text)

    return jsonify({
        "mood": prediction,
        "confidence": confidence,
        "probabilities": probabilities,
        "secondary_intents": secondary_intents,
        "reply": reply
    })


@app.route("/contact", methods=["GET", "POST"])
def contact():
    submitted = False
    latest = None

    if request.method == "POST":
        name = request.form.get("name", "Anonymous").strip() or "Anonymous"
        email = request.form.get("email", "").strip()
        message = request.form.get("message", "").strip()

        if message:
            prediction, confidence, _, secondary_intents, reply = classify_message(message)
            latest = {
                "name": name,
                "email": email,
                "message": message,
                "category": prediction,
                "confidence": confidence,
                "secondary_intents": secondary_intents,
                "reply": reply,
                "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p")
            }
            contact_submissions.insert(0, latest)
            save_submissions(contact_submissions)
            submitted = True

    return render_template(
        "contact.html",
        submitted=submitted,
        latest=latest,
        logged_in=session.get("logged_in", False),
        username=session.get("username", "")
    )


@app.route("/dashboard")
def dashboard():
    total = len(contact_submissions)
    category_counts = {}
    conf_sum = 0.0

    for sub in contact_submissions:
        cat = sub.get("category", "Uncategorized")
        category_counts[cat] = category_counts.get(cat, 0) + 1
        try:
            conf_sum += float(sub.get("confidence", 0))
        except (ValueError, TypeError):
            pass

    avg_confidence = round(conf_sum / total, 1) if total > 0 else 0
    top_category = max(category_counts, key=category_counts.get) if category_counts else "—"

    return render_template(
        "dashboard.html",
        logged_in=session.get("logged_in", False),
        username=session.get("username", ""),
        total=total,
        avg_confidence=avg_confidence,
        top_category=top_category,
        category_counts=category_counts,
        submissions=contact_submissions
    )


@app.route("/delete/<int:index>", methods=["POST"])
def delete_submission(index):
    """Delete a submission by index and update submissions.json."""
    if 0 <= index < len(contact_submissions):
        contact_submissions.pop(index)
        save_submissions(contact_submissions)
    return redirect(url_for("dashboard"))


@app.route("/export")
def export_csv():
    """Export all saved customer enquiries to a downloadable CSV file."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Date & Time", "Customer Name", "Email", "Message", "Predicted Category", "Confidence (%)"])

    for sub in contact_submissions:
        writer.writerow([
            sub.get("timestamp", "—"),
            sub.get("name", ""),
            sub.get("email", ""),
            sub.get("message", ""),
            sub.get("category", ""),
            sub.get("confidence", "")
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sales_enquiries.csv"}
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["logged_in"] = True
            session["username"] = username
            return redirect(url_for("dashboard"))
        error = "Invalid username or password."

    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)