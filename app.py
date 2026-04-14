from flask import Flask, render_template, request, session, redirect, url_for, jsonify
import joblib
import numpy as np
import random
from flask_session import Session
from datetime import datetime

app = Flask(__name__)
app.secret_key = "mindscan_secret_2024"
app.config["SESSION_TYPE"] = "filesystem"
Session(app)

# ── Admin credentials ──
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "mindscan123"

# ── Load ML Models ──
models = {
    "Stress":     joblib.load("models/best_stress_model.joblib"),
    "Anxiety":    joblib.load("models/best_anxiety_model.joblib"),
    "Depression": joblib.load("models/best_depression_model.joblib"),
}

# ── DASS-21 Questions ──
questions = {
    1:  "I found it hard to wind down.",
    2:  "I was aware of dryness of my mouth.",
    3:  "I couldn't seem to experience any positive feeling at all.",
    4:  "I experienced breathing difficulty.",
    5:  "I found it difficult to work up the initiative to do things.",
    6:  "I tended to over-react to situations.",
    7:  "I experienced trembling.",
    8:  "I felt that I was using a lot of nervous energy.",
    9:  "I was worried about situations in which I might panic.",
    10: "I felt that I had nothing to look forward to.",
    11: "I found myself getting agitated.",
    12: "I found it difficult to relax.",
    13: "I felt down-hearted and blue.",
    14: "I was intolerant of anything that kept me from getting on.",
    15: "I felt I was close to panic.",
    16: "I was unable to become enthusiastic about anything.",
    17: "I felt I wasn't worth much as a person.",
    18: "I felt that I was rather touchy.",
    19: "I was aware of the beating of my heart.",
    20: "I felt scared without any good reason.",
    21: "I felt that life was meaningless.",
}

level_mapping = {0:"Normal", 1:"Mild", 2:"Moderate", 3:"Severe", 4:"Extremely Severe"}

recommendations = {
    "Normal":           "Your responses do not indicate significant symptoms. Keep up your healthy habits and self-care routine.",
    "Mild":             "You report some symptoms. Monitor your feelings, practice relaxation, and maintain good sleep and nutrition.",
    "Moderate":         "Your symptoms are noticeable. Consider speaking with a counselor or trusted person for support.",
    "Severe":           "Your symptoms are elevated. Please consult a mental health professional as soon as possible.",
    "Extremely Severe": "Your symptoms are very high. Seek professional help immediately or contact a crisis helpline.",
}

MAX_QUESTIONS = 10


# ════════════════════════════════════════
#  ADMIN LOGIN / LOGOUT
# ════════════════════════════════════════

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["is_admin"] = True
            return redirect(url_for("analytics"))
        else:
            error = "Invalid username or password."
    return render_template("admin_login.html", error=error)


@app.route("/admin/logout")
def admin_logout():
    session.pop("is_admin", None)
    return redirect(url_for("index"))


def admin_required(f):
    """Decorator to protect admin-only routes."""
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("is_admin"):
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)
    return decorated


# ════════════════════════════════════════
#  CORE USER ROUTES
# ════════════════════════════════════════

@app.route("/")
def index():
    session.pop("answers", None)
    session.pop("sequence", None)
    session.pop("current_index", None)
    return render_template("index.html")


@app.route("/start", methods=["POST"])
def start():
    session["answers"]       = {}
    session["sequence"]      = random.sample(list(questions.keys()), MAX_QUESTIONS)
    session["current_index"] = 0
    session["user_name"]     = request.form.get("user_name", "Anonymous")
    session["user_age"]      = request.form.get("user_age", "")
    return redirect(url_for("question"))


@app.route("/question", methods=["GET", "POST"])
def question():
    answers       = session.get("answers", {})
    sequence      = session.get("sequence", [])
    current_index = session.get("current_index", 0)

    if request.method == "POST":
        qid   = int(request.form.get("qid"))
        score = int(request.form.get("score"))
        answers[qid] = score
        session["answers"] = answers
        current_index += 1
        session["current_index"] = current_index

    if current_index >= MAX_QUESTIONS or not sequence:
        return redirect(url_for("result"))

    qid           = sequence[current_index]
    question_text = questions[qid]
    progress      = int(current_index / MAX_QUESTIONS * 100)

    return render_template("question.html",
        qid=qid, question=question_text,
        progress=progress,
        current_num=current_index + 1,
        total=MAX_QUESTIONS)


@app.route("/result")
def result():
    answers = session.get("answers", {})
    if not answers:
        return redirect(url_for("index"))

    full_vector = [answers.get(i, 0) for i in range(1, 22)]
    features    = np.array(full_vector + [sum(full_vector)]).reshape(1, -1)

    final_results = {}
    for key, model in models.items():
        try:
            pred  = int(model.predict(features)[0])
            level = level_mapping.get(pred, "Unknown")
        except Exception:
            avg = sum(full_vector) / max(len(full_vector), 1)
            if avg <= 4:    level = "Normal"
            elif avg <= 8:  level = "Mild"
            elif avg <= 12: level = "Moderate"
            elif avg <= 16: level = "Severe"
            else:           level = "Extremely Severe"

        final_results[key] = {
            "level": level,
            "tip":   recommendations.get(level, "Please consult a professional.")
        }

    # Save to history
    history = session.get("history", [])
    history.append({
        "date":    datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "name":    session.get("user_name", "Anonymous"),
        "age":     session.get("user_age", ""),
        "results": {k: v["level"] for k, v in final_results.items()}
    })
    session["history"] = history

    return render_template("result.html", results=final_results)


@app.route("/wellness")
def wellness():
    sections = [
        {
            "grad": "linear-gradient(135deg,#7c3aed,#a78bfa)",
            "icon": "🧘",
            "title": "Stress Management",
            "tips": [
                ("Box Breathing", "Inhale 4s → Hold 4s → Exhale 4s → Hold 4s. Repeat 4 cycles to reset your nervous system instantly."),
                ("5-4-3-2-1 Grounding", "Name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, 1 you taste. Brings you to the present moment."),
                ("Progressive Muscle Relaxation", "Tense and release each muscle group from toes to forehead. Releases physical tension held in the body."),
                ("Gratitude Journaling", "Write 3 things you're grateful for every morning. After 21 days this rewires your brain toward positivity."),
            ]
        },
        {
            "grad": "linear-gradient(135deg,#06b6d4,#3b82f6)",
            "icon": "💙",
            "title": "Anxiety Relief",
            "tips": [
                ("4-7-8 Breathing", "Inhale 4s, hold 7s, exhale slowly for 8s. This ratio activates the parasympathetic nervous system fast."),
                ("Reduce Caffeine", "No coffee after noon — caffeine stays in your system for 6 hours and significantly amplifies anxiety."),
                ("Scheduled Worry Time", "Set aside 15 mins/day to worry deliberately. Outside that window, actively postpone anxious thoughts."),
                ("Cold Water on Face", "Splash cold water on your face — triggers the mammalian dive reflex and calms panic within seconds."),
            ]
        },
        {
            "grad": "linear-gradient(135deg,#f59e0b,#f97316)",
            "icon": "🌱",
            "title": "Depression Support",
            "tips": [
                ("Behavioural Activation", "Plan one small enjoyable activity each day, even when motivation is zero. Action creates motivation — not the reverse."),
                ("Morning Sunlight", "15–30 mins of morning sun boosts serotonin production naturally and regulates your sleep-wake cycle."),
                ("Social Connection", "Text or call one person daily, even briefly. Social isolation is both a symptom and amplifier of depression."),
                ("Limit Social Media", "Cap usage at 30 mins/day using app timers. Heavy scrolling is strongly linked to increased depressive symptoms."),
            ]
        },
        {
            "grad": "linear-gradient(135deg,#10b981,#06b6d4)",
            "icon": "✨",
            "title": "Daily Self-Care",
            "tips": [
                ("Sleep Hygiene", "Target 7–9 hours. No screens 1 hour before bed. Wake at the same time daily — even weekends."),
                ("Move Your Body", "Even a 20-min walk releases endorphins. 3x/week is the evidence-backed minimum for mood benefits."),
                ("Stay Hydrated", "Dehydration increases cortisol levels (your stress hormone). Aim for 8+ glasses throughout the day."),
                ("Omega-3 and Magnesium", "Walnuts, flaxseed, dark chocolate, and leafy greens support neurotransmitter production and mood regulation."),
            ]
        },
    ]
    return render_template("wellness.html", sections=sections)


# ════════════════════════════════════════
#  ADMIN-ONLY ROUTES
# ════════════════════════════════════════

@app.route("/analytics")
@admin_required
def analytics():
    return render_template("analytics.html", history=session.get("history", []))


@app.route("/api/chart-data")
@admin_required
def chart_data():
    history   = session.get("history", [])
    lv        = {"Normal":0,"Mild":1,"Moderate":2,"Severe":3,"Extremely Severe":4}
    return jsonify({
        "labels":     [f"#{i+1}" for i in range(len(history))],
        "stress":     [lv.get(h["results"].get("Stress","Normal"),0)     for h in history],
        "anxiety":    [lv.get(h["results"].get("Anxiety","Normal"),0)    for h in history],
        "depression": [lv.get(h["results"].get("Depression","Normal"),0) for h in history],
    })


@app.route("/history")
@admin_required
def history():
    return render_template("history.html", history=session.get("history", []))


@app.route("/history/clear", methods=["POST"])
@admin_required
def clear_history():
    session["history"] = []
    return redirect(url_for("history"))


@app.route("/report")
@admin_required
def report():
    history = session.get("history", [])
    if not history:
        return redirect(url_for("analytics"))
    return render_template("report.html",
        result=history[-1],
        recommendations=recommendations)


if __name__ == "__main__":
    app.run(debug=True)