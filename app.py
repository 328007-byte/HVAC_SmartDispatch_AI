from pathlib import Path
from io import StringIO

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# -------------------- Page setup --------------------
st.set_page_config(page_title="HVAC SmartDispatch AI", page_icon="❄️", layout="wide")
st.title("❄️ HVAC SmartDispatch AI")
st.write(
    "An HVAC call-routing prototype. The AI receptionist classifies a customer's "
    "reason for calling, then the dispatch board checks which employee is free, "
    "qualified for that call, and accepting calls."
)
st.info(
    "Classroom prototype using fictional practice calls. It simulates call handling "
    "and routing; it does not make or transfer real phone calls."
)

DATA_FILE = Path(__file__).parent / "hvac_calls.csv"
EXPECTED_COUNTS = {"Repair": 30, "Maintenance": 30, "Scheduling": 30}

# -------------------- Load and validate data --------------------
@st.cache_data
def load_data(csv_contents):
    data = pd.read_csv(StringIO(csv_contents))
    required = {"call_text", "intent"}
    if not required.issubset(data.columns):
        raise ValueError("The CSV must contain call_text and intent columns.")
    data = data[["call_text", "intent"]].copy()
    if data.isna().any().any():
        raise ValueError("The CSV has missing values. Fill in every call and intent.")
    data["call_text"] = data["call_text"].astype(str).str.strip()
    data["intent"] = data["intent"].astype(str).str.strip()
    if (data["call_text"] == "").any() or (data["intent"] == "").any():
        raise ValueError("The CSV has blank call descriptions or intent labels.")
    if len(data) != 90:
        raise ValueError(f"Expected exactly 90 practice calls; found {len(data)}.")
    counts = data["intent"].value_counts().to_dict()
    if counts != EXPECTED_COUNTS:
        raise ValueError("Expected 30 Repair, 30 Maintenance, and 30 Scheduling examples.")
    return data

@st.cache_resource
def train_and_evaluate(csv_contents):
    data = load_data(csv_contents)
    X_train, X_test, y_train, y_test = train_test_split(
        data["call_text"], data["intent"],
        test_size=0.20, stratify=data["intent"], random_state=42
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    model.fit(X_train, y_train)
    test_predictions = model.predict(X_test)
    score = accuracy_score(y_test, test_predictions)
    return model, score, len(X_test), data["intent"].value_counts()

if not DATA_FILE.exists():
    st.error("Could not find hvac_calls.csv. Put it in the same folder as app.py.")
    st.stop()

try:
    csv_contents = DATA_FILE.read_text(encoding="utf-8-sig")
    if not csv_contents.strip():
        raise ValueError("The practice CSV is empty.")
    data = load_data(csv_contents)
    model, accuracy, test_size, counts = train_and_evaluate(csv_contents)
except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Dataset problem: {error}")
    st.stop()

# -------------------- Model summary --------------------
st.subheader("Practice data and model check")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Practice calls", len(data))
m2.metric("Test accuracy", f"{accuracy:.1%}")
m3.metric("Test examples", test_size)
m4.metric("Training examples", len(data) - test_size)
count_cols = st.columns(3)
for col, label in zip(count_cols, ["Repair", "Maintenance", "Scheduling"]):
    col.metric(label, int(counts.get(label, 0)))
st.caption(
    "Accuracy is the share of held-out fictional test examples classified correctly. "
    "It is not confidence in an individual prediction or proof of real-world performance."
)

# -------------------- Employee dispatch board --------------------
st.divider()
st.subheader("Employee availability board")
st.write("Update each employee's work status and call-acceptance setting. These controls are separate.")

employees = [
    {"name": "Alex", "skills": ["Repair", "Maintenance"]},
    {"name": "Jordan", "skills": ["Maintenance", "Scheduling"]},
    {"name": "Sam", "skills": ["Repair", "Scheduling"]},
    {"name": "Taylor", "skills": ["Repair", "Maintenance", "Scheduling"]},
]

if "employee_status" not in st.session_state:
    st.session_state.employee_status = {e["name"]: "Available" for e in employees}
if "accept_calls" not in st.session_state:
    st.session_state.accept_calls = {e["name"]: True for e in employees}
if "call_log" not in st.session_state:
    st.session_state.call_log = []

status_options = ["Available", "At job site", "Traveling", "On break"]
cols = st.columns(4)
for col, employee in zip(cols, employees):
    name = employee["name"]
    with col:
        st.markdown(f"**{name}**")
        st.caption("Skills: " + ", ".join(employee["skills"]))
        st.session_state.employee_status[name] = st.selectbox(
            "Work status", status_options,
            index=status_options.index(st.session_state.employee_status[name]),
            key=f"status_{name}"
        )
        st.session_state.accept_calls[name] = st.checkbox(
            "Accepting calls", value=st.session_state.accept_calls[name],
            key=f"accept_{name}"
        )

# -------------------- Simulated AI receptionist --------------------
st.divider()
st.subheader("AI receptionist — simulate an incoming call")
call_text = st.text_area(
    "What does the customer say?",
    height=120,
    placeholder="Example: My air conditioner is running but the house is still warm."
)
if st.button("Answer call and find an employee", type="primary", use_container_width=True):
    if not call_text.strip():
        st.warning("Please enter a customer call description first.")
    else:
        intent = model.predict([call_text.strip()])[0]
        eligible = [
            e for e in employees
            if st.session_state.employee_status[e["name"]] == "Available"
            and st.session_state.accept_calls[e["name"]]
            and intent in e["skills"]
        ]
        st.markdown("### Receptionist result")
        st.write(f"**Predicted reason for calling:** {intent}")
        if eligible:
            # Simple round-robin choice among eligible employees
            chosen = eligible[len(st.session_state.call_log) % len(eligible)]
            st.success(f"Simulated call routed to **{chosen['name']}**.")
            st.caption("The employee is Available, accepting calls, and listed with the matching skill.")
            assigned = chosen["name"]
        else:
            st.warning("No matching employee is currently available and accepting calls. The call would need a dispatcher or callback.")
            assigned = "No employee available"
        st.session_state.call_log.append({
            "Customer request": call_text.strip(),
            "Predicted reason": intent,
            "Routing result": assigned
        })

# -------------------- Call activity --------------------
st.divider()
st.subheader("Recent call activity")
if st.session_state.call_log:
    st.dataframe(pd.DataFrame(st.session_state.call_log[::-1]), use_container_width=True, hide_index=True)
else:
    st.caption("No simulated calls yet. Try an example below.")

st.markdown("**Try an example**")
examples = [
    "My furnace turns on but only blows cold air.",
    "I want a seasonal tune-up before summer.",
    "Can I move my appointment to Friday afternoon?"
]
for example in examples:
    st.write("• " + example)

# -------------------- How it works and limitations --------------------
with st.expander("How it works"):
    st.markdown(
        "1. The receptionist receives a typed call description.\n"
        "2. TF-IDF converts the words into numeric text features.\n"
        "3. Logistic Regression predicts Repair, Maintenance, or Scheduling.\n"
        "4. Dispatch logic checks employee status, call acceptance, and listed skills.\n"
        "5. The prototype shows a simulated assignment or explains why no employee matches."
    )
with st.expander("Limitations and privacy"):
    st.markdown(
        "- The 90 training examples are synthetic classroom practice data, not real company calls.\n"
        "- Only three call reasons are represented; unusual requests may be misclassified.\n"
        "- Employee skills and names are sample records and should be configured by a real company.\n"
        "- This version does not connect to a phone carrier, place calls, or transfer live calls.\n"
        "- Call activity stays in the current app session; requests are not sent to external services."
    )
st.caption("HVAC SmartDispatch AI • Classroom prototype • Review AI suggestions before acting")
