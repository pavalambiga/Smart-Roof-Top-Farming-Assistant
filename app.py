import streamlit as st
import numpy as np
import json
import os
from sentence_transformers import SentenceTransformer
from PIL import Image
import requests
from io import BytesIO
import datetime

# ---------------------------
# Config / Constants
# ---------------------------
try:
    PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
except NameError:
    PROJECT_DIR = os.getcwd()

KB_DIR = os.path.join(PROJECT_DIR, "data", "kb_docs")
FAISS_INDEX_PATH = os.path.join(PROJECT_DIR, "faiss_index.bin")
EMB_PATH = os.path.join(PROJECT_DIR, "embeddings.npy")
DOC_MAP_PATH = os.path.join(PROJECT_DIR, "doc_map.json")
PROFILE_PATH = os.path.join(PROJECT_DIR, "user_profile.json")
REMINDERS_PATH = os.path.join(PROJECT_DIR, "reminders.json")
PLANTS_JSON_PATH = os.path.join(PROJECT_DIR, "plants.json")
USERS_PATH = os.path.join(PROJECT_DIR, "users.json")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")

# ---------------------------
# Initialize user file
# ---------------------------
if not os.path.exists(USERS_PATH):
    with open(USERS_PATH, "w") as f:
        json.dump({"admin": "password123"}, f)

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Rooftop Smart Farming Assistant", page_icon="🌱", layout="wide")

# ---------------------------
# Utility functions
# ---------------------------
def ensure_files():
    os.makedirs(KB_DIR, exist_ok=True)
    if not os.path.exists(PROFILE_PATH):
        with open(PROFILE_PATH, "w") as f:
            json.dump({"name": "", "sunlight": "Medium", "space_sqft": 50, "preferred": "Vegetables"}, f)
    if not os.path.exists(REMINDERS_PATH):
        with open(REMINDERS_PATH, "w") as f:
            json.dump([], f)
    if not os.path.exists(PLANTS_JSON_PATH):
        sample_plants = {
            "tomato": {"type": "Vegetable", "sunlight": "High", "space": 4, "companions": ["basil","carrot"], "avoid": ["potato"]},
            "basil": {"type": "Herb", "sunlight": "High", "space": 1, "companions": ["tomato"], "avoid": []},
            "spinach": {"type": "Vegetable", "sunlight": "Medium", "space": 2, "companions": ["lettuce"], "avoid": []}
        }
        with open(PLANTS_JSON_PATH, "w") as f:
            json.dump(sample_plants, f, indent=2)

def load_profile():
    ensure_files()
    with open(PROFILE_PATH, "r") as f:
        return json.load(f)

def save_profile(p):
    with open(PROFILE_PATH, "w") as f:
        json.dump(p, f, indent=2)

def load_reminders():
    ensure_files()
    with open(REMINDERS_PATH, "r") as f:
        return json.load(f)

def save_reminders(r):
    with open(REMINDERS_PATH, "w") as f:
        json.dump(r, f, indent=2)

def load_plants():
    ensure_files()
    with open(PLANTS_JSON_PATH, "r") as f:
        return json.load(f)

def load_users():
    with open(USERS_PATH, "r") as f:
        return json.load(f)

# ---------------------------
# Load models
# ---------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()
faiss_index = None
embeddings = None
doc_map = {}

# ---------------------------
# Retrieval / Text helpers
# ---------------------------
def cosine_sim(a,b):
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

def simplify_text(text):
    replacements = {
        "ensure": "make sure",
        "utilize": "use",
        "precipitation": "rain",
        "optimal": "best",
        "moisture": "water level",
        "fungicide": "fungus spray"
    }
    out = text
    for k,v in replacements.items():
        out = out.replace(k,v).replace(k.capitalize(),v.capitalize())
    import re
    sents = re.split(r'(?<=[.!?])\s+', out.strip())
    return " ".join(sents[:2]) if len(sents)>2 else out.strip()

def simple_sentence_selector(document_text, query, n_sentences=3):
    import re
    sentences = re.split(r'(?<=[.!?])\s+', document_text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip())>20]
    if not sentences:
        return document_text if len(document_text)<800 else document_text[:800]+"..."
    return " ".join(sentences[:n_sentences])

# ---------------------------
# Weather helpers
# ---------------------------
def get_weather_for_city(city):
    if not OPENWEATHER_API_KEY:
        return None,"No API key"
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"
    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code != 200:
            return None,f"Weather API error {resp.status_code}"
        data = resp.json()
        summary = {
            "temp": data["main"]["temp"],
            "humidity": data["main"]["humidity"],
            "weather": data["weather"][0]["description"]
        }
        return summary, None
    except Exception as e:
        return None,str(e)

def weather_based_tip(summary):
    if summary is None:
        return ""
    t = summary.get("temp")
    w = summary.get("weather","")
    tips=[]
    if t is not None:
        if t>32:
            tips.append("Very hot today — water early morning and late evening.")
        elif t>25:
            tips.append("Warm weather — water in the morning.")
        elif t<10:
            tips.append("Cold conditions — protect tender plants; avoid heavy watering.")
    if "rain" in w.lower():
        tips.append("Rain expected — skip watering today.")
    return " ".join(tips)

# ---------------------------
# Image heuristic
# ---------------------------
def analyze_leaf_image(img_bytes):
    try:
        # Load and resize image
        img = Image.open(BytesIO(img_bytes)).convert("RGB").resize((256,256))
    except Exception:
        return {"ok": False, "message": "Could not read image"}
    
    arr = np.array(img).astype(np.float32)
    r = arr[:,:,0]
    g = arr[:,:,1]
    b = arr[:,:,2]
    
    # Calculate green index
    green_index = g - (r + b)/2
    
    # Detect yellow spots (low green, high red)
    yellow_mask = (r > 100) & (g > 100) & ((r - g) > -20) & ((r - g) < 50)
    yellow_ratio = yellow_mask.sum() / (256*256)
    
    # Detect brown spots (low green and red)
    brown_mask = (r > 50) & (g < 100) & (b < 100)
    brown_ratio = brown_mask.sum() / (256*256)
    
    # Diagnose based on green index and spots
    if green_index.mean() < -10 or yellow_ratio > 0.05:
        return {"ok": True, "diagnosis": "Yellowing / Nutrient deficiency detected", "confidence": max(0.6, yellow_ratio*10)}
    elif brown_ratio > 0.03:
        return {"ok": True, "diagnosis": "Brown spots / Possible disease or sunburn", "confidence": max(0.6, brown_ratio*10)}
    elif green_index.mean() < 5:
        return {"ok": True, "diagnosis": "Slight stress — check watering & sunlight", "confidence": 0.5}
    else:
        return {"ok": True, "diagnosis": "Leaf looks generally healthy", "confidence": 0.8}

# ---------------------------
# Companion plant helper
# ---------------------------
def suggest_companions(plant_name):
    plants = load_plants()
    plant_name = plant_name.lower()
    if plant_name in plants:
        data = plants[plant_name]
        companions = data.get("companions",[])
        avoid = data.get("avoid",[])
        out=[]
        if companions:
            out.append(f"Good companion plants: {', '.join(companions)}")
        if avoid:
            out.append(f"Plants to avoid nearby: {', '.join(avoid)}")
        return " | ".join(out)
    return "No companion info available."

# ---------------------------
# Pages
# ---------------------------
ensure_files()
st.sidebar.title("Rooftop Smart Farming")
page = st.sidebar.radio("Go to", ["Home","Ask Assistant","Upload Image","Dashboard","Profile"])

# ---- Home ----
if page=="Home":
    st.header("🌿 Rooftop Smart Farming Assistant")
    st.subheader("Login")
    users = load_users()
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if username in users and users[username]==password:
            st.success(f"Welcome, {username}!")
            col1,col2,col3 = st.columns(3)
            col1.metric("FAISS Docs", len(doc_map))
            profile=load_profile()
            col2.metric("Saved profile", profile.get("name","(none)"))
            reminders=load_reminders()
            col3.metric("Active reminders", len(reminders))
            st.markdown("Ask questions, upload leaf images, and get plant care suggestions.")
        else:
            st.error("Invalid username or password")

# ---- Ask Assistant ----
elif page=="Ask Assistant":
    st.header("🤖 Ask the Assistant")
    profile = load_profile()
    st.info(f"Profile — Name: **{profile.get('name','-')}**, Sunlight: **{profile.get('sunlight','-')}**, Space: **{profile.get('space_sqft','-')} sqft**")
    query = st.text_input("Ask your question")
    city = st.text_input("Optional: Enter city for weather tips", value="")
    plant_for_companion = st.text_input("Optional: Enter plant name to get companion suggestions", value="")
    if st.button("Get Answer"):
        if not query.strip():
            st.warning("Enter a question")
        else:
            st.markdown("### ✅ Quick answer")
            st.success("Currently FAISS search disabled. You can implement retrieval later.")
        if plant_for_companion.strip():
            st.markdown("### 🌱 Companion Plant Info")
            st.info(suggest_companions(plant_for_companion.strip()))
        if city.strip():
            summary, err = get_weather_for_city(city.strip())
            tip_msg = weather_based_tip(summary) if summary else "(Weather not available)"
            st.markdown("### 🌤️ Weather Tip")
            st.info(tip_msg)

# ---- Upload Image ----
elif page=="Upload Image":
    st.header("📷 Upload Leaf Image")
    uploaded = st.file_uploader("Upload leaf (jpg/png)", type=["jpg","jpeg","png"])
    if uploaded:
        st.image(uploaded, width=380)
        raw = uploaded.getvalue()
        result = analyze_leaf_image(raw)
        if not result.get("ok"):
            st.error(result.get("message"))
        else:
            st.markdown("### Diagnosis")
            st.success(result.get("diagnosis"))
            st.markdown(f"**Confidence:** {result.get('confidence')*100:.0f}%")
            dx = result.get("diagnosis","").lower()
            if "nutrient" in dx or "chlorosis" in dx:
                st.info("Remedy: Add nitrogen rich fertilizer or iron chelate.")
            elif "stress" in dx:
                st.info("Remedy: Check watering schedule & reduce direct sun.")
            else:
                st.info("Remedy: Monitor plant; ensure balanced water and sunlight.")

# ---- Dashboard ----
elif page=="Dashboard":
    st.header("📊 Dashboard")
    reminders = load_reminders()
    r_title = st.text_input("Task")
    r_date = st.date_input("Date", value=datetime.date.today())
    r_time = st.time_input("Time", value=datetime.time(hour=8, minute=0))
    if st.button("Add reminder"):
        if r_title.strip():
            dt=datetime.datetime.combine(r_date,r_time)
            reminders.append({"title":r_title,"datetime":dt.isoformat()})
            save_reminders(reminders)
            st.success("Reminder added")
            st.experimental_rerun()
    st.subheader("Upcoming reminders")
    for rem in sorted(reminders,key=lambda x:x["datetime"]):
        st.write(f"- {rem['title']} at {rem['datetime']}")

# ---- Profile ----
elif page=="Profile":
    st.header("👤 User Profile")
    p = load_profile()
    name = st.text_input("Name", value=p.get("name",""))
    sunlight = st.selectbox("Sunlight", ["Low","Medium","High"], index=["Low","Medium","High"].index(p.get("sunlight","Medium")))
    space = st.number_input("Available space (sq ft)", min_value=1, max_value=10000, value=int(p.get("space_sqft",50)))
    pref = st.selectbox("Preferred plants", ["Vegetables","Herbs","Flowers","Mixed"], index=["Vegetables","Herbs","Flowers","Mixed"].index(p.get("preferred","Vegetables")))
    if st.button("Save Profile"):
        p.update({"name":name,"sunlight":sunlight,"space_sqft":space,"preferred":pref})
        save_profile(p)
        st.success("Profile saved")