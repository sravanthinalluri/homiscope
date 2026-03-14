import streamlit as st
import torch
import clip
from PIL import Image
from pathlib import Path
import json
import hashlib

# =========================================
# CONFIG
# =========================================
st.set_page_config(page_title="HOMISCOPE", page_icon="🏠", layout="wide")

USER_DB = "users.json"

# =========================================
# USER DATABASE
# =========================================
def load_users():
    if Path(USER_DB).exists():
        return json.load(open(USER_DB))
    return {}

def save_users(users):
    json.dump(users, open(USER_DB, "w"))

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# =========================================
# AUTH FUNCTIONS (FIXED — UNIQUE KEYS)
# =========================================
def signup():
    st.subheader("📝 Create Account")

    username = st.text_input("Username", key="signup_user")
    password = st.text_input("Password", type="password", key="signup_pass")

    if st.button("Sign Up", key="signup_btn"):
        users = load_users()

        if username in users:
            st.error("User already exists")
        else:
            users[username] = hash_password(password)
            save_users(users)
            st.success("Account created! Please login.")

def login():
    st.subheader("🔐 Login")

    username = st.text_input("Username", key="login_user")
    password = st.text_input("Password", type="password", key="login_pass")

    if st.button("Login", key="login_btn"):
        users = load_users()

        if username in users and users[username] == hash_password(password):
            st.session_state["logged_in"] = True
            st.session_state["user"] = username
            st.success("Login successful!")
            st.rerun()
        else:
            st.error("Invalid credentials")

# =========================================
# LOAD AI MODEL
# =========================================
@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    return model, preprocess, device

model, preprocess, device = load_model()

# =========================================
# UTILITIES
# =========================================
def get_images(folder="images"):
    return [str(p) for p in Path(folder).glob("*")
            if p.suffix.lower() in [".jpg", ".png", ".jpeg"]]

def similarity(qf, path):
    image = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        f = model.encode_image(image)
        return (qf @ f.T).item()

def format_price(p):
    return f"₹{p/1000:.0f}K"

# =========================================
# HERO
# =========================================
def hero():
    st.markdown("""
    <div style="
    background:linear-gradient(135deg,#0f2027,#203a43,#2c5364);
    padding:2rem;border-radius:18px;color:white;margin-bottom:1.5rem;">
    <h1>🏠 HOMISCOPE</h1>
    <p>AI‑Powered Visual Property Discovery Platform</p>
    </div>
    """, unsafe_allow_html=True)

# =========================================
# PROPERTY CARD
# =========================================
def property_card(path, score, i):
    st.image(path, use_container_width=True)

    price = 50000 + (hash(path) % 100000)
    st.write(f"**{format_price(price)} / month**")
    st.caption(f"Match: {score:.2f}")

    if st.button("View Details", key=f"view_{i}"):
        st.session_state["selected"] = path
        st.rerun()

# =========================================
# SIMILAR PROPERTIES
# =========================================
def show_similar(selected_path):
    st.subheader("🏡 More Like This")

    img = preprocess(Image.open(selected_path).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        qf = model.encode_image(img)

    sims = []
    for p in get_images():
        if p != selected_path:
            sims.append((similarity(qf, p), p))

    sims.sort(reverse=True)

    cols = st.columns(4)
    for i, (s, p) in enumerate(sims[:8]):
        with cols[i % 4]:
            st.image(p, use_container_width=True)
            st.caption(format_price(60000 + hash(p) % 80000))

# =========================================
# DETAILS PAGE
# =========================================
def property_details(path):
    if st.button("⬅ Back"):
        del st.session_state["selected"]
        st.rerun()

    st.header("📋 Property Details")

    col1, col2 = st.columns([1.5, 1])

    col1.image(path, use_container_width=True)

    price = 75000 + (hash(path) % 50000)

    col2.metric("Price", format_price(price))
    col2.metric("Bedrooms", "2")
    col2.metric("Bathrooms", "1")
    col2.metric("Area", "1200 sqft")

    st.subheader("✨ Amenities")
    st.write("WiFi • Parking • AC • Security • Gym")

    st.subheader("📞 Contact")
    st.info("John Doe — 9876543210")

    show_similar(path)

# =========================================
# SEARCH PAGE
# =========================================
def search_page():

    tab1, tab2 = st.tabs(["🔤 Text Search", "📷 Image Search"])

    # TEXT SEARCH
    with tab1:
        query = st.text_input("Describe property", key="search_text")

        if query:
            text = clip.tokenize([query]).to(device)

            with torch.no_grad():
                qf = model.encode_text(text)

            results = [(similarity(qf, p), p) for p in get_images()]
            results.sort(reverse=True)

            cols = st.columns(3)
            for i, (s, p) in enumerate(results[:9]):
                with cols[i % 3]:
                    property_card(p, s, i)

    # IMAGE SEARCH
    with tab2:
        up = st.file_uploader("Upload image", key="image_upload")

        if up:
            st.image(up, width=300)

            img = preprocess(Image.open(up).convert("RGB")).unsqueeze(0).to(device)

            with torch.no_grad():
                qf = model.encode_image(img)

            results = [(similarity(qf, p), p) for p in get_images()]
            results.sort(reverse=True)

            cols = st.columns(3)
            for i, (s, p) in enumerate(results[:9]):
                with cols[i % 3]:
                    property_card(p, s, i)

# =========================================
# MAIN APP
# =========================================
def main():

    # LOGIN STATE
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False

    # ================= LOGIN SCREEN =================
    if not st.session_state["logged_in"]:
        st.title("🏠 HOMISCOPE Login")

        tab1, tab2 = st.tabs(["Login", "Sign Up"])

        with tab1:
            login()

        with tab2:
            signup()

        return

    # ================= APP AFTER LOGIN =================
    hero()

    st.sidebar.success(f"👤 {st.session_state['user']}")

    if st.sidebar.button("🚪 Logout"):
        st.session_state.clear()
        st.rerun()

    if "selected" in st.session_state:
        property_details(st.session_state["selected"])
    else:
        search_page()

# =========================================
if __name__ == "__main__":
    main()
