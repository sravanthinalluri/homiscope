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
IMAGE_FOLDER = "images"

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
# AUTH
# =========================================
def signup():
    st.subheader("📝 Create Account")
    u = st.text_input("Username", key="su")
    p = st.text_input("Password", type="password", key="sp")
    if st.button("Sign Up"):
        users = load_users()
        if u in users:
            st.error("User exists")
        else:
            users[u] = hash_password(p)
            save_users(users)
            st.success("Account created!")

def login():
    st.subheader("🔐 Login")
    u = st.text_input("Username", key="lu")
    p = st.text_input("Password", type="password", key="lp")
    if st.button("Login"):
        users = load_users()
        if u in users and users[u] == hash_password(p):
            st.session_state["logged"] = True
            st.session_state["user"] = u
            st.rerun()
        else:
            st.error("Invalid credentials")

# =========================================
# LOAD CLIP MODEL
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
def get_images():
    if not Path(IMAGE_FOLDER).exists():
        st.error("❌ Create an 'images' folder and add photos")
        return []
    return [str(p) for p in Path(IMAGE_FOLDER).glob("*")
            if p.suffix.lower() in [".jpg", ".png", ".jpeg"]]

def price_of(path):
    return 40000 + abs(hash(path)) % 120000

def format_price(p):
    return f"₹{p:,} / month"

# =========================================
# ⚡ PRECOMPUTE IMAGE EMBEDDINGS
# =========================================
@st.cache_resource
def load_image_embeddings():
    data = []
    for p in get_images():
        img = Image.open(p).convert("RGB").resize((224,224))
        img = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            f = model.encode_image(img)
        data.append((p, f))
    return data

image_db = load_image_embeddings()

# =========================================
# FAST SEARCH
# =========================================
def fast_search(qf):
    results = []
    for path, f in image_db:
        sim = (qf @ f.T).item()
        results.append((sim, path))
    results.sort(reverse=True)
    return results

# =========================================
# HERO
# =========================================
def hero():
    st.markdown(f"""
    <div style="
    background:linear-gradient(135deg,#0f2027,#203a43,#2c5364);
    padding:2rem;border-radius:18px;color:white;margin-bottom:1rem;">
    <h1>🏠 HOMISCOPE</h1>
    <p>Search beyond keywords — where vision meets property.</p>
    <p></p>
    <p>Hey Welcome , {st.session_state['user']} 👋</p>
    </div>
    """, unsafe_allow_html=True)

# =========================================
# SIDEBAR
# =========================================
def sidebar():

    st.sidebar.title("🏠 HOMISCOPE")
    st.sidebar.markdown(f"👤 **{st.session_state['user']}**")

    page = st.sidebar.radio(
        "🧭 Menu",
        ["🏠 Home", "❤️ Saved", "📊 Activity", "👤 Profile", "⚙️ Settings"]
    )

    st.sidebar.markdown("---")

    minp, maxp = st.sidebar.slider(
        "💰 Price Range", 10000, 200000, (30000, 150000)
    )

    st.sidebar.selectbox("🛏 Bedrooms", ["Any", 1, 2, 3, 4])
    st.sidebar.multiselect(
        "✨ Amenities",
        ["WiFi", "Parking", "AC", "Gym", "Pool", "Security"]
    )

    st.sidebar.markdown("---")

    if st.sidebar.button("🚪 Logout"):
        st.session_state.clear()
        st.rerun()

    return page, minp, maxp

# =========================================
# ⭐ TOP PICKS
# =========================================
def top_picks():

    st.subheader("⭐ Top Picks for You")

    images = get_images()

    if images:
        cols = st.columns(4)
        for i, p in enumerate(images[:8]):
            with cols[i % 4]:
                st.image(p, use_container_width=True)
                st.caption(format_price(price_of(p)))

# =========================================
# PROPERTY CARD
# =========================================
def property_card(path, score, i):

    st.image(path, use_container_width=True)

    p = price_of(path)

    st.markdown("🆕 **New Listing**")
    st.write(f"**{format_price(p)}**")
    st.write("⭐ 4.8 (120 reviews)")
    st.caption(f"Match: {score:.2f}")

    col1, col2 = st.columns(2)

    if col1.button("View", key=f"v{i}"):
        st.session_state["selected"] = path
        st.rerun()

    if col2.button("❤️ Save", key=f"s{i}"):
        st.session_state.setdefault("saved", []).append(path)
        st.toast("Saved!")

# =========================================
# SIMILAR PROPERTIES
# =========================================
def similar(path):

    st.subheader("🏡 More Like This")

    img = Image.open(path).convert("RGB").resize((224,224))
    img = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        qf = model.encode_image(img)

    results = fast_search(qf)

    cols = st.columns(4)

    for i, (s, p) in enumerate(results[1:9]):
        with cols[i % 4]:
            st.image(p, use_container_width=True)
            st.caption(format_price(price_of(p)))

# =========================================
# DETAILS PAGE
# =========================================
def details(path):

    if st.button("⬅ Back"):
        del st.session_state["selected"]
        st.rerun()

    st.header("📋 Property Details")

    col1, col2 = st.columns([1.5, 1])

    col1.image(path, use_container_width=True)

    p = price_of(path)

    col2.metric("Price", format_price(p))
    col2.metric("Bedrooms", "2")
    col2.metric("Bathrooms", "1")
    col2.metric("Area", "1200 sqft")

    st.subheader("✨ Amenities")
    st.write("WiFi • Parking • AC • Security • Gym")

    st.subheader("📞 Contact")
    st.info("Agent: 9876543210")

    similar(path)

# =========================================
# SEARCH PAGE
# =========================================
def search_page(minp, maxp):

    tab1, tab2 = st.tabs(["🔤 Text Search", "📷 Image Search"])

    # TEXT SEARCH
    with tab1:
        q = st.text_input("Describe property")

        if q:
            text = clip.tokenize([q]).to(device)

            with torch.no_grad():
                qf = model.encode_text(text)

            results = fast_search(qf)

            cols = st.columns(3)
            i = 0

            for s, p in results:
                price = price_of(p)
                if minp <= price <= maxp:
                    with cols[i % 3]:
                        property_card(p, s, i)
                    i += 1

    # IMAGE SEARCH
    with tab2:
        up = st.file_uploader("Upload image")

        if up:
            st.image(up, width=300)

            img = Image.open(up).convert("RGB").resize((224,224))
            img = preprocess(img).unsqueeze(0).to(device)

            with torch.no_grad():
                qf = model.encode_image(img)

            results = fast_search(qf)

            cols = st.columns(3)
            i = 0

            for s, p in results:
                price = price_of(p)
                if minp <= price <= maxp:
                    with cols[i % 3]:
                        property_card(p, s, i)
                    i += 1

# =========================================
# MAIN APP
# =========================================
def main():

    if "logged" not in st.session_state:
        st.session_state["logged"] = False

    # LOGIN SCREEN
    if not st.session_state["logged"]:
        st.title("🏠 HOMISCOPE Login")
        t1, t2 = st.tabs(["Login", "Sign Up"])
        with t1: login()
        with t2: signup()
        return

    hero()

    page, minp, maxp = sidebar()

    if "selected" in st.session_state:
        details(st.session_state["selected"])

    elif page == "🏠 Home":
        top_picks()      # ⭐ NEW FEATURE
        st.markdown("---")
        search_page(minp, maxp)

    elif page == "❤️ Saved":
        st.header("❤️ Saved Properties")
        saved = st.session_state.get("saved", [])
        cols = st.columns(3)
        for i, p in enumerate(saved):
            with cols[i % 3]:
                st.image(p, use_container_width=True)

    elif page == "📊 Activity":
        st.header("📊 My Activity")
        st.write("Search history coming soon")

    elif page == "👤 Profile":
        st.header("👤 Profile")
        st.write("Username:", st.session_state["user"])

    elif page == "⚙️ Settings":
        st.header("⚙️ Settings")
        st.write("Customization options")

# =========================================
if __name__ == "__main__":
    main()
