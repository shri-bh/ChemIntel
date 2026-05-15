import streamlit as st
import base64
from pathlib import Path
from rag_engine import RAGEngine
import pandas as pd

@st.cache_resource
def init_rag():
    engine = RAGEngine()
    try:
        df = pd.read_csv("data.csv")
        docs = []
        for _, row in df.iterrows():
            desc = str(row['text']).strip().title()
            smiles = str(row['smiles']).strip()
            label = "Toxic" if row['label'] == 1 else "Non-Toxic"
            docs.append(f"**Compound**: {desc}\n\n**SMILES**: `{smiles}`\n\n**Known Profile**: {label}")
            
        # Add some detailed general knowledge for common queries
        docs.extend([
            "**Compound**: Aspirin (Acetylsalicylic Acid) is used to reduce pain, fever, or inflammation.\n\n**SMILES**: `CC(=O)OC1=CC=CC=C1C(=O)O`\n\n**Known Profile**: Non-Toxic",
            "**Compound**: Caffeine is a central nervous system stimulant of the methylxanthine class.\n\n**SMILES**: `CN1C=NC2=C1C(=O)N(C(=O)N2C)C`\n\n**Known Profile**: Non-Toxic",
            "**Compound**: Benzene is an organic chemical compound and a known human carcinogen.\n\n**SMILES**: `C1=CC=CC=C1`\n\n**Known Profile**: Toxic",
            "**Compound**: Sulfuric Acid is a highly corrosive mineral acid. It is a very important commodity chemical.\n\n**SMILES**: `OS(=O)(=O)O`\n\n**Known Profile**: Toxic"
        ])
        
        engine.build(docs)
    except Exception as e:
        # Fallback if data.csv is missing
        engine.build(["Database currently unavailable. Please check data.csv"])
        
    return engine

# Initialize the RAGEngine
rag_engine = init_rag()

# Set page config
st.set_page_config(
    page_title="ChemIntel | ChemBot AI",
    page_icon="🤖",
    layout="wide"
)

# Function to load and inject CSS
def local_css(file_name):
    css_path = Path("style.css")
    if not css_path.exists():
        css_path = Path("../style.css")
    
    if css_path.exists():
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Function to get base64 of an image
def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

# Inject CSS
local_css("style.css")

# Custom CSS for ChemBot
st.markdown("""
    <style>
    .chat-container {
        max-width: 800px;
        margin: 0 auto;
        padding: 2rem;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        backdrop-filter: blur(10px);
    }
    .user-msg {
        background: rgba(0, 210, 255, 0.1);
        border-left: 4px solid #00D2FF;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        color: white;
    }
    .bot-msg {
        background: rgba(57, 255, 20, 0.1);
        border-left: 4px solid #39FF14;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        color: white;
    }
    .bot-icon {
        font-size: 1.5rem;
        margin-bottom: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# --- HEADER ---
col_head1, col_head2 = st.columns([4, 1])

with col_head1:
    logo_path = Path("assets/logo.png")
    if logo_path.exists():
        logo_b64 = get_base64_of_bin_file(logo_path)
        st.markdown(f"""
            <div class="logo-container">
                <img src="data:image/png;base64,{logo_b64}" width="60" height="60">
                <span class="logo-text" style="font-size: 2rem;">ChemIntel</span>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="logo-container"><span class="logo-text" style="font-size: 2rem;">ChemIntel</span></div>', unsafe_allow_html=True)

with col_head2:
    if st.button("← Back to Home", key="back_btn"):
        st.switch_page("app.py")

st.markdown('<hr style="opacity: 0.1;">', unsafe_allow_html=True)

# --- CHEMBOT INTERFACE ---
st.title("🤖 ChemBot Assistant")
st.markdown('<p class="tagline">The ultimate AI companion for chemical intelligence and laboratory inquiries.</p>', unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! I am ChemBot. How can I assist you with your molecular research today?"}
        ]

    # Display chat messages
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-msg"><strong>You:</strong><br>{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="bot-msg"><div class="bot-icon">🟢</div><strong>ChemBot:</strong><br>{msg["content"]}</div>', unsafe_allow_html=True)

    # Chat input
    if prompt := st.chat_input("Ask ChemBot anything about chemistry..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Get the single most relevant document
        docs = rag_engine.search(prompt, top_k=1)
        best_match = docs[0] if docs else "No relevant chemical data found in the database."

        # Format a more intelligent-looking response
        response = f"""
        Based on my molecular database analysis, here is the information regarding your query:
        
        **Matched Compound/Topic**: 
        {best_match}
        
        *ChemBot's Note: If you'd like a full 3D topological analysis and ADMET profile, you can copy the SMILES string above and use the Prediction Dashboard.*
        """
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

# --- FOOTER ---
st.markdown("""
    <div class="custom-footer" style="margin-top: 3rem;">
        ChemBot v1.0 | Powered by Multi-Modal Molecular Transformers
    </div>
""", unsafe_allow_html=True)
