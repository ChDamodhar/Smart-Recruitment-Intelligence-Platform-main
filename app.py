import streamlit as st
import pandas as pd
import ast
import torch
import os
import sys

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from extraction import InformationExtractor
from analytics import ResumeAnalytics
from matching import SimilarityEngine
from explainability import ExplainabilityModule
from models.classifier import ResumeClassifier
from models.positional import prove_positional_encoding_effect
from models.attention import MultiHeadAttention
from ui.navigation import render_sidebar

st.set_page_config(page_title="Smart Recruitment Intelligence Platform", layout="wide", page_icon="💖")

st.markdown(f"""
<style>
:root {{
    --primary: #009688;
    --primary-light: #33b9a2;
    --primary-dark: #00675b;
    --bg: #0f0f1a;
    --sidebar-bg: #16213e;
    --text: #e0e0e0;
}}
/* Global */
.stApp {{
    background-color: var(--bg);
    color: var(--text);
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}}
/* Header */
header {{
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 0.5rem 1rem;
}}
header h1 {{
    margin: 0;
    color: var(--primary);
    font-weight: 700;
    background: linear-gradient(45deg, var(--primary-light), var(--primary-dark));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
/* Sidebar */
[data-testid="stSidebar"] {{
    background-color: var(--sidebar-bg);
    border-right: 2px solid #2d2d44;
}}
/* Buttons */
.stButton > button {{
    background: var(--primary);
    color: white;
    border: none;
    border-radius: 20px;
    padding: 0.5rem 1.5rem;
    font-weight: 600;
    transition: all 0.3s ease;
}}
.stButton > button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 4px 15px rgba(0,150,136,0.4);
}}
/* Inputs */
.stTextArea > div > div > textarea,
.stTextInput > div > div > input {{
    border-radius: 12px;
    border: 1px solid var(--primary);
    background-color: #0f172a;
    color: white;
}}
.stTextArea > div > div > textarea:focus,
.stTextInput > div > div > input:focus {{
    border-color: var(--primary-light);
    box-shadow: 0 0 8px rgba(0,150,136,0.5);
}}
/* Metric */
div[data-testid="stMetricValue"] {{
    color: var(--primary);
    font-size: 2.5rem;
    font-weight: bold;
}}
</style>
""", unsafe_allow_html=True)

# Make sure data exists
DATA_PATH = "data/synthetic_resumes.csv"
if not os.path.exists(DATA_PATH):
    import generate_data
    generate_data.generate_synthetic_resumes()

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    # Convert string representation of lists back to lists
    df['extracted_skills'] = df['extracted_skills'].apply(ast.literal_eval)
    return df

df = load_data()

page = render_sidebar()

st.title("Smart Recruitment Intelligence Platform")

extractor = InformationExtractor()
similarity_engine = SimilarityEngine()
explainability = ExplainabilityModule()

if page == "Dashboard Overview":
    st.write("Welcome to the advanced AI Recruitment Assistant.")
    st.write("This platform utilizes NLP and custom PyTorch Deep Learning models (Self-Attention) to rank and analyze candidate resumes.")
    
    st.metric("Total Resumes in Database", len(df))
    st.dataframe(df[['candidate_name', 'category', 'experience_years']].head(10))

elif page == "Task 1: Resume Analytics":
    st.header("Resume Analytics")
    analytics = ResumeAnalytics(df)
    
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(analytics.plot_category_distribution())
    with col2:
        st.pyplot(analytics.plot_experience_distribution())
        
    st.pyplot(analytics.plot_skill_wordcloud())
    st.pyplot(analytics.plot_resume_length_analysis())

elif page == "Task 2: Information Extraction":
    st.header("Information Extraction Engine")
    st.write("Upload a resume (Text) to extract Skills, Experience, Education, etc.")
    
    sample_text = st.text_area("Paste Resume Text", "I am a Data Scientist with 5 years of experience using Python, PyTorch, and SQL. I have a Master's degree.")
    if st.button("Extract"):
        res = extractor.extract_all(sample_text)
        st.json(res)

elif page == "Task 3 & 6: Ranking Engine":
    st.header("Candidate Similarity & Ranking Engine")
    st.write("Input Job Description to rank candidates.")
    
    jd_input = st.text_area("Job Description", "We need a Data Scientist with 4 years of experience, proficient in Python, SQL, and Machine Learning.")
    
    if st.button("Rank Candidates"):
        jd_extracted = extractor.extract_all(jd_input)
        st.subheader("Extracted JD Requirements")
        st.json(jd_extracted)
        
        # Prepare candidate data
        candidates_data = df.to_dict('records')
        for c in candidates_data:
            c['skills'] = c['extracted_skills']
        
        ranked = similarity_engine.rank_candidates(jd_extracted, candidates_data)
        
        st.subheader("Top 10 Ranked Candidates")
        ranked_df = pd.DataFrame(ranked)
        st.dataframe(ranked_df)

elif page == "Task 4 & 5: Deep Learning (Attention & Positional)":
    st.header("Self-Attention & Positional Encoding")
    
    st.subheader("Task 5: Positional Encoding Proof")
    st.write("Does resume order affect understanding?")
    encoded1, encoded2 = prove_positional_encoding_effect()
    
    diff = torch.sum(torch.abs(encoded1 - encoded2)).item()
    if diff > 0:
        st.success(f"Proof Successful! Order matters. The absolute difference between forward and reversed embeddings after Positional Encoding is {diff:.4f}")
    
    st.subheader("Bonus 1: MultiHead Attention Performance")
    heads = [2, 4, 8]
    d_model = 16
    seq_len = 10
    
    dummy_input = torch.rand(1, seq_len, d_model)
    results = []
    
    for h in heads:
        mha = MultiHeadAttention(d_model=d_model, num_heads=h)
        import time
        start = time.time()
        for _ in range(100):
            out, _ = mha(dummy_input, dummy_input, dummy_input)
        t = (time.time() - start) * 1000
        results.append({"Heads": h, "Time (ms) for 100 passes": round(t, 2)})
        
    st.table(pd.DataFrame(results))
    
    st.subheader("Model Training")
    st.write("Click below to train the Resume Classifier Model (Attention + Positional Encoding) on the dataset.")
    if st.button("Train Model Now"):
        with st.spinner("Training model over 10 epochs... This might take a few moments."):
            try:
                import train
                # Suppress print statements or let them show in console.
                train.train_model()
                st.success("Training Complete! The model weights have been saved successfully to models/resume_classifier.pth.")
            except Exception as e:
                st.error(f"Training failed: {e}")

elif page == "Task 7 & Bonus: Explainability Module":
    st.header("Explainability & Attention Visualization")
    
    jd_input = st.text_area("Job Description for Report", "Looking for a Software Engineer with Java and Spring Boot experience.", key="jd")
    candidate_id = st.selectbox("Select Candidate to Explain", df['id'].tolist())
    
    if st.button("Generate Report & Heatmap"):
        candidate = df[df['id'] == candidate_id].iloc[0]
        
        # Mock Ranking for the specific candidate
        jd_ext = extractor.extract_all(jd_input)
        cand_ext = {
            'skills': candidate['extracted_skills'],
            'experience_years': candidate['experience_years'],
            'projects': []
        }
        
        skill_match = similarity_engine.calculate_skill_match(jd_ext['skills'], cand_ext['skills'])
        exp_match = similarity_engine.calculate_experience_match(jd_ext.get('experience_years', 0), cand_ext['experience_years'])
        
        cand_eval = {
            'candidate_name': candidate['candidate_name'],
            'total_score': round((skill_match * 0.6) + (exp_match * 0.3), 2),
            'skill_match': round(skill_match, 2),
            'experience_match': round(exp_match, 2)
        }
        
        st.markdown(explainability.generate_hiring_report(cand_eval, jd_ext))
        
        # Bonus 2 & 3: Visualize Attention Maps
        st.subheader("Attention Map Heatmap")
        st.write("Visualizing simulated attention weights for 'Skills' (Head 0) and 'Experience' (Head 1).")
        
        # Create a dummy attention weight matrix for visualization (1, 2_heads, seq_len, seq_len)
        tokens = str(candidate['text']).split()[:15]
        seq_len = len(tokens)
        dummy_attn = torch.rand(1, 2, seq_len, seq_len)
        # Make diagonal prominent to simulate self-attention
        for i in range(seq_len):
            dummy_attn[0, 0, i, i] += 1.0
            dummy_attn[0, 1, i, i] += 0.5
            
        dummy_attn = torch.nn.functional.softmax(dummy_attn, dim=-1)
        
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(explainability.plot_attention_heatmap(dummy_attn, tokens, head_idx=0))
        with col2:
            st.pyplot(explainability.plot_attention_heatmap(dummy_attn, tokens, head_idx=1))
