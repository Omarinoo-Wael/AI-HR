import json
import docx
import os
import pandas as pd
from pypdf import PdfReader
import streamlit as st
from groq import Groq
from dotenv import load_dotenv

# LangChain & FAISS RAG Imports
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Load .env
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key) if api_key else None

# Cache model
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def query_groq(system_prompt: str, user_prompt: str, json_mode: bool = False):
    if not client:
        st.error("Groq API key not found. Please check your .env file or environment variables.")
        return None
    try:
        kwargs = {
            "model": "llama-3.3-70b-versatile",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.0, # No Randomness
            "max_tokens": 4096 
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
            
        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Groq API Error: {e}")
        return None

def extract_text_from_file(uploaded_file):
    if uploaded_file is None:
        return ""
    
    uploaded_file.seek(0)
    text = ""
    file_type = uploaded_file.name.split(".")[-1].lower()
    
    try:
        if file_type == "pdf":
            reader = PdfReader(uploaded_file)
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
                    
        elif file_type == "docx":
            doc = docx.Document(uploaded_file)
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text += paragraph.text.strip() + "\n"
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        for paragraph in cell.paragraphs:
                            if paragraph.text.strip():
                                text += paragraph.text.strip() + "\n"
                                
    except Exception as e:
        st.error(f"Error reading {uploaded_file.name}: {e}")
        
    return text.strip()

def build_faiss_index(file_data_list):
    embeddings = load_embedding_model()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    documents = []

    for item in file_data_list:
        chunks = text_splitter.split_text(item["text"])
        for chunk in chunks:
            doc = Document(
                page_content=chunk,
                metadata={"filename": item["name"]}
            )
            documents.append(doc)

    if not documents:
        return None 

    return FAISS.from_documents(documents, embeddings)

def retrieve_relevant_context(vectorstore, query, top_k=4, file_filter=None):
    if file_filter:
        docs_and_scores = vectorstore.similarity_search_with_score(
            query, k=top_k, filter={"filename": file_filter}
        )
    else:
        docs_and_scores = vectorstore.similarity_search_with_score(query, k=top_k)
        
    context_chunks = []
    for doc, score in docs_and_scores:
        context_chunks.append({
            "filename": doc.metadata.get("filename"),
            "content": doc.page_content,
            "vector_score": float(score)
        })
    return context_chunks

st.set_page_config(
    page_title="AI Recruitment Workspace",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "ranking_df" not in st.session_state:
    st.session_state.ranking_df = None

# Sidebar
st.sidebar.title("HR AI Assistant")
st.sidebar.markdown("---")

job_title = st.sidebar.text_input("Job Title", value="Senior Data Scientist")
job_desc = st.sidebar.text_area(
    "Target Job Description",
    height=270,
    placeholder="Paste job description requirements, key skills, and responsibilities here...",
    value="Looking for a Senior Data Scientist with 5+ years of experience in Python, Machine Learning (Scikit-Learn, XGBoost), and deep learning (PyTorch/TensorFlow). Must have experience deploying models to AWS or GCP and strong SQL skills. LLM/RAG experience is a plus."
)

# Main Section
st.title(f"Candidate Pipeline: {job_title}")
st.caption(
    "Upload candidate resumes to rank the applicant pool. Click on any row to open a candidate's deep-dive inspection panel."
)

batch_files = st.file_uploader(
    "Upload Candidate Resumes",
    accept_multiple_files=True,
    type=["pdf", "docx"],
)

run_ranking = st.button("Run Candidate Ranking", type="primary")
st.markdown("---")

if run_ranking:
    if not batch_files:
        st.warning("Please upload candidate resumes first.")
    else:
        with st.spinner("Embedding resumes and generating AI deep-dives (This may take a moment)..."):
            file_data_list = []
            
            for b_file in batch_files:
                extracted = extract_text_from_file(b_file)
                if extracted:
                    with st.expander(f"View Extracted Raw Text for {b_file.name}", expanded=False):
                        st.text_area("Extracted Resume Content", value=extracted, height=150)
                    file_data_list.append({"name": b_file.name, "text": extracted})
                    
            v_store = build_faiss_index(file_data_list)
            
            candidates_data = []
            if v_store:
                for item in file_data_list:
                    candidate_chunks = retrieve_relevant_context(
                        v_store, job_desc, top_k=5, file_filter=item['name']
                    )
                    
                    resume_header = item['text'][:800] 
                    candidate_context = f"HEADER INFO:\n{resume_header}\n---\nRELEVANT RAG CHUNKS:\n" + "\n---\n".join([c['content'] for c in candidate_chunks])
                    
                    sys_prompt = """
                    You are an executive ATS screening agent. Analyze the provided context retrieved from the resume against the target job requirements.
                    
                    Return ONLY a valid JSON object matching this exact structure:
                    {
                        "Candidate Name": "Name extracted from resume header Capitalized correctly",
                        "ATS Score": "84%",
                        "Key Strengths": "Top 3 Strengths/Skills",
                        "Match Status": "Strong Fit / Good Fit / Moderate Fit / Low Fit",
                        "Experience": "Summary of total work experience",
                        "Skill Match Ratio": "78%",
                        "Matched Keywords": ["Keyword 1", "Keyword 2"],
                        "Missing Keywords": ["Keyword 1", "Keyword 2"],
                        "Interview_Kit": [
                            {
                                "Question": "Tailored technical interview question probing a specific gap or claim",
                                "Look_For": "What specific terminology to look for in their answer"
                            },
                            {
                                "Question": "Tailored technical interview question probing a specific gap or claim",
                                "Look_For": "What specific terminology to look for in their answer"
                            }
                        ],
                        "Original Bullet": "Identify one weak experience bullet from the resume",
                        "Recommended Bullet": "Rewrite the bullet to be impactful with metrics"
                    }
                    """
                    usr_prompt = f"Job Title: {job_title}\nJob Description: {job_desc}\nCandidate Context:\n{candidate_context}"
                    
                    res = query_groq(sys_prompt, usr_prompt, json_mode=True)
                    if res:
                        try:
                            c_item = json.loads(res)
                            candidates_data.append(c_item)
                        except json.JSONDecodeError:
                            st.error(f"Failed to parse JSON for {item['name']}")
            
            if candidates_data:
                df = pd.DataFrame(candidates_data)
                
                df['sort_score'] = df['ATS Score'].astype(str).str.replace('%', '', regex=False)
                df['sort_score'] = pd.to_numeric(df['sort_score'], errors='coerce').fillna(0)
                
                df = df.sort_values(by='sort_score', ascending=False).reset_index(drop=True)
                df['Rank'] = df.index + 1
                st.session_state.ranking_df = df


# UI

if st.session_state.ranking_df is not None:
    st.subheader("Leaderboard")
    st.caption("Click on any candidate row below to inspect details.")
    
    display_cols = ["Rank", "Candidate Name", "ATS Score", "Key Strengths", "Match Status"]
    
    for col in display_cols:
        if col not in st.session_state.ranking_df.columns:
            st.session_state.ranking_df[col] = "N/A"

    event = st.dataframe(
        st.session_state.ranking_df[display_cols],
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
    )

    selected_rows = event.selection.rows

    if selected_rows:
        selected_idx = selected_rows[0]
        selected_candidate = st.session_state.ranking_df.iloc[selected_idx]
        
        st.markdown("---")
        st.header(f"Deep-Dive Inspection: {selected_candidate.get('Candidate Name', 'Unknown')}")

        st.subheader("1. ATS & Keyword Analysis")
        analysis_col1, analysis_col2 = st.columns([1, 1])

        with analysis_col1:
            st.markdown(f"**Candidate:** {selected_candidate.get('Candidate Name', 'N/A')}")
            st.markdown(f"**Extracted Strengths:** {selected_candidate.get('Key Strengths', 'N/A')}")
            st.markdown(f"**Experience:** {selected_candidate.get('Experience', 'N/A')}")

        with analysis_col2:
            m1, m2, m3 = st.columns([1, 1, 1.8])
            m1.metric(label="Overall ATS Score", value=selected_candidate.get("ATS Score", "0%"))
            m2.metric(label="Skill Match Ratio", value=selected_candidate.get("Skill Match Ratio", "0%"))
            m3.metric(label="Experience Alignment", value=selected_candidate.get("Match Status", "N/A"))

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.markdown("**Matched Keywords & Skills**")
            matched = selected_candidate.get("Matched Keywords", [])
            st.success(", ".join(matched) if isinstance(matched, list) else str(matched))
        with res_col2:
            st.markdown("**Missing Keywords**")
            missing = selected_candidate.get("Missing Keywords", [])
            st.error(", ".join(missing) if isinstance(missing, list) else str(missing))

        st.markdown("---")

        st.subheader("2. Tailored Interview Kit")
        
        interview_kit = selected_candidate.get('Interview_Kit', [])
        if isinstance(interview_kit, list):
            for i, q_data in enumerate(interview_kit, start=1):
                with st.expander(f"Q{i}: {q_data.get('Question', 'N/A')}", expanded=(i == 1)):
                    st.markdown("**What to look for in the candidate's answer:**")
                    st.info(f"- {q_data.get('Look_For', 'N/A')}")
        else:
            st.warning("No structured interview questions were generated.")

        st.markdown("---")

        st.subheader("3. Resume Optimization Feedback")
        with st.expander("Impact & Action-Verb Recommendations", expanded=True):
            st.warning(f"**Original:** {selected_candidate.get('Original Bullet', 'N/A')}")
            st.success(f"**Recommended:** {selected_candidate.get('Recommended Bullet', 'N/A')}")
            
    else:
        st.info("Select a candidate from the table above to view their complete deep-dive analysis.")
else:
    st.info("Upload candidate resumes above and click 'Run Candidate Ranking' to view the leaderboard.")