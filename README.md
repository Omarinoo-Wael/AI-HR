# AI Recruitment & HR Assistant

## Overview
The AI Recruitment & HR Assistant is an automated Natural Language Processing pipeline designed to streamline the candidate screening process for human resources teams.
By leveraging Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG), this application evaluates candidate resumes against specific job descriptions to generate actionable, data-driven insights. 
It empowers recruiters to efficiently rank applicant pools, identify critical skill gaps, and conduct highly contextualized technical interviews.

## Key Features
* **Resume Parsing:** Extracts text from PDF and DOCX files.
* **ATS Scoring:** Dynamically evaluates candidates using Llama-3.3.
* **Contextual Interview Kit:** Generates tailored technical questions based on applicant gaps.
* **Resume Optimization:** Suggests metric-driven improvements for weak bullet points.

## System Architecture & Tech Stack
This application leverages a modern AI pipeline designed for high-speed inference and contextual accuracy:
* **Frontend:** Streamlit
* **LLM Engine:** Groq (`llama-3.3-70b-versatile`)
* **Orchestration:** LangChain
* **Embeddings & Vector Store:** HuggingFace (`all-MiniLM-L6-v2`) and FAISS for Retrieval-Augmented Generation (RAG).
* **Document Processing:** `pypdf` and `python-docx`

## Local Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Omarinoo-Wael/AI-HR.git
    cd AI-HR
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables:**
   Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY="your_actual_api_key_here"
   ```
   *(Note: Ensure your `.env` file is added to your `.gitignore` to prevent exposing your credentials!)*

5. **Run the application:**
   ```bash
   streamlit run app.py
   ```
