# Smart Resume Screener
A Streamlit-based tool to automatically screen resumes using TF-IDF and OpenAI LLM.

## Video Submission
https://www.loom.com/share/9a7f5148211b4cfab7570fdb88a12494?sid=e12f0a39-9428-4ad0-8afe-b5394fc71984

## How to Run
1. Clone the repo:
   git clone https://github.com/<your-username>/smart-resume-screener.git
2. Go into project folder:
   cd smart-resume-screener
3. Create virtual environment:
   python -m venv .venv
4. Activate virtual environment:
   - Windows: .venv\Scripts\activate
   - Linux/Mac: source .venv/bin/activate
5. Install dependencies:
   pip install -r requirements.txt
6. Run Streamlit app:
   streamlit run app_llm.py
7. Set your OpenAI API key in `.env`:
   - Windows: setx OPENAI_API_KEY "your_key_here"
   - Linux/Mac: export OPENAI_API_KEY="your_key_here"

## Tech Stack
Python, Streamlit, Pandas, Scikit-learn, OpenAI API

## LLM Prompts
Example: "Score this resume based on skill match and experience relevance."

## Demo
[Demo Video Link Here]

## Deliverables
- GitHub repo
- Demo video
- PDF report

