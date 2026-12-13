StudyMate AI – Your Personal AI Learning Assistant

About the Project

StudyMate AI is an intelligent learning platform designed to make education smarter, easier and more interactive.

Students can upload their study materials in PDF format and transform them into personalized learning experiences.

Problem Statement

Students often struggle to understand lengthy study materials, prepare for examinations, revise important topics and evaluate their learning progress.

Our Solution

StudyMate AI provides an interactive learning environment with multiple learning and assessment features.

Key Features

- Smart PDF Analyzer: Upload PDFs and automatically extract text, chapters and topics.
- Theory Mode: Topic-wise explanations, definitions, examples, summaries and revision notes.
- AI Teacher Mode: Step-by-step teaching, interactive questions and simplified explanations.
- Video Lesson Mode: Visual lesson slides and narrated learning content.
- Ask Tutor: Ask questions and receive explanations based on uploaded study materials.
- Practice Quiz: Generate MCQs, check answers and understand mistakes.
- Mock Exam: Timed examinations, question navigation, automatic scoring and explanations.
- Performance Analytics: Track progress, identify weak topics and receive revision recommendations.

Special Feature – Dual-Mode Intelligent Learning System

StudyMate AI supports two modes:

1. Offline Mode

Provides locally processed study materials, learning assistance, quizzes and mock examinations without depending on an external AI API.

2. Gemini AI Mode

Uses Google's Gemini AI for AI-powered learning assistance when API access is available.

This dual-mode approach helps students continue learning even when Gemini API access is unavailable.

Technology Stack

- Python
- Streamlit
- Google Gemini API
- PyPDF
- Plotly
- Python-based local processing

Installation and Setup

1. Clone or download this repository.
2. Install Python and the required dependencies.

For Offline Mode:

python -m pip install -r requirements_offline.txt
python -m streamlit run app_offline.py

For Gemini AI Mode:

python -m pip install -r requirements.txt

Configure your Gemini API key securely using Streamlit secrets in a local ".streamlit/secrets.toml" file. Never upload your API key to GitHub.

Then run:

python -m streamlit run app_optimized_v2.py

Target Users

Students who want accessible, interactive and personalized learning support.

Future Scope

- More personalized learning recommendations.
- Improved visual explanations.
- Additional language support.
- Enhanced learning analytics.

AI Assistance Disclosure

AI development assistance was used during the development process, including ChatGPT and Claude. Open-source libraries and frameworks were used to build the application.

---

StudyMate AI – From Study Material to Smart Learning – Your Journey, Reimagined.
