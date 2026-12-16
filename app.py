"""AI Quiz Agent: generate multiple-choice quizzes on any topic with Groq and Streamlit."""

import json
import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from groq import APIConnectionError, APIError, Groq, RateLimitError

load_dotenv()

APP_TITLE = "🧠 AI Quiz Agent"
MODELS: dict[str, str] = {
    "Llama 3.3 70B (best quality)": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (fastest)": "llama-3.1-8b-instant",
}
DIFFICULTIES = ["Easy", "Medium", "Hard"]
OPTION_LABELS = ["A", "B", "C", "D"]

SYSTEM_PROMPT = (
    "You are an expert quiz writer. You always respond with valid JSON only, "
    "with no extra text, no markdown, and no code fences."
)


# ---------------------------------------------------------------------------
# Secrets and prompts
# ---------------------------------------------------------------------------
def get_api_key() -> str | None:
    """Return the Groq API key from the environment or Streamlit secrets."""
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


def build_user_prompt(topic: str, num_questions: int, difficulty: str) -> str:
    """Build the user message that asks the model for a quiz in JSON."""
    return f"""
Create a multiple-choice quiz.

Topic: {topic}
Difficulty: {difficulty}
Number of questions: {num_questions}

Return a JSON object with this exact structure:
{{
  "questions": [
    {{
      "question": "string",
      "options": ["option A", "option B", "option C", "option D"],
      "answer_index": 0,
      "explanation": "short explanation of why the answer is correct"
    }}
  ]
}}

Rules:
- Exactly {num_questions} questions.
- Exactly 4 options per question, with only one correct answer.
- answer_index is an integer from 0 to 3 pointing to the correct option.
- Make the questions accurate and appropriate for the {difficulty} level.
- Do not repeat questions.
"""


# ---------------------------------------------------------------------------
# Generation and validation
# ---------------------------------------------------------------------------
def validate_quiz(data: Any, expected_count: int) -> list[dict[str, Any]]:
    """Validate the parsed JSON and return a clean list of questions.

    Raises:
        ValueError: If the structure or any question is malformed.
    """
    if not isinstance(data, dict):
        raise ValueError("The model response was not a JSON object.")

    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("The model response did not contain a 'questions' list.")

    cleaned: list[dict[str, Any]] = []
    for i, q in enumerate(questions, start=1):
        if not isinstance(q, dict):
            raise ValueError(f"Question {i} is malformed.")

        question = q.get("question")
        options = q.get("options")
        answer_index = q.get("answer_index")

        if (
            not isinstance(question, str)
            or not question.strip()
            or not isinstance(options, list)
            or len(options) != 4
            or not all(isinstance(o, str) and o.strip() for o in options)
            or not isinstance(answer_index, int)
            or isinstance(answer_index, bool)
            or not 0 <= answer_index <= 3
        ):
            raise ValueError(f"Question {i} is malformed.")

        cleaned.append(
            {
                "question": question.strip(),
                "options": [o.strip() for o in options],
                "answer_index": answer_index,
                "explanation": str(q.get("explanation", "")).strip(),
            }
        )

    if len(cleaned) < expected_count:
        raise ValueError(
            f"Expected {expected_count} questions but received {len(cleaned)}."
        )
    return cleaned[:expected_count]


def generate_quiz(
    client: Groq, model: str, topic: str, num_questions: int, difficulty: str
) -> list[dict[str, Any]]:
    """Call the Groq API and return a validated list of quiz questions.

    Raises:
        json.JSONDecodeError: If the model output is not valid JSON.
        ValueError: If the JSON does not match the expected quiz structure.
        groq.APIError (and subclasses): If the API call fails.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(topic, num_questions, difficulty)},
        ],
        temperature=0.7,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content or ""
    data = json.loads(raw)
    return validate_quiz(data, num_questions)


# ---------------------------------------------------------------------------
# Scoring and export
# ---------------------------------------------------------------------------
def score_quiz(
    questions: list[dict[str, Any]], answers: dict[int, int | None]
) -> tuple[int, float]:
    """Return the number of correct answers and the percentage score."""
    correct = sum(
        1 for i, q in enumerate(questions) if answers.get(i) == q["answer_index"]
    )
    percent = (correct / len(questions)) * 100 if questions else 0.0
    return correct, percent


def build_results_markdown(
    topic: str, questions: list[dict[str, Any]], answers: dict[int, int | None]
) -> str:
    """Create a Markdown report of the quiz results for download."""
    correct, percent = score_quiz(questions, answers)
    lines = [
        f"# Quiz Results: {topic}",
        "",
        f"**Score:** {correct}/{len(questions)} ({percent:.0f}%)",
        "",
    ]
    for i, q in enumerate(questions):
        chosen = answers.get(i)
        status = "Correct" if chosen == q["answer_index"] else "Incorrect"
        chosen_text = q["options"][chosen] if chosen is not None else "No answer"
        lines += [
            f"## Question {i + 1}: {q['question']}",
            f"- Your answer: {chosen_text}",
            f"- Correct answer: {q['options'][q['answer_index']]}",
            f"- Result: {status}",
            f"- Explanation: {q['explanation']}",
            "",
        ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Set default values for session keys that the app relies on."""
    defaults: dict[str, Any] = {"quiz": None, "topic": "", "submitted": False}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_answer_widgets() -> None:
    """Remove stored radio button values so a quiz starts clean."""
    for key in [k for k in st.session_state if k.startswith("answer_")]:
        del st.session_state[key]


def collect_answers(questions: list[dict[str, Any]]) -> dict[int, int | None]:
    """Convert the stored radio values into option indexes."""
    answers: dict[int, int | None] = {}
    for i in range(len(questions)):
        selected = st.session_state.get(f"answer_{i}")
        answers[i] = None if selected is None else OPTION_LABELS.index(selected.split(".")[0])
    return answers


# ---------------------------------------------------------------------------
# UI sections
# ---------------------------------------------------------------------------
def render_sidebar() -> tuple[str, str, int, Groq | None]:
    """Render sidebar settings and return the selected options and client."""
    with st.sidebar:
        st.header("⚙️ Settings")
        model_label = st.selectbox("Model", list(MODELS.keys()))
        difficulty = st.select_slider("Difficulty", options=DIFFICULTIES, value="Medium")
        num_questions = st.slider("Number of questions", min_value=3, max_value=10, value=5)

        api_key = get_api_key()
        if not api_key:
            st.warning("No Groq API key found in environment or secrets.")
            api_key = st.text_input("Enter your Groq API key", type="password")
            st.caption("Get a free key at console.groq.com")

    client = Groq(api_key=api_key) if api_key else None
    return MODELS[model_label], difficulty, num_questions, client


def render_quiz_form(questions: list[dict[str, Any]]) -> None:
    """Show the quiz questions inside a form and handle submission."""
    with st.form("quiz_form"):
        for i, q in enumerate(questions):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            st.radio(
                label=f"Question {i + 1}",
                options=[f"{OPTION_LABELS[j]}. {opt}" for j, opt in enumerate(q["options"])],
                index=None,
                key=f"answer_{i}",
                label_visibility="collapsed",
            )
            st.write("")
        submitted = st.form_submit_button("✅ Submit answers", type="primary")

    if submitted:
        unanswered = [
            i for i in range(len(questions)) if st.session_state.get(f"answer_{i}") is None
        ]
        if unanswered:
            missing = ", ".join(f"Q{i + 1}" for i in unanswered)
            st.warning(f"Please answer all questions. Missing: {missing}")
        else:
            st.session_state.submitted = True
            st.rerun()


def render_results(topic: str, questions: list[dict[str, Any]]) -> None:
    """Show the score, per-question review, and action buttons."""
    answers = collect_answers(questions)
    correct, percent = score_quiz(questions, answers)

    st.subheader("📊 Results")
    st.metric("Score", f"{correct}/{len(questions)}", f"{percent:.0f}%")
    st.progress(percent / 100)

    if percent >= 80:
        st.success("Excellent work!")
    elif percent >= 50:
        st.info("Good effort. Review the explanations below.")
    else:
        st.error("Keep studying. The explanations below will help.")

    for i, q in enumerate(questions):
        is_correct = answers[i] == q["answer_index"]
        icon = "✅" if is_correct else "❌"
        chosen = answers[i]
        with st.expander(f"{icon} Q{i + 1}. {q['question']}", expanded=not is_correct):
            chosen_text = q["options"][chosen] if chosen is not None else "No answer"
            st.write(f"**Your answer:** {chosen_text}")
            st.write(f"**Correct answer:** {q['options'][q['answer_index']]}")
            if q["explanation"]:
                st.info(q["explanation"])

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔁 Retry quiz"):
            st.session_state.submitted = False
            reset_answer_widgets()
            st.rerun()
    with col2:
        if st.button("🆕 New quiz"):
            for key in ["quiz", "topic", "submitted"]:
                st.session_state.pop(key, None)
            reset_answer_widgets()
            st.rerun()
    with col3:
        st.download_button(
            "💾 Download results",
            data=build_results_markdown(topic, questions, answers),
            file_name="quiz_results.md",
            mime="text/markdown",
        )


def handle_generate(
    client: Groq, model: str, topic: str, num_questions: int, difficulty: str
) -> None:
    """Generate a quiz and store it in session state, showing friendly errors."""
    try:
        with st.spinner("Generating your quiz..."):
            questions = generate_quiz(client, model, topic, num_questions, difficulty)
        st.session_state.quiz = questions
        st.session_state.topic = topic
        st.session_state.submitted = False
        reset_answer_widgets()
    except RateLimitError:
        st.error("Rate limit reached on Groq. Please wait a moment and try again.")
    except APIConnectionError:
        st.error("Could not connect to Groq. Check your internet connection and try again.")
    except APIError as e:
        st.error(f"Groq API error: {getattr(e, 'message', e)}. Please try again.")
    except json.JSONDecodeError:
        st.error("The model returned invalid JSON. Click **Generate quiz** to retry.")
    except ValueError as e:
        st.error(f"The quiz format was incorrect: {e} Click **Generate quiz** to retry.")
    except Exception as e:  # last-resort safety net so the app never crashes
        st.error(f"Unexpected error: {e}. Click **Generate quiz** to retry.")


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main() -> None:
    """Entry point for the Streamlit app."""
    st.set_page_config(page_title="AI Quiz Agent", page_icon="🧠", layout="centered")
    st.title(APP_TITLE)
    st.caption("Enter a topic and let AI build a quiz for you.")

    init_session_state()
    model, difficulty, num_questions, client = render_sidebar()

    topic = st.text_input(
        "Topic",
        value=st.session_state.topic,
        placeholder="e.g. Python list comprehensions, World War II, Photosynthesis",
    )

    if st.button("🚀 Generate quiz", type="primary", disabled=client is None):
        if not topic.strip():
            st.warning("Please enter a topic first.")
        else:
            handle_generate(client, model, topic.strip(), num_questions, difficulty)

    if client is None:
        st.info("Add your Groq API key in the sidebar to get started.")
        return

    questions = st.session_state.quiz
    if not questions:
        st.write("👆 Enter a topic and click **Generate quiz** to begin.")
        return

    st.divider()
    st.subheader(f"Quiz: {st.session_state.topic}")

    if st.session_state.submitted:
        render_results(st.session_state.topic, questions)
    else:
        render_quiz_form(questions)


if __name__ == "__main__":
    main()
