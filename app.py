import streamlit as st
import openai
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

# ==============================================================================
# 1. ENVIRONMENT & SECURITY SETUP
# ==============================================================================
# load_dotenv() is a security best practice. It looks for a file named '.env' 
# in your project folder and loads variables (like API keys) from it.
# This prevents you from hardcoding sensitive keys directly into your code.
load_dotenv()

# LangSmith Configuration:
# These settings connect your chatbot to LangSmith, a monitoring tool.
# - LANGCHAIN_TRACING_V2="true": Turns on detailed logging of every step.
# - LANGCHAIN_PROJECT: Sets the project name in the LangSmith dashboard.
# This allows you to debug your bot and see exactly what inputs/outputs happen.
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Simple Q&A Chatbot With OPENAI"



# ==============================================================================
# 2. PROMPT TEMPLATE (The "Persona")
# ==============================================================================
# We define a ChatPromptTemplate to structure the conversation.
# - "system": Instructions for the AI (e.g., "You are a helpful assistant").
# - "user": The template for the user's input. "{question}" is a placeholder variable.
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant . Please  repsonse to the user queries"),
        ("user", "Question:{question}")
    ]
)


# ==============================================================================
# 3. BACKEND LOGIC (The "Brain")
# ==============================================================================
# This function handles the actual communication with OpenAI.
# Arguments:
# - question: The user's text input.
# - api_key: The key entered in the sidebar.
# - engine: The model selected (e.g., gpt-4).
# - temperature: Creativity setting (0.0 = precise, 1.0 = creative).
# - max_tokens: The limit on the length of the answer.
def generate_response(question, api_key, engine, temperature, max_tokens):
    # Set the API key for this session
    openai.api_key = api_key

    # Initialize the LangChain Chat Model
    # We pass the 'engine' (model name) and the slider values here.
    llm = ChatOpenAI(
        model=engine, 
        temperature=temperature, 
        max_tokens=max_tokens
    )


    # Output Parser:
    # The raw response from OpenAI is a complex object. This parser extracts
    # just the text content string so we can display it easily.
    output_parser = StrOutputParser()

    # LCEL Chain (LangChain Expression Language):
    # This pipe '|' operator creates a workflow:
    # 1. Take input -> 2. Format Prompt -> 3. Call LLM -> 4. Parse Output
    chain = prompt | llm | output_parser
    
    # Run the chain using the user's question
    answer = chain.invoke({'question': question})
    return answer


# ==============================================================================
# 4. STREAMLIT UI (The Frontend)
# ==============================================================================
# Set the main title of the web page
st.title("Enhanced Q&A Chatbot With OpenAI")

# --- SIDEBAR SETTINGS ---
# st.sidebar places elements in the collapsible menu on the left side.
st.sidebar.title("Settings")

# API Key Input:
# type="password" hides the characters as dots for security.
api_key = st.sidebar.text_input("Enter your Open AI API Key:", type="password")

# Model Selection:
# st.selectbox gives a dropdown menu to choose the GPT version.
engine = st.sidebar.selectbox("Select Open AI model", ["gpt-4o", "gpt-4-turbo", "gpt-4"])

# Parameter Tuning:
# Sliders allow users to fine-tune the AI's behavior.
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("Max Tokens", min_value=50, max_value=300, value=150)

# --- MAIN CHAT INTERFACE ---
# Simple text instruction
st.write("Goe ahead and ask any question")

# Text Input Box:
# This captures the main query from the user.
user_input = st.text_input("You:")

# ==============================================================================
# 5. EXECUTION FLOW
# ==============================================================================
# We verify two things before running the AI:
# 1. The user typed a question (user_input is not empty).
# 2. The user provided an API Key (api_key is not empty).
if user_input and api_key:
    # Call the backend function defined above
    response = generate_response(user_input, api_key, engine, temperature, max_tokens)
    # Display the result
    st.write(response)

# Error Handling:
# If they typed a question but forgot the key, show a warning.
elif user_input:
    st.warning("Please enter the OPen AI aPi Key in the sider bar")

# Default State:
# If nothing is typed yet, prompt the user.
else:
    st.write("Please provide the user input")