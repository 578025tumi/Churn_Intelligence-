import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from langchain_google_genai import ChatGoogleGenerativeAI
import os

# 1. Setup
st.set_page_config(page_title="AI Customer Intelligence", layout="wide")
st.title("📊 AI-Powered Customer Retention Dashboard")

# 2. Sidebar for API Key
with st.sidebar:
    api_key = st.text_input("Enter Gemini API Key", type="password")
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key

# 3. Create Synthetic Data (Simulating a real database)
@st.cache_data
def load_data():
    np.random.seed(42)
    data = {
        'CustomerID': range(101, 111),
        'Monthly_Spend': np.random.randint(50, 500, 10),
        'Support_Calls': np.random.randint(0, 10, 10),
        'Tenure_Months': np.random.randint(1, 24, 10),
        'Last_Login_Days_Ago': np.random.randint(0, 30, 10)
    }
    df = pd.DataFrame(data)
    # Logic: If calls > 5 and login > 20 days, they are likely to churn (1)
    df['Churn_Risk'] = ((df['Support_Calls'] > 5) | (df['Last_Login_Days_Ago'] > 20)).astype(int)
    return df

df = load_data()

# 4. Train a Simple ML Model
X = df[['Monthly_Spend', 'Support_Calls', 'Tenure_Months', 'Last_Login_Days_Ago']]
y = df['Churn_Risk']
model = RandomForestClassifier()
model.fit(X, y)

# 5. UI Layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Customer Data & Risk Prediction")
    # Predict in real-time
    df['Risk_Score'] = model.predict_proba(X)[:, 1] * 100
    st.dataframe(df.style.background_gradient(subset=['Risk_Score'], cmap='Reds'))

with col2:
    st.subheader("AI Win-Back Strategy")
    
    # Filter only customers predicted to churn
    at_risk_customers = df[df['Churn_Risk'] == 1]['CustomerID'].tolist()
    
    if not at_risk_customers:
        st.write("No high-risk customers identified.")
    else:
        selected_id = st.selectbox("Select high-risk Customer ID", at_risk_customers)
        
        if st.button("Generate AI Strategy"):
            if not api_key:
                st.error("Missing API Key! Please enter it in the sidebar.")
            else:
                try:
                    # 1. Prepare data for the prompt
                    cust = df[df['CustomerID'] == selected_id].iloc[0]
                    
                    # 2. Setup the LLM explicitly
                    # We pass the key directly to ensure no 'Default Credentials' error
                    llm = ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash", 
                    api_key=api_key,           # Latest versions use 'api_key' instead of 'google_api_key'
                    temperature=0.7,
                    convert_system_message_to_human=True
                     )
                    prompt = f"""
                    Context: You are a Customer Success Expert.
                    Customer Data:
                    - ID: {selected_id}
                    - Monthly Spend: ${cust['Monthly_Spend']}
                    - Support Calls: {cust['Support_Calls']}
                    - Last Login: {cust['Last_Login_Days_Ago']} days ago
                    
                    Task: Write a highly personalized 3-sentence win-back email. 
                    Address the specific issue (too many support calls or inactivity).
                    Offer a specific discount or benefit.
                    """
                    
                    with st.spinner("AI is analyzing customer behavior..."):
                        response = llm.invoke(prompt)
                        st.success("Strategy Generated!")
                        st.markdown("### ✉️ Personalized Win-Back Email")
                        st.info(response.content)
                        
                except Exception as e:
                    # This will catch the specific Gemini error and show it to us
                    st.error(f"Gemini API Error: {str(e)}")