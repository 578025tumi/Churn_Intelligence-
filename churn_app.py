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
    selected_id = st.selectbox("Select high-risk Customer ID", df[df['Churn_Risk'] == 1]['CustomerID'])
    
    if st.button("Generate AI Strategy") and api_key:
        cust = df[df['CustomerID'] == selected_id].iloc[0]
        
        # Prepare the Prompt
        prompt = f"""
        Customer ID {selected_id} has a high churn risk. 
        Data: {cust['Support_Calls']} support calls, {cust['Last_Login_Days_Ago']} days since last login.
        Monthly spend: ${cust['Monthly_Spend']}.
        
        Write a short, professional 3-sentence win-back email offering a personalized 
        incentive to keep them from leaving.
        """
        
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=api_key)
        with st.spinner("Gemini is thinking..."):
            response = llm.invoke(prompt)
            st.info(response.content)
    elif not api_key:
        st.warning("Please enter your API Key in the sidebar.")