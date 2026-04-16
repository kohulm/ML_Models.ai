import numpy as np
import pandas as pd
import streamlit as st
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score

#to get methods from analysis.py
from analysis import suggest_improvements,generate_summary

# --- App Config ---
st.set_page_config('Machine Learning model', page_icon='⚠️')
st.title('Machine Learning model using AI 🛠')

uploaded_file = st.file_uploader('Upload a CSV file here ❯❯❯❯ ', type=['csv'])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.markdown('### Preview')
    st.dataframe(df.head())
    
    target = st.selectbox('Select target 🎯', df.columns)
    
    if target:
        # 1. Feature/Target Split
        X = df.drop(columns=[target]).copy()
        y = df[target].copy()
        
        # 2. Identify Column Types
        num_cols = X.select_dtypes(include='number').columns.tolist()
        cat_cols = X.select_dtypes(include='object').columns.tolist()
        
        # 3. Missing Value Treatment
        X[num_cols] = X[num_cols].fillna(X[num_cols].median())
        X[cat_cols] = X[cat_cols].fillna('Missing data')
        
        # 4. Encoding Features
        # Using get_dummies for features
        X = pd.get_dummies(data=X, columns=cat_cols, drop_first=True, dtype=int)
        
        # 5. Detect Problem Type & Encode Target
        if df[target].dtype == 'object':
            label = LabelEncoder()
            y = label.fit_transform(y.astype(str))
            # If it's a string and has many unique values, it might be regression, 
            # but usually, string targets = Classification
            problem_type = 'Classification'
        else:
            # If numeric, check if it behaves like classification (low unique count)
            if len(np.unique(y)) < 15:
                problem_type = 'Classification'
            else:
                problem_type = 'Regression'
                
        st.write(f'### Detected Problem Type: **{problem_type}**')
        
        # 6. Train Test Split
        xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 7. Scaling (Using a simpler approach for the whole dataframe)
        scaler = StandardScaler()
        xtrain_scaled = scaler.fit_transform(xtrain)
        xtest_scaled = scaler.transform(xtest)
        
        # 8. Model Training Loop
        results = []
        
        if problem_type == 'Regression':
            models = {
                'Linear Regression': LinearRegression(),
                'Random Forest': RandomForestRegressor(random_state=42),
                'Gradient Boosting': GradientBoostingRegressor(random_state=42)
            }
        else:
            models = {
                'Logistic Regression': LogisticRegression(max_iter=1000),
                'Random Forest': RandomForestClassifier(random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(random_state=42)
            }
        
        # Training and Evaluation
        for name, model_obj in models.items():
            model_obj.fit(xtrain_scaled, ytrain)
            ypred = model_obj.predict(xtest_scaled)
            
            if problem_type == 'Regression':
                results.append({
                    'Model_Name': name,
                    'R2 Score': round(r2_score(ytest, ypred), 3),
                    'MSE': round(mean_squared_error(ytest, ypred), 3),
                    'RMSE': round(np.sqrt(mean_squared_error(ytest, ypred)), 3)
                })
            else:
                results.append({
                    'Model_Name': name,
                    'Accuracy': round(accuracy_score(ytest, ypred), 3),
                    'Precision': round(precision_score(ytest, ypred, average='weighted'), 3),
                    'Recall': round(recall_score(ytest, ypred, average='weighted'), 3),
                    'F1 Score': round(f1_score(ytest, ypred, average='weighted'), 3)
                })
        
        # 9. Display Results
        st.success("Training Complete!")
        results_df = pd.DataFrame(results)
        st.table(results_df)
        
        if problem_type=='Regression':
            st.bar_chart(results_df.set_index('Model_Name')['R2 Score'])
            st.bar_chart(results_df.set_index('Model_Name')['RMSE'])
        else:
            st.bar_chart(results_df.set_index('Model_Name')['Accuracy'])
            st.bar_chart(results_df.set_index('Model_Name')['F1 Score'])
       
        #AI Insights
        
        if st.button('Generate Summary'):
            summary=generate_summary(results_df)
            st.write(summary)
        if st.button('Suggest Improvements'):
            suggest=suggest_improvements(results_df)
            st.write(suggest)