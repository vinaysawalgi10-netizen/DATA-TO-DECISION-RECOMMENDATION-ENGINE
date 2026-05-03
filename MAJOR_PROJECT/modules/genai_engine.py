import os
import cohere
from typing import Dict, Any

# Ensure we use the latest supported model as per previous conversations
MODEL_NAME = os.getenv("COHERE_MODEL_NAME", "command")

def generate_insights(data_profile: Dict[str, Any], ml_results: Dict[str, Any], api_key: str) -> str:
    """
    Generate business insights using Cohere API based on data and ML results.
    """
    if not api_key:
        return "Cohere API key is missing. Please provide it in the sidebar to generate insights."

    try:
        co = cohere.Client(api_key=api_key)
        
        prompt = f"""
        You are an expert Data Scientist and Business Consultant. I have analyzed a dataset and ran machine learning models on it.
        Please provide a professional, structured, and highly actionable business report based on the following findings.
        
        DATASET OVERVIEW:
        - Total Rows: {data_profile.get('n_rows')}
        - Total Columns: {data_profile.get('n_cols')}
        - Missing Values: {data_profile.get('missing_cells')}
        
        MACHINE LEARNING RESULTS:
        - Task Type: {ml_results.get('task_type')}
        - Best Model: {ml_results.get('best_model_name', ml_results.get('best_model'))}
        - Performance Metrics: {ml_results.get('metrics')}
        - Feature Importances / Key Drivers: {ml_results.get('feature_importances', 'N/A')}
        
        REQUIREMENTS:
        1. Executive Summary: High-level overview of what the data and model mean.
        2. Key Insights: Bullet points explaining the most important findings.
        3. Actionable Recommendations (CRITICAL): Provide highly specific, decision-oriented guidance. 
           - Detail EXACTLY what strategic actions should be taken based on the data.
           - Identify key areas to improve.
           - Highlight specific risks to address.
           - Outline the immediate strategic next steps.
        
        Keep the tone professional, objective, and insightful. Format using Markdown.
        """

        response = co.chat(
            message=prompt,
            temperature=0.3
        )
        
        return response.text
        
    except Exception as e:
        error_msg = str(e).lower()
        if "404" in error_msg or "not found" in error_msg:
            return f"Error: Your API key does not have access to the default Cohere chat endpoint. Please check your Cohere API tier or generate a new Trial key."
        return f"An unexpected error occurred during GenAI generation: {str(e)}"
