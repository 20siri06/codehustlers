import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
import requests
import json
from typing import Dict, List, Optional
import hashlib
import pickle
from dataclasses import dataclass
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
from concurrent.futures import ThreadPoolExecutor
import asyncio
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
@dataclass
class Config:
    IBM_GRANITE_API_URL: str = "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation"
    IBM_API_KEY: str = "your_ibm_api_key_here"
    HF_MODEL_NAME: str = "microsoft/DialoGPT-large"
    CACHE_EXPIRY: int = 3600  # 1 hour
    MAX_WORKERS: int = 4

config = Config()

# Initialize session state
def init_session_state():
    """Initialize session state variables"""
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'user_profile' not in st.session_state:
        st.session_state.user_profile = {}
    if 'diagnosis_cache' not in st.session_state:
        st.session_state.diagnosis_cache = {}
    if 'health_metrics' not in st.session_state:
        st.session_state.health_metrics = {}

# Caching utilities
@st.cache_data(ttl=config.CACHE_EXPIRY)
def load_medical_knowledge():
    """Load and cache medical knowledge base"""
    return {
        'symptoms_db': {
            'fever': ['flu', 'covid-19', 'bacterial infection', 'viral infection'],
            'cough': ['flu', 'covid-19', 'asthma', 'bronchitis', 'pneumonia'],
            'headache': ['migraine', 'tension headache', 'cluster headache', 'sinusitis'],
            'chest_pain': ['heart attack', 'angina', 'pneumonia', 'muscle strain'],
            'shortness_of_breath': ['asthma', 'pneumonia', 'heart failure', 'anxiety'],
            'fatigue': ['anemia', 'depression', 'diabetes', 'thyroid disorders'],
            'nausea': ['food poisoning', 'pregnancy', 'migraine', 'gastritis']
        },
        'disease_info': {
            'flu': {
                'description': 'Viral respiratory infection',
                'common_symptoms': ['fever', 'cough', 'body aches', 'fatigue'],
                'severity': 'mild-moderate',
                'treatment': 'Rest, fluids, symptom management'
            },
            'covid-19': {
                'description': 'SARS-CoV-2 viral infection',
                'common_symptoms': ['fever', 'cough', 'loss of taste/smell', 'fatigue'],
                'severity': 'mild-severe',
                'treatment': 'Isolation, symptom management, medical monitoring'
            }
        }
    }

@st.cache_resource
def load_huggingface_models():
    """Load and cache Hugging Face models"""
    try:
        # Medical text classifier
        medical_classifier = pipeline(
            "text-classification",
            model="medicalai/ClinicalBERT",
            return_all_scores=True
        )
        
        # Symptom extraction model
        symptom_extractor = pipeline(
            "ner",
            model="Clinical-AI-Apollo/Medical-NER",
            aggregation_strategy="simple"
        )
        
        return {
            'medical_classifier': medical_classifier,
            'symptom_extractor': symptom_extractor
        }
    except Exception as e:
        logger.error(f"Error loading HuggingFace models: {e}")
        return None

class IBMGraniteClient:
    """Optimized IBM Granite LLM client"""
    
    def __init__(self, api_key: str, api_url: str):
        self.api_key = api_key
        self.api_url = api_url
        self.session = requests.Session()
        
    def generate_response(self, prompt: str, max_tokens: int = 500) -> str:
        """Generate response using IBM Granite LLM"""
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }
        
        payload = {
            "input": prompt,
            "parameters": {
                "max_new_tokens": max_tokens,
                "temperature": 0.7,
                "top_p": 0.9,
                "repetition_penalty": 1.1
            }
        }
        
        try:
            response = self.session.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json().get('results', [{}])[0].get('generated_text', '')
            else:
                logger.error(f"IBM Granite API error: {response.status_code}")
                return "I apologize, but I'm having trouble accessing the medical knowledge base right now."
                
        except Exception as e:
            logger.error(f"Error calling IBM Granite API: {e}")
            return "I'm experiencing technical difficulties. Please try again later."

class HealthAIEngine:
    """Core Health AI processing engine"""
    
    def __init__(self):
        self.granite_client = IBMGraniteClient(config.IBM_API_KEY, config.IBM_GRANITE_API_URL)
        self.hf_models = load_huggingface_models()
        self.medical_kb = load_medical_knowledge()
        
    @st.cache_data
    def diagnose_symptoms(_self, symptoms: List[str], patient_info: Dict) -> Dict:
        """AI-powered symptom diagnosis"""
        try:
            # Extract and analyze symptoms
            symptom_text = " ".join(symptoms)
            
            # Use Hugging Face NER for symptom extraction
            if _self.hf_models:
                extracted_entities = _self.hf_models['symptom_extractor'](symptom_text)
                medical_entities = [entity['word'] for entity in extracted_entities 
                                 if entity['entity_group'] in ['PROBLEM', 'TREATMENT']]
            else:
                medical_entities = symptoms
            
            # Generate diagnosis using IBM Granite
            prompt = f"""
            As a medical AI assistant, analyze these symptoms: {symptom_text}
            Patient info: Age {patient_info.get('age', 'unknown')}, 
            Gender {patient_info.get('gender', 'unknown')}
            Medical history: {patient_info.get('medical_history', 'none provided')}
            
            Provide:
            1. Top 3 possible conditions
            2. Recommended next steps
            3. Urgency level (low/medium/high)
            4. When to seek immediate care
            
            Format as structured medical assessment.
            """
            
            granite_response = _self.granite_client.generate_response(prompt)
            
            # Calculate confidence score
            confidence = _self._calculate_confidence(symptoms, medical_entities)
            
            return {
                'analysis': granite_response,
                'confidence': confidence,
                'extracted_symptoms': medical_entities,
                'urgency': _self._assess_urgency(symptoms),
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error in diagnosis: {e}")
            return {
                'analysis': 'Unable to complete analysis. Please consult a healthcare provider.',
                'confidence': 0.0,
                'urgency': 'unknown',
                'timestamp': datetime.now()
            }
    
    def _calculate_confidence(self, symptoms: List[str], extracted_entities: List[str]) -> float:
        """Calculate diagnosis confidence score"""
        base_confidence = 0.6
        entity_bonus = min(len(extracted_entities) * 0.1, 0.3)
        symptom_clarity = min(len(symptoms) * 0.05, 0.1)
        return min(base_confidence + entity_bonus + symptom_clarity, 0.95)
    
    def _assess_urgency(self, symptoms: List[str]) -> str:
        """Assess urgency level based on symptoms"""
        high_urgency_keywords = ['chest pain', 'difficulty breathing', 'severe headache', 
                               'loss of consciousness', 'severe bleeding']
        medium_urgency_keywords = ['persistent fever', 'severe pain', 'vomiting']
        
        symptom_text = " ".join(symptoms).lower()
        
        if any(keyword in symptom_text for keyword in high_urgency_keywords):
            return 'high'
        elif any(keyword in symptom_text for keyword in medium_urgency_keywords):
            return 'medium'
        else:
            return 'low'
    
    def generate_treatment_plan(self, diagnosis: Dict, patient_profile: Dict) -> Dict:
        """Generate personalized treatment recommendations"""
        prompt = f"""
        Based on the diagnosis: {diagnosis.get('analysis', '')}
        Patient profile: {patient_profile}
        
        Create a personalized treatment plan including:
        1. Immediate care recommendations
        2. Lifestyle modifications
        3. Follow-up schedule
        4. Warning signs to watch for
        5. Medication considerations (if applicable)
        
        Emphasize the importance of professional medical consultation.
        """
        
        treatment_response = self.granite_client.generate_response(prompt)
        
        return {
            'treatment_plan': treatment_response,
            'personalization_factors': self._extract_personalization_factors(patient_profile),
            'follow_up_schedule': self._generate_follow_up_schedule(diagnosis),
            'generated_at': datetime.now()
        }
    
    def _extract_personalization_factors(self, profile: Dict) -> List[str]:
        """Extract key personalization factors"""
        factors = []
        if profile.get('age'):
            if int(profile['age']) > 65:
                factors.append("Senior care considerations")
            elif int(profile['age']) < 18:
                factors.append("Pediatric care considerations")
        
        if profile.get('chronic_conditions'):
            factors.append(f"Chronic conditions: {profile['chronic_conditions']}")
        
        if profile.get('medications'):
            factors.append("Medication interactions review needed")
            
        return factors
    
    def _generate_follow_up_schedule(self, diagnosis: Dict) -> List[Dict]:
        """Generate follow-up schedule based on diagnosis"""
        urgency = diagnosis.get('urgency', 'low')
        
        if urgency == 'high':
            return [
                {'timeframe': '24 hours', 'action': 'Seek immediate medical attention'},
                {'timeframe': '48 hours', 'action': 'Follow-up with primary care physician'}
            ]
        elif urgency == 'medium':
            return [
                {'timeframe': '2-3 days', 'action': 'Monitor symptoms closely'},
                {'timeframe': '1 week', 'action': 'Schedule appointment if symptoms persist'}
            ]
        else:
            return [
                {'timeframe': '1 week', 'action': 'Monitor symptoms'},
                {'timeframe': '2 weeks', 'action': 'Follow-up if no improvement'}
            ]

def create_dashboard():
    """Create the main dashboard interface"""
    st.set_page_config(
        page_title="HealthAI Pro - AI-Powered Healthcare Assistant",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #2a5298;
    }
    .urgency-high { border-left-color: #e74c3c !important; }
    .urgency-medium { border-left-color: #f39c12 !important; }
    .urgency-low { border-left-color: #27ae60 !important; }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🏥 HealthAI Pro</h1>
        <p>AI-Powered Healthcare Assistant with IBM Granite LLMs</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize components
    init_session_state()
    health_ai = HealthAIEngine()
    
    # Sidebar for user profile
    with st.sidebar:
        st.header("👤 Patient Profile")
        
        with st.form("patient_profile"):
            age = st.number_input("Age", min_value=0, max_value=120, value=30)
            gender = st.selectbox("Gender", ["Male", "Female", "Other", "Prefer not to say"])
            chronic_conditions = st.text_area("Chronic Conditions", placeholder="e.g., diabetes, hypertension")
            medications = st.text_area("Current Medications", placeholder="List current medications")
            allergies = st.text_area("Allergies", placeholder="Known allergies")
            
            if st.form_submit_button("Save Profile"):
                st.session_state.user_profile = {
                    'age': age,
                    'gender': gender,
                    'chronic_conditions': chronic_conditions,
                    'medications': medications,
                    'allergies': allergies
                }
                st.success("Profile saved!")
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Symptom Analysis", 
        "📊 Health Dashboard", 
        "💬 AI Health Chat", 
        "📈 Health Trends"
    ])
    
    with tab1:
        st.header("AI-Powered Symptom Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Describe Your Symptoms")
            symptoms_text = st.text_area(
                "Enter your symptoms in detail:",
                placeholder="e.g., I have been experiencing fever for 2 days, along with headache and body aches...",
                height=150
            )
            
            additional_symptoms = st.multiselect(
                "Select additional symptoms:",
                ["Fever", "Cough", "Headache", "Fatigue", "Nausea", "Chest Pain", 
                 "Shortness of Breath", "Dizziness", "Joint Pain", "Skin Rash"]
            )
            
            if st.button("🔍 Analyze Symptoms", type="primary"):
                if symptoms_text or additional_symptoms:
                    with st.spinner("Analyzing symptoms with AI..."):
                        # Combine text and selected symptoms
                        all_symptoms = [symptoms_text] + additional_symptoms
                        
                        # Generate diagnosis
                        diagnosis = health_ai.diagnose_symptoms(
                            all_symptoms, 
                            st.session_state.user_profile
                        )
                        
                        # Display results
                        st.success("Analysis Complete!")
                        
                        # Urgency indicator
                        urgency = diagnosis.get('urgency', 'low')
                        urgency_colors = {
                            'high': '🔴 HIGH',
                            'medium': '🟡 MEDIUM', 
                            'low': '🟢 LOW'
                        }
                        
                        st.markdown(f"""
                        <div class="metric-card urgency-{urgency}">
                            <h3>Urgency Level: {urgency_colors[urgency]}</h3>
                            <p>Confidence Score: {diagnosis.get('confidence', 0):.1%}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Analysis results
                        st.subheader("AI Analysis Results")
                        st.write(diagnosis.get('analysis', 'No analysis available'))
                        
                        # Generate treatment plan
                        if st.button("Generate Treatment Plan"):
                            treatment = health_ai.generate_treatment_plan(
                                diagnosis, 
                                st.session_state.user_profile
                            )
                            
                            st.subheader("Personalized Treatment Recommendations")
                            st.write(treatment.get('treatment_plan', ''))
                            
                            # Follow-up schedule
                            st.subheader("Follow-up Schedule")
                            for item in treatment.get('follow_up_schedule', []):
                                st.info(f"**{item['timeframe']}**: {item['action']}")
                else:
                    st.error("Please describe your symptoms or select from the list.")
        
        with col2:
            st.subheader("Quick Health Tips")
            st.info("💡 **Remember**: This AI assistant provides preliminary analysis only. Always consult healthcare professionals for proper medical diagnosis and treatment.")
            
            st.markdown("### When to Seek Immediate Care:")
            st.markdown("""
            - Chest pain or pressure
            - Difficulty breathing
            - Severe bleeding  
            - Loss of consciousness
            - Signs of stroke
            - Severe allergic reactions
            """)
    
    with tab2:
        st.header("Health Metrics Dashboard")
        
        # Sample health metrics (in real app, these would come from user data)
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Health Score",
                value="85/100",
                delta="5",
                help="Overall health assessment based on symptoms and profile"
            )
        
        with col2:
            st.metric(
                label="Risk Level",
                value="Low",
                delta="-1 level",
                help="Current health risk assessment"
            )
        
        with col3:
            st.metric(
                label="Active Monitoring",
                value="3 items",
                help="Number of health conditions being monitored"
            )
        
        with col4:
            st.metric(
                label="AI Consultations",
                value="12",
                delta="3",
                help="Number of AI health consultations this month"
            )
        
        # Health trends chart
        st.subheader("Health Trends")
        
        # Generate sample data
        dates = pd.date_range(start='2024-01-01', end='2024-01-30', freq='D')
        health_scores = np.random.normal(85, 5, len(dates))
        
        fig = px.line(
            x=dates, 
            y=health_scores,
            title="Health Score Trend",
            labels={'x': 'Date', 'y': 'Health Score'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.header("AI Health Chat Assistant")
        
        # Chat interface
        chat_container = st.container()
        
        with chat_container:
            # Display chat history
            for i, message in enumerate(st.session_state.chat_history):
                if message["role"] == "user":
                    st.write(f"🧑 **You**: {message['content']}")
                else:
                    st.write(f"🤖 **HealthAI**: {message['content']}")
        
        # Chat input
        user_input = st.text_input(
            "Ask me anything about your health:",
            placeholder="e.g., What should I do about recurring headaches?"
        )
        
        if st.button("Send") and user_input:
            # Add user message to history
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input
            })
            
            # Generate AI response
            prompt = f"""
            As a helpful medical AI assistant, respond to this health question: {user_input}
            
            Patient profile: {st.session_state.user_profile}
            
            Provide helpful, accurate information while emphasizing the importance of professional medical consultation for serious concerns.
            """
            
            with st.spinner("AI is thinking..."):
                ai_response = health_ai.granite_client.generate_response(prompt)
            
            # Add AI response to history
            st.session_state.chat_history.append({
                "role": "assistant", 
                "content": ai_response
            })
            
            st.rerun()
    
    with tab4:
        st.header("Health Analytics & Insights")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Symptom Frequency Analysis")
            
            # Sample data for symptom frequency
            symptom_data = {
                'Symptom': ['Headache', 'Fatigue', 'Cough', 'Fever', 'Nausea'],
                'Frequency': [15, 12, 8, 5, 3]
            }
            
            fig = px.bar(
                x=symptom_data['Symptom'],
                y=symptom_data['Frequency'],
                title="Most Common Symptoms This Month"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Health Improvement Recommendations")
            
            recommendations = [
                "🏃‍♀️ Increase daily physical activity",
                "🥗 Improve dietary fiber intake", 
                "😴 Maintain consistent sleep schedule",
                "💧 Increase daily water consumption",
                "🧘‍♀️ Practice stress management techniques"
            ]
            
            for rec in recommendations:
                st.info(rec)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p>🏥 <strong>HealthAI Pro</strong> - Powered by IBM Granite LLMs & Hugging Face</p>
        <p><em>This AI assistant provides preliminary health information only. Always consult qualified healthcare professionals for medical advice, diagnosis, and treatment.</em></p>
    </div>
    """, unsafe_allow_html=True)

def main():
    """Main application entry point"""
    try:
        create_dashboard()
    except Exception as e:
        st.error(f"Application error: {e}")
        logger.error(f"Application error: {e}")

if __name__ == "__main__":
    main()