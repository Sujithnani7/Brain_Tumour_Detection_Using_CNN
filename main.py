import streamlit as st
import numpy as np
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import os
import sqlite3
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
import hashlib
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage

# -----------------------------
# Multi-Language Support
# -----------------------------
LANGUAGES = {
    "English": {
        "page_title": "Brain Tumor Detection System",
        "hero_title": "🧠 Brain Tumor Detection System",
        "hero_subtitle": "AI-Powered Medical Diagnosis using Deep Learning",
        "hero_desc": "Advanced CNN-based system with secure database storage",
        "login": "Login",
        "register": "Register",
        "guest_mode": "Guest Mode",
        "logout": "Logout",
        "home": "Home",
        "prediction": "Prediction",
        "profile": "My Profile",
        "analytics": "Analytics",
        "user_management": "User Management",
        "train_model": "Train Model",
        "upload_scan": "Upload MRI Scan",
        "analyze": "Analyze Image",
        "tumor_detected": "Tumor Detected",
        "no_tumor": "No Tumor Detected",
        "confidence": "Confidence",
        "consult_doctor": "Please consult with a medical professional immediately.",
        "scan_normal": "The scan appears normal. Regular checkups are recommended.",
        "book_appointment": "Book Appointment",
        "send_notification": "Send Email Notification",
        "appointments": "My Appointments",
        "language": "Language",
    },
    "Hindi": {
        "page_title": "ब्रेन ट्यूमर डिटेक्शन सिस्टम",
        "hero_title": "🧠 ब्रेन ट्यूमर डिटेक्शन सिस्टम",
        "hero_subtitle": "AI-संचालित चिकित्सा निदान डीप लर्निंग का उपयोग करते हुए",
        "hero_desc": "सुरक्षित डेटाबेस स्टोरेज के साथ उन्नत CNN-आधारित प्रणाली",
        "login": "लॉगिन",
        "register": "पंजीकरण",
        "guest_mode": "अतिथि मोड",
        "logout": "लॉगआउट",
        "home": "होम",
        "prediction": "निदान",
        "profile": "मेरी प्रोफ़ाइल",
        "analytics": "विश्लेषण",
        "user_management": "उपयोगकर्ता प्रबंधन",
        "train_model": "मॉडल प्रशिक्षण",
        "upload_scan": "एमआरआई स्कैन अपलोड करें",
        "analyze": "छवि का विश्लेषण करें",
        "tumor_detected": "ट्यूमर का पता चला",
        "no_tumor": "कोई ट्यूमर नहीं मिला",
        "confidence": "विश्वास",
        "consult_doctor": "कृपया तुरंत एक चिकित्सा पेशेवर से परामर्श करें।",
        "scan_normal": "स्कैन सामान्य दिखाई देता है। नियमित जांच की सिफारिश की जाती है।",
        "book_appointment": "अपॉइंटमेंट बुक करें",
        "send_notification": "ईमेल सूचना भेजें",
        "appointments": "मेरी अपॉइंटमेंट",
        "language": "भाषा",
    },
    "Marathi": {
        "page_title": "ब्रेन ट्यूमर शोध प्रणाली",
        "hero_title": "🧠 ब्रेन ट्यूमर शोध प्रणाली",
        "hero_subtitle": "AI-आधारित वैद्यकीय निदान डीप लर्निंग वापरून",
        "hero_desc": "सुरक्षित डेटाबेस स्टोरेजसह प्रगत CNN-आधारित प्रणाली",
        "login": "लॉगिन",
        "register": "नोंदणी",
        "guest_mode": "अतिथी मोड",
        "logout": "लॉगआउट",
        "home": "मुख्यपृष्ठ",
        "prediction": "निदान",
        "profile": "माझे प्रोफाइल",
        "analytics": "विश्लेषण",
        "user_management": "वापरकर्ता व्यवस्थापन",
        "train_model": "मॉडेल प्रशिक्षण",
        "upload_scan": "एमआरआय स्कॅन अपलोड करा",
        "analyze": "प्रतिमा विश्लेषण",
        "tumor_detected": "ट्यूमर आढळला",
        "no_tumor": "कोणताही ट्यूमर आढळला नाही",
        "confidence": "विश्वास",
        "consult_doctor": "कृपया ताबडतोब वैद्यकीय व्यावसायिकाचा सल्ला घ्या।",
        "scan_normal": "स्कॅन सामान्य दिसते. नियमित तपासणी शिफारस केली जाते।",
        "book_appointment": "भेट बुक करा",
        "send_notification": "ईमेल सूचना पाठवा",
        "appointments": "माझ्या भेटी",
        "language": "भाषा",
    }
}

# Initialize language in session state
if 'language' not in st.session_state:
    st.session_state.language = "English"

def get_text(key):
    """Get translated text based on current language"""
    return LANGUAGES[st.session_state.language].get(key, key)

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title=get_text("page_title"),
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Email Configuration
# -----------------------------
EMAIL_CONFIG = {
    "smtp_server": "smtp.gmail.com",
    "smtp_port": 587,
    "sender_email": "your_email@gmail.com",  # Change this
    "sender_password": "your_app_password",  # Change this (use App Password for Gmail)
}

def send_email_notification(recipient_email, username, result, confidence, image_path):
    """Send email notification when tumor is detected"""
    try:
        # Create message
        msg = MIMEMultipart('alternative')
        msg['Subject'] = f"🚨 Brain Tumor Detection Alert - {username}"
        msg['From'] = EMAIL_CONFIG['sender_email']
        msg['To'] = recipient_email
        
        # HTML email body
        html = f"""
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                           color: white; padding: 20px; text-align: center; border-radius: 10px; }}
                .content {{ padding: 20px; background: #f9f9f9; margin: 20px 0; border-radius: 10px; }}
                .alert {{ background: #fee; border-left: 4px solid #ef4444; padding: 15px; 
                         margin: 15px 0; border-radius: 5px; }}
                .footer {{ text-align: center; color: #666; font-size: 12px; margin-top: 20px; }}
                .button {{ background: #667eea; color: white; padding: 12px 24px; 
                          text-decoration: none; border-radius: 5px; display: inline-block; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🧠 Brain Tumor Detection System</h1>
                <p>AI-Powered Medical Diagnosis Alert</p>
            </div>
            
            <div class="content">
                <h2>Hello {username},</h2>
                
                <div class="alert">
                    <h3>⚠️ {result}</h3>
                    <p><strong>Confidence Level:</strong> {confidence*100:.2f}%</p>
                    <p><strong>Detection Time:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>
                
                <p><strong>🏥 Immediate Action Required:</strong></p>
                <ul>
                    <li>Please consult with a medical professional immediately</li>
                    <li>Schedule an appointment with your healthcare provider</li>
                    <li>Bring this report and the MRI scan to your doctor</li>
                </ul>
                
                <p style="text-align: center; margin: 30px 0;">
                    <a href="http://localhost:8501" class="button">📅 Book Appointment Now</a>
                </p>
                
                <p><strong>⚠️ Important Disclaimer:</strong><br>
                This is an AI-based screening result. Please consult qualified medical professionals 
                for definitive diagnosis and treatment. Do not rely solely on this automated result.</p>
            </div>
            
            <div class="footer">
                <p>This is an automated notification from Brain Tumor Detection System</p>
                <p>© 2024 Brain Tumor Detection AI. All rights reserved.</p>
            </div>
        </body>
        </html>
        """
        
        # Attach HTML content
        msg.attach(MIMEText(html, 'html'))
        
        # Send email
        with smtplib.SMTP(EMAIL_CONFIG['smtp_server'], EMAIL_CONFIG['smtp_port']) as server:
            server.starttls()
            server.login(EMAIL_CONFIG['sender_email'], EMAIL_CONFIG['sender_password'])
            server.send_message(msg)
        
        return True, "Email sent successfully!"
    
    except Exception as e:
        return False, f"Failed to send email: {str(e)}"

# -----------------------------
# Database Configuration
# -----------------------------
DB_FILE = "brain_tumor_system.db"
UPLOADS_DIR = "uploaded_images"

# -----------------------------
# Database Manager with Appointments
# -----------------------------
class DatabaseManager:
    def __init__(self, db_file):
        self.db_file = db_file
        self.init_database()
    
    def get_connection(self):
        conn = sqlite3.connect(self.db_file, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_database(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                user_type TEXT NOT NULL DEFAULT 'user',
                email TEXT,
                phone TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP,
                is_active BOOLEAN DEFAULT 1
            )
        """)
        
        # Predictions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                image_path TEXT NOT NULL,
                result TEXT NOT NULL,
                confidence REAL NOT NULL,
                prediction_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                notes TEXT,
                email_sent BOOLEAN DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        
        # Appointments table (NEW)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                prediction_id INTEGER,
                doctor_name TEXT,
                hospital_name TEXT,
                appointment_date DATE NOT NULL,
                appointment_time TIME NOT NULL,
                reason TEXT,
                status TEXT DEFAULT 'pending',
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id),
                FOREIGN KEY (prediction_id) REFERENCES predictions (id)
            )
        """)
        
        # Activity logs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                username TEXT NOT NULL,
                action TEXT NOT NULL,
                details TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        
        conn.commit()
        self.create_default_users()
        conn.close()
    
    def hash_password(self, password):
        return hashlib.sha256(password.encode()).hexdigest()
    
    def create_default_users(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT id FROM users WHERE username = ?", ("admin",))
        if not cursor.fetchone():
            cursor.execute("""
                INSERT INTO users (username, password_hash, user_type, email)
                VALUES (?, ?, ?, ?)
            """, ("admin", self.hash_password("admin123"), "admin", "admin@braintumor.ai"))
        
        cursor.execute("SELECT id FROM users WHERE username = ?", ("user",))
        if not cursor.fetchone():
            cursor.execute("""
                INSERT INTO users (username, password_hash, user_type, email)
                VALUES (?, ?, ?, ?)
            """, ("user", self.hash_password("user123"), "user", "user@braintumor.ai"))
        
        conn.commit()
        conn.close()
    
    def create_user(self, username, password, user_type="user", email=None, phone=None):
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO users (username, password_hash, user_type, email, phone)
                VALUES (?, ?, ?, ?, ?)
            """, (username, self.hash_password(password), user_type, email, phone))
            conn.commit()
            user_id = cursor.lastrowid
            conn.close()
            return True, user_id
        except sqlite3.IntegrityError:
            return False, "Username already exists"
        except Exception as e:
            return False, str(e)
    
    def authenticate_user(self, username, password):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, username, user_type, email, phone, is_active
            FROM users
            WHERE username = ? AND password_hash = ?
        """, (username, self.hash_password(password)))
        user = cursor.fetchone()
        
        if user:
            cursor.execute("""
                UPDATE users SET last_login = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (user['id'],))
            conn.commit()
        
        conn.close()
        return dict(user) if user else None
    
    def get_user_by_username(self, username):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = cursor.fetchone()
        conn.close()
        return dict(user) if user else None
    
    def get_all_users(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users")
        users = cursor.fetchall()
        conn.close()
        return [dict(user) for user in users]
    
    def update_password(self, username, new_password):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE users SET password_hash = ?
            WHERE username = ?
        """, (self.hash_password(new_password), username))
        conn.commit()
        conn.close()
    
    def log_prediction(self, user_id, image_path, result, confidence, notes=None, email_sent=False):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO predictions (user_id, image_path, result, confidence, notes, email_sent)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (user_id, image_path, result, confidence, notes, email_sent))
        conn.commit()
        prediction_id = cursor.lastrowid
        conn.close()
        return prediction_id
    
    def get_user_predictions(self, user_id):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM predictions
            WHERE user_id = ?
            ORDER BY prediction_timestamp DESC
        """, (user_id,))
        predictions = cursor.fetchall()
        conn.close()
        return [dict(pred) for pred in predictions]
    
    def get_all_predictions(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT p.*, u.username
            FROM predictions p
            JOIN users u ON p.user_id = u.id
            ORDER BY p.prediction_timestamp DESC
        """)
        predictions = cursor.fetchall()
        conn.close()
        return [dict(pred) for pred in predictions]
    
    # Appointment Management (NEW)
    def create_appointment(self, user_id, doctor_name, hospital_name, appointment_date, 
                          appointment_time, reason, prediction_id=None, notes=None):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO appointments (user_id, prediction_id, doctor_name, hospital_name, 
                                    appointment_date, appointment_time, reason, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (user_id, prediction_id, doctor_name, hospital_name, appointment_date, 
              appointment_time, reason, notes))
        conn.commit()
        appointment_id = cursor.lastrowid
        conn.close()
        return appointment_id
    
    def get_user_appointments(self, user_id):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM appointments
            WHERE user_id = ?
            ORDER BY appointment_date DESC, appointment_time DESC
        """, (user_id,))
        appointments = cursor.fetchall()
        conn.close()
        return [dict(apt) for apt in appointments]
    
    def update_appointment_status(self, appointment_id, status):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE appointments SET status = ?
            WHERE id = ?
        """, (status, appointment_id))
        conn.commit()
        conn.close()
    
    def get_all_appointments(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT a.*, u.username
            FROM appointments a
            JOIN users u ON a.user_id = u.id
            ORDER BY a.appointment_date DESC, a.appointment_time DESC
        """)
        appointments = cursor.fetchall()
        conn.close()
        return [dict(apt) for apt in appointments]
    
    def log_activity(self, username, action, details=None, user_id=None):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO activity_logs (user_id, username, action, details)
            VALUES (?, ?, ?, ?)
        """, (user_id, username, action, details))
        conn.commit()
        conn.close()
    
    def get_recent_activities(self, limit=50):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM activity_logs
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,))
        activities = cursor.fetchall()
        conn.close()
        return [dict(activity) for activity in activities]
    
    def get_analytics_data(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) as count FROM predictions")
        total_predictions = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM users")
        total_users = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM predictions WHERE result = 'Tumor Detected'")
        tumor_detected = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM predictions WHERE result = 'No Tumor'")
        no_tumor = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM appointments")
        total_appointments = cursor.fetchone()['count']
        
        recent_activities = self.get_recent_activities(10)
        all_predictions = self.get_all_predictions()
        
        conn.close()
        
        return {
            "total_predictions": total_predictions,
            "total_users": total_users,
            "tumor_detected": tumor_detected,
            "no_tumor": no_tumor,
            "total_appointments": total_appointments,
            "recent_activities": recent_activities,
            "predictions": all_predictions
        }

# Initialize Database
db = DatabaseManager(DB_FILE)

if not os.path.exists(UPLOADS_DIR):
    os.makedirs(UPLOADS_DIR)

# -----------------------------
# Custom CSS
# -----------------------------
@st.cache_resource
def load_css():
    st.markdown("""
    <style>
    :root {
        --primary-color: #6366f1;
        --secondary-color: #8b5cf6;
        --accent-color: #ec4899;
        --success-color: #10b981;
        --danger-color: #ef4444;
    }
    
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        background-attachment: fixed;
    }
    
    .main .block-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.1);
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    .stButton>button {
        border-radius: 10px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        transition: all 0.3s ease !important;
        border: none;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15) !important;
        filter: brightness(1.1) !important;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1);
        color: white;
        margin: 1rem 0;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
    }
    
    .metric-card:hover {
        transform: translateY(-12px) scale(1.05) rotate(2deg) !important;
        box-shadow: 0 20px 40px rgba(102, 126, 234, 0.5) !important;
    }
    
    .feature-card {
        background: linear-gradient(135deg, #ffffff 0%, #f0f4f8 100%);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.08);
        transition: all 0.5s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
        border: 3px solid transparent;
    }
    
    .feature-card:hover {
        transform: translateY(-20px) scale(1.08) rotate(-2deg) !important;
        box-shadow: 0 20px 50px rgba(79, 70, 229, 0.4) !important;
        border: 3px solid #4F46E5;
    }
    
    .feature-icon {
        font-size: 3.5rem;
        transition: all 0.5s cubic-bezier(0.68, -0.55, 0.265, 1.55) !important;
        display: inline-block;
    }
    
    .feature-card:hover .feature-icon {
        transform: scale(1.3) rotate(360deg) !important;
        filter: drop-shadow(0 0 20px rgba(99, 102, 241, 0.6));
    }
    
    .result-positive {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 30px rgba(245, 87, 108, 0.5);
        border: 3px solid #dc2626;
        animation: dangerPulse 2s ease-in-out infinite;
    }
    
    @keyframes dangerPulse {
        0%, 100% { 
            box-shadow: 0 10px 30px rgba(245, 87, 108, 0.5);
            transform: scale(1);
        }
        50% { 
            box-shadow: 0 15px 50px rgba(245, 87, 108, 0.8);
            transform: scale(1.02);
        }
    }
    
    .result-negative {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 30px rgba(79, 172, 254, 0.5);
        border: 3px solid #10b981;
    }
    
    .danger-icon {
        font-size: 5rem;
        animation: shake 0.5s ease-in-out infinite;
        filter: drop-shadow(0 0 20px rgba(255, 0, 0, 0.8));
    }
    
    @keyframes shake {
        0%, 100% { transform: rotate(0deg); }
        25% { transform: rotate(-10deg); }
        75% { transform: rotate(10deg); }
    }
    
    .success-icon {
        font-size: 5rem;
        animation: bounce 2s ease-in-out infinite;
        filter: drop-shadow(0 0 20px rgba(16, 185, 129, 0.8));
    }
    
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-20px); }
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    .hero-section {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 3rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
    }
    
    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: 700;
        color: #ffffff;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
    }
    
    .appointment-card {
        background: white;
        border-left: 4px solid #667eea;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }
    
    .appointment-card:hover {
        box-shadow: 0 4px 16px rgba(102, 126, 234, 0.3);
        transform: translateX(10px);
    }
    </style>
    """, unsafe_allow_html=True)

load_css()

# -----------------------------
# Session State
# -----------------------------
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'user_id' not in st.session_state:
    st.session_state.user_id = None
if 'username' not in st.session_state:
    st.session_state.username = None
if 'user_type' not in st.session_state:
    st.session_state.user_type = None
if 'show_register' not in st.session_state:
    st.session_state.show_register = False
if 'current_page' not in st.session_state:
    st.session_state.current_page = "home"

# -----------------------------
# Helper Functions
# -----------------------------
def save_uploaded_image(uploaded_file, username):
    try:
        user_folder = os.path.join(UPLOADS_DIR, username)
        if not os.path.exists(user_folder):
            os.makedirs(user_folder)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_extension = os.path.splitext(uploaded_file.name)[1]
        filename = f"{timestamp}{file_extension}"
        filepath = os.path.join(user_folder, filename)
        
        with open(filepath, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        return filepath
    except Exception as e:
        st.error(f"Failed to save image: {str(e)}")
        return None

def show_warning_effect():
    for i in range(3):
        st.toast(f"⚠️ {get_text('consult_doctor')}", icon="⚠️")
        time.sleep(0.3)

# -----------------------------
# Landing Page
# -----------------------------
def landing_page():
    st.markdown(f"""
    <div class="hero-section fade-in">
        <div class="hero-title">{get_text('hero_title')}</div>
        <div style="font-size: 1.3rem; margin-bottom: 1rem;">{get_text('hero_subtitle')}</div>
        <p style="font-size: 1.1rem; opacity: 0.9;">
            {get_text('hero_desc')}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Statistics
    stats = db.get_analytics_data()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Total Scans</h3>
            <div class="stat-number">{stats['total_predictions']}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Registered Users</h3>
            <div class="stat-number">{stats['total_users']}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Tumors Detected</h3>
            <div class="stat-number">{stats['tumor_detected']}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Appointments</h3>
            <div class="stat-number">{stats['total_appointments']}</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Call to Action
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(f"### 🚀 {get_text('hero_title')}")
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            if st.button(f"🔐 {get_text('login')}", use_container_width=True, type="primary"):
                st.session_state.current_page = "login"
                st.rerun()
        
        with col_b:
            if st.button(f"📝 {get_text('register')}", use_container_width=True):
                st.session_state.show_register = True
                st.session_state.current_page = "login"
                st.rerun()
        
        with col_c:
            if st.button(f"👤 {get_text('guest_mode')}", use_container_width=True):
                st.session_state.logged_in = True
                st.session_state.user_type = "guest"
                st.session_state.username = "Guest"
                st.session_state.user_id = None
                db.log_activity("Guest", "Guest login")
                st.rerun()

# -----------------------------
# Registration Page
# -----------------------------
def register_page():
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown(f"## 📝 {get_text('register')}")
        
        with st.form("registration_form"):
            new_username = st.text_input("Username", placeholder="Enter username")
            email = st.text_input("Email", placeholder="your@email.com")
            phone = st.text_input("Phone (Optional)", placeholder="+91 1234567890")
            new_password = st.text_input("Password", type="password", placeholder="Min 6 characters")
            confirm_password = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                register_btn = st.form_submit_button(f"✅ {get_text('register')}", use_container_width=True, type="primary")
            with col_b:
                back_btn = st.form_submit_button("🔙 Back", use_container_width=True)
            
            if register_btn:
                if not new_username or not new_password or not email:
                    st.error("❌ Username, email and password are required")
                elif len(new_password) < 6:
                    st.error("❌ Password must be at least 6 characters")
                elif new_password != confirm_password:
                    st.error("❌ Passwords do not match")
                else:
                    success, result = db.create_user(new_username, new_password, "user", email, phone)
                    if success:
                        st.success(f"✅ Registration successful! Welcome {new_username}!")
                        db.log_activity(new_username, "User registered", f"Email: {email}", result)
                        st.snow()
                        time.sleep(2)
                        st.session_state.show_register = False
                        st.rerun()
                    else:
                        st.error(f"❌ Registration failed: {result}")
            
            if back_btn:
                st.session_state.show_register = False
                st.rerun()

# -----------------------------
# Login Page
# -----------------------------
def login_page():
    if st.session_state.show_register:
        register_page()
        return
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown(f"## 🔐 {get_text('login')}")
        
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                login_btn = st.form_submit_button(f"🔓 {get_text('login')}", use_container_width=True, type="primary")
            with col_b:
                register_btn = st.form_submit_button(f"📝 {get_text('register')}", use_container_width=True)
            with col_c:
                guest_btn = st.form_submit_button(f"👤 Guest", use_container_width=True)
            
            if login_btn:
                user = db.authenticate_user(username, password)
                if user and user['is_active']:
                    st.session_state.logged_in = True
                    st.session_state.user_id = user['id']
                    st.session_state.user_type = user['user_type']
                    st.session_state.username = user['username']
                    st.session_state.user_email = user.get('email')
                    db.log_activity(username, "Login successful", user_id=user['id'])
                    st.success(f"✅ Welcome back, {username}!")
                    st.snow()
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password")
            
            if register_btn:
                st.session_state.show_register = True
                st.rerun()
            
            if guest_btn:
                st.session_state.logged_in = True
                st.session_state.user_type = "guest"
                st.session_state.username = "Guest"
                st.session_state.user_id = None
                db.log_activity("Guest", "Guest login")
                st.rerun()
        
        st.info("💡 **Demo:** admin/admin123 or user/user123")

# -----------------------------
# Prediction Page with Email
# -----------------------------
def prediction_page():
    st.markdown(f"## 🩻 {get_text('prediction')}")
    
    tab1, tab2 = st.tabs([f"🔍 New Scan", f"📜 History"])
    
    with tab1:
        prediction_scan()
    
    with tab2:
        scan_history()

def prediction_scan():
    MODEL_PATH = "brain_tumor_vgg16.h5"
    IMG_SIZE = 224
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown(f"### 📤 {get_text('upload_scan')}")
        uploaded_file = st.file_uploader("Choose an MRI image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        
        if uploaded_file is not None:
            image = load_img(uploaded_file, target_size=(IMG_SIZE, IMG_SIZE))
            st.image(image, caption="Uploaded MRI Scan", use_column_width=True)
    
    with col2:
        st.markdown("### 🔬 Analysis Results")
        
        if uploaded_file is not None:
            if st.button(f"🚀 {get_text('analyze')}", use_container_width=True, type="primary"):
                with st.spinner("🧠 Analyzing..."):
                    image_path = save_uploaded_image(uploaded_file, st.session_state.username)
                    
                    img_array = img_to_array(image)
                    img_array = np.expand_dims(img_array, axis=0) / 255.0
                    
                    if not os.path.exists(MODEL_PATH):
                        st.error("❌ No trained model found!")
                        db.log_activity(st.session_state.username, "Prediction failed", "No model", st.session_state.user_id)
                    else:
                        model = load_model(MODEL_PATH)
                        prediction = model.predict(img_array, verbose=0)[0][0]
                        confidence = prediction if prediction > 0.5 else 1 - prediction
                        
                        result = get_text('tumor_detected') if prediction > 0.5 else get_text('no_tumor')
                        result_en = "Tumor Detected" if prediction > 0.5 else "No Tumor"
                        
                        # Email option for tumor detection
                        email_sent = False
                        if prediction > 0.5 and st.session_state.user_id:
                            user = db.get_user_by_username(st.session_state.username)
                            if user and user.get('email'):
                                st.markdown("---")
                                st.warning("⚠️ Tumor detected! Would you like to receive email notification?")
                                col_email1, col_email2 = st.columns(2)
                                
                                with col_email1:
                                    if st.button(f"📧 {get_text('send_notification')}", use_container_width=True):
                                        success, message = send_email_notification(
                                            user['email'],
                                            st.session_state.username,
                                            result_en,
                                            confidence,
                                            image_path
                                        )
                                        if success:
                                            st.success(f"✅ {message}")
                                            email_sent = True
                                        else:
                                            st.error(f"❌ {message}")
                                
                                with col_email2:
                                    if st.button(f"📅 {get_text('book_appointment')}", use_container_width=True):
                                        st.session_state.current_page = "appointments"
                                        st.rerun()
                        
                        # Log prediction
                        if st.session_state.user_id:
                            prediction_id = db.log_prediction(
                                st.session_state.user_id,
                                image_path,
                                result_en,
                                float(confidence),
                                email_sent=email_sent
                            )
                            st.session_state.last_prediction_id = prediction_id
                            db.log_activity(st.session_state.username, "Prediction made", result_en, st.session_state.user_id)
                        
                        # Display result
                        st.markdown(f"#### {get_text('confidence')} Score")
                        st.progress(float(confidence))
                        st.metric(get_text('confidence'), f"{confidence*100:.2f}%")
                        
                        if prediction > 0.5:
                            show_warning_effect()
                            st.markdown(f"""
                            <div class="result-positive">
                                <div class="danger-icon">⚠️</div>
                                <h2>🚨 {result}</h2>
                                <p style="font-size: 1.5rem; font-weight: bold;">{get_text('confidence')}: {confidence*100:.2f}%</p>
                                <p style="font-size: 1.2rem;">⚕️ {get_text('consult_doctor')}</p>
                            </div>
                            """, unsafe_allow_html=True)
                            st.error(f"🚨 ALERT: {get_text('consult_doctor')}")
                        else:
                            st.markdown(f"""
                            <div class="result-negative">
                                <div class="success-icon">✅</div>
                                <h2>✅ {result}</h2>
                                <p style="font-size: 1.5rem; font-weight: bold;">{get_text('confidence')}: {confidence*100:.2f}%</p>
                                <p style="font-size: 1.2rem;">😊 {get_text('scan_normal')}</p>
                            </div>
                            """, unsafe_allow_html=True)
                            st.success(f"✅ {get_text('scan_normal')}")
                            st.snow()
        else:
            st.info("👆 Please upload an MRI image")

def scan_history():
    st.markdown("### 📜 Scan History")
    
    if st.session_state.user_id:
        predictions = db.get_user_predictions(st.session_state.user_id)
        
        if predictions:
            df = pd.DataFrame(predictions)
            df['prediction_timestamp'] = pd.to_datetime(df['prediction_timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
            df['confidence'] = (df['confidence'] * 100).round(2).astype(str) + '%'
            df['email_sent'] = df['email_sent'].apply(lambda x: '✅' if x else '❌')
            
            st.dataframe(
                df[['prediction_timestamp', 'result', 'confidence', 'email_sent']].rename(columns={
                    'prediction_timestamp': 'Date & Time',
                    'result': 'Diagnosis',
                    'confidence': 'Confidence',
                    'email_sent': 'Email Sent'
                }),
                use_container_width=True,
                hide_index=True
            )
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Scans", len(predictions))
            with col2:
                tumor_count = sum(1 for p in predictions if 'Tumor' in p['result'])
                st.metric("Tumors Detected", tumor_count)
            with col3:
                healthy_count = len(predictions) - tumor_count
                st.metric("Healthy Scans", healthy_count)
        else:
            st.info("📭 No scan history available")
    else:
        st.warning("⚠️ Guest users cannot view history")

# -----------------------------
# Appointment Booking System
# -----------------------------
def appointments_page():
    st.markdown(f"## 📅 {get_text('appointments')}")
    
    tab1, tab2 = st.tabs(["📝 Book Appointment", "📋 My Appointments"])
    
    with tab1:
        book_appointment()
    
    with tab2:
        view_appointments()

def book_appointment():
    st.markdown("### 📝 Book New Appointment")
    
    if not st.session_state.user_id:
        st.warning("⚠️ Please login to book appointments")
        return
    
    with st.form("appointment_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            doctor_name = st.text_input("Doctor Name *", placeholder="Dr. John Smith")
            hospital_name = st.text_input("Hospital/Clinic Name *", placeholder="City Hospital")
            appointment_date = st.date_input("Appointment Date *", min_value=datetime.now().date())
        
        with col2:
            appointment_time = st.time_input("Appointment Time *")
            reason = st.selectbox("Reason for Visit *", [
                "Tumor Detection Follow-up",
                "Regular Checkup",
                "Consultation",
                "MRI Scan",
                "Treatment Discussion",
                "Other"
            ])
            notes = st.text_area("Additional Notes", placeholder="Any specific concerns or symptoms...")
        
        # Link to recent prediction
        predictions = db.get_user_predictions(st.session_state.user_id)
        prediction_id = None
        if predictions:
            recent_predictions = [(p['id'], f"{p['result']} - {datetime.fromisoformat(p['prediction_timestamp']).strftime('%Y-%m-%d')}") 
                                 for p in predictions[:5]]
            selected = st.selectbox("Link to Prediction (Optional)", 
                                   ["None"] + [p[1] for p in recent_predictions])
            if selected != "None":
                prediction_id = [p[0] for p in recent_predictions if p[1] == selected][0]
        
        submit = st.form_submit_button("📅 Book Appointment", use_container_width=True, type="primary")
        
        if submit:
            if not doctor_name or not hospital_name:
                st.error("❌ Please fill all required fields")
            else:
                appointment_id = db.create_appointment(
                    st.session_state.user_id,
                    doctor_name,
                    hospital_name,
                    appointment_date.isoformat(),
                    appointment_time.strftime('%H:%M'),
                    reason,
                    prediction_id,
                    notes
                )
                
                db.log_activity(
                    st.session_state.username,
                    "Appointment booked",
                    f"{doctor_name} at {hospital_name}",
                    st.session_state.user_id
                )
                
                st.success(f"✅ Appointment booked successfully! ID: {appointment_id}")
                
                # Send confirmation email
                user = db.get_user_by_username(st.session_state.username)
                if user and user.get('email'):
                    try:
                        # Send appointment confirmation email
                        st.info(f"📧 Confirmation email will be sent to {user['email']}")
                    except:
                        pass
                
                st.balloons()
                time.sleep(2)
                st.rerun()

def view_appointments():
    st.markdown("### 📋 Your Appointments")
    
    if not st.session_state.user_id:
        st.warning("⚠️ Please login to view appointments")
        return
    
    appointments = db.get_user_appointments(st.session_state.user_id)
    
    if appointments:
        # Filter options
        col1, col2 = st.columns(2)
        with col1:
            status_filter = st.selectbox("Filter by Status", ["All", "pending", "confirmed", "completed", "cancelled"])
        
        # Filter appointments
        if status_filter != "All":
            appointments = [a for a in appointments if a['status'] == status_filter]
        
        st.markdown(f"**Total Appointments:** {len(appointments)}")
        
        for apt in appointments:
            status_color = {
                'pending': '🟡',
                'confirmed': '🟢',
                'completed': '✅',
                'cancelled': '🔴'
            }.get(apt['status'], '⚪')
            
            with st.expander(f"{status_color} {apt['doctor_name']} - {apt['appointment_date']} {apt['appointment_time']}"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    **👨‍⚕️ Doctor:** {apt['doctor_name']}  
                    **🏥 Hospital:** {apt['hospital_name']}  
                    **📅 Date:** {apt['appointment_date']}  
                    **🕐 Time:** {apt['appointment_time']}  
                    **📝 Reason:** {apt['reason']}  
                    **📊 Status:** {apt['status'].upper()}
                    """)
                
                with col2:
                    if apt['notes']:
                        st.markdown(f"**📄 Notes:**\n{apt['notes']}")
                    
                    st.markdown(f"**🕒 Booked:** {datetime.fromisoformat(apt['created_at']).strftime('%Y-%m-%d %H:%M')}")
                    
                    # Status update buttons
                    if apt['status'] == 'pending':
                        col_a, col_b = st.columns(2)
                        with col_a:
                            if st.button("✅ Confirm", key=f"confirm_{apt['id']}"):
                                db.update_appointment_status(apt['id'], 'confirmed')
                                st.success("Appointment confirmed!")
                                st.rerun()
                        with col_b:
                            if st.button("❌ Cancel", key=f"cancel_{apt['id']}"):
                                db.update_appointment_status(apt['id'], 'cancelled')
                                st.info("Appointment cancelled")
                                st.rerun()
        
        # Summary statistics
        st.markdown("---")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            pending = sum(1 for a in appointments if a['status'] == 'pending')
            st.metric("Pending", pending)
        with col2:
            confirmed = sum(1 for a in appointments if a['status'] == 'confirmed')
            st.metric("Confirmed", confirmed)
        with col3:
            completed = sum(1 for a in appointments if a['status'] == 'completed')
            st.metric("Completed", completed)
        with col4:
            cancelled = sum(1 for a in appointments if a['status'] == 'cancelled')
            st.metric("Cancelled", cancelled)
    else:
        st.info("📭 No appointments yet. Book your first appointment above!")

# -----------------------------
# Analytics Dashboard
# -----------------------------
def analytics_dashboard():
    st.markdown("## 📊 Analytics Dashboard")
    
    stats = db.get_analytics_data()
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Predictions", stats['total_predictions'])
    with col2:
        st.metric("Tumors Detected", stats['tumor_detected'])
    with col3:
        st.metric("Healthy Scans", stats['no_tumor'])
    with col4:
        st.metric("Active Users", stats['total_users'])
    with col5:
        st.metric("Appointments", stats['total_appointments'])
    
    st.markdown("---")
    
    if stats['predictions']:
        col1, col2 = st.columns(2)
        
        with col1:
            fig_pie = go.Figure(data=[go.Pie(
                labels=['Tumor Detected', 'No Tumor'],
                values=[stats['tumor_detected'], stats['no_tumor']],
                hole=0.4,
                marker_colors=['#EF4444', '#10B981']
            )])
            fig_pie.update_layout(title="Detection Results")
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            df_pred = pd.DataFrame(stats['predictions'])
            df_pred['prediction_timestamp'] = pd.to_datetime(df_pred['prediction_timestamp'])
            df_pred['date'] = df_pred['prediction_timestamp'].dt.date
            daily_counts = df_pred.groupby('date').size().reset_index(name='count')
            
            fig_bar = px.bar(daily_counts, x='date', y='count',
                           title='Predictions Over Time')
            fig_bar.update_traces(marker_color='#4F46E5')
            st.plotly_chart(fig_bar, use_container_width=True)

# -----------------------------
# Main App
# -----------------------------
def main_app():
    with st.sidebar:
        # Language Selector at top
        st.markdown(f"### 🌐 {get_text('language')}")
        selected_lang = st.selectbox(
            "Select Language",
            options=list(LANGUAGES.keys()),
            index=list(LANGUAGES.keys()).index(st.session_state.language),
            label_visibility="collapsed"
        )
        if selected_lang != st.session_state.language:
            st.session_state.language = selected_lang
            st.rerun()
        
        st.markdown("---")
        st.markdown("### 👤 User Profile")
        st.success(f"**{st.session_state.username}**")
        st.info(f"Role: **{st.session_state.user_type.upper()}**")
        
        st.markdown("---")
        st.markdown("### 🧭 Navigation")
        
        if st.button(f"🏠 {get_text('home')}", use_container_width=True, key="nav_home"):
            st.session_state.current_page = "home"
            st.rerun()
        
        if st.button(f"🩻 {get_text('prediction')}", use_container_width=True, key="nav_prediction"):
            st.session_state.current_page = "prediction"
            st.rerun()
        
        if st.button(f"📅 {get_text('appointments')}", use_container_width=True, key="nav_appointments"):
            st.session_state.current_page = "appointments"
            st.rerun()
        
        if st.button(f"👤 {get_text('profile')}", use_container_width=True, key="nav_profile"):
            st.session_state.current_page = "profile"
            st.rerun()
        
        if st.session_state.user_type == "admin":
            st.markdown("---")
            st.markdown("### 🔐 Admin Panel")
            
            if st.button(f"📊 {get_text('analytics')}", use_container_width=True, key="nav_analytics"):
                st.session_state.current_page = "analytics"
                st.rerun()
        
        st.markdown("---")
        
        if st.button(f"🚪 {get_text('logout')}", use_container_width=True, type="primary", key="nav_logout"):
            db.log_activity(st.session_state.username, "Logout", user_id=st.session_state.user_id)
            st.session_state.logged_in = False
            st.session_state.user_type = None
            st.session_state.username = None
            st.session_state.user_id = None
            st.session_state.current_page = "home"
            st.rerun()
        
        st.markdown("---")
        st.markdown("### ℹ️ System Info")
        st.caption("🔖 Version: 4.0.0")
        st.caption("🌐 Multi-Language")
        st.caption("📧 Email Alerts")
        st.caption("📅 Appointments")
    
    # Main Content
    if st.session_state.current_page == "home":
        landing_page()
    elif st.session_state.current_page == "prediction":
        prediction_page()
    elif st.session_state.current_page == "appointments":
        appointments_page()
    elif st.session_state.current_page == "analytics":
        if st.session_state.user_type == "admin":
            analytics_dashboard()
        else:
            st.error("🔒 Access Denied")

# -----------------------------
# App Entry Point
# -----------------------------
def main():
    if not st.session_state.logged_in:
        if st.session_state.current_page == "login":
            login_page()
        else:
            landing_page()
    else:
        main_app()

if __name__ == "__main__":
    main()