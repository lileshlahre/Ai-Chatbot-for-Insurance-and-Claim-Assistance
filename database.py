import sqlite3
import bcrypt
from datetime import datetime, timedelta
import os

DATABASE_PATH = "lic_chatbot.db"

def get_db_connection():
    """Get a database connection"""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database with all required tables"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL,
            email TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create policies table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS policies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            policy_number TEXT UNIQUE NOT NULL,
            policy_type TEXT NOT NULL,
            policy_name TEXT NOT NULL,
            premium_amount REAL,
            start_date DATE,
            end_date DATE,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')
    
    # Create claims table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS claims (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            claim_reference_id TEXT UNIQUE NOT NULL,
            user_id INTEGER NOT NULL,
            policy_id INTEGER NOT NULL,
            incident_date DATE NOT NULL,
            incident_time TIME NOT NULL,
            incident_type TEXT NOT NULL,
            description TEXT,
            status TEXT DEFAULT 'PENDING',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id),
            FOREIGN KEY (policy_id) REFERENCES policies(id)
        )
    ''')
    
    # Create claim_attachments table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS claim_attachments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            claim_id INTEGER NOT NULL,
            file_type TEXT NOT NULL,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (claim_id) REFERENCES claims(id)
        )
    ''')
    
    # Create conversation_memory table for long-term context
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS conversation_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            summary TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')
    
    # Index for faster session lookups
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_memory_session 
        ON conversation_memory(session_id, created_at DESC)
    ''')
    
    # Index for user history
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_memory_user 
        ON conversation_memory(user_id, created_at DESC)
    ''')
    
    conn.commit()
    conn.close()
    print("✅ Database tables created successfully")

def insert_dummy_data():
    """Insert dummy users and policies for testing"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Check if data already exists
    cursor.execute("SELECT COUNT(*) FROM users")
    if cursor.fetchone()[0] > 0:
        print("⚠️  Dummy data already exists. Skipping insertion.")
        conn.close()
        return
    
    # Hash password for all users
    password = "password123"
    password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
    
    # Insert users
    users_data = [
        ("john.doe", password_hash, "John Doe", "john.doe@email.com"),
        ("jane.smith", password_hash, "Jane Smith", "jane.smith@email.com"),
        ("raj.kumar", password_hash, "Raj Kumar", "raj.kumar@email.com"),
        ("priya.sharma", password_hash, "Priya Sharma", "priya.sharma@email.com")
    ]
    
    cursor.executemany('''
        INSERT INTO users (username, password_hash, full_name, email)
        VALUES (?, ?, ?, ?)
    ''', users_data)
    
    # Insert policies
    start_date = datetime.now() - timedelta(days=365)
    end_date = datetime.now() + timedelta(days=365*10)
    
    policies_data = [
        # John Doe - 2 policies
        (1, "POL-JA-2023-001", "Endowment", "New Jeevan Anand", 50000, start_date, end_date),
        (1, "POL-TI-2023-002", "Term Insurance", "Jeevan Amar", 25000, start_date, end_date),
        
        # Jane Smith - 1 policy
        (2, "POL-JU-2024-003", "Pension", "Jeevan Umang", 75000, start_date, end_date),
        
        # Raj Kumar - 2 policies
        (3, "POL-NE-2022-004", "Endowment", "New Endowment Plan", 40000, start_date, end_date),
        (3, "POL-MB-2023-005", "Money Back", "Jeevan Shiromani", 60000, start_date, end_date),
        
        # Priya Sharma - 1 policy
        (4, "POL-JL-2024-006", "Endowment", "Jeevan Labh", 55000, start_date, end_date)
    ]
    
    cursor.executemany('''
        INSERT INTO policies (user_id, policy_number, policy_type, policy_name, premium_amount, start_date, end_date)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', policies_data)
    
    conn.commit()
    conn.close()
    print("✅ Dummy data inserted successfully")
    print("\n📋 Test Credentials:")
    print("   Username: john.doe | Password: password123 | Policies: 2")
    print("   Username: jane.smith | Password: password123 | Policies: 1")
    print("   Username: raj.kumar | Password: password123 | Policies: 2")
    print("   Username: priya.sharma | Password: password123 | Policies: 1")

# === CRUD Operations ===

def authenticate_user(username, password):
    """Authenticate a user and return user data if successful"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    conn.close()
    
    if user and bcrypt.checkpw(password.encode('utf-8'), user['password_hash'].encode('utf-8')):
        return {
            "id": user['id'],
            "username": user['username'],
            "full_name": user['full_name'],
            "email": user['email']
        }
    return None

def get_user_policies(user_id):
    """Get all policies for a user"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id, policy_number, policy_type, policy_name, premium_amount, start_date, end_date
        FROM policies WHERE user_id = ?
    ''', (user_id,))
    
    policies = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return policies

def create_claim(user_id, policy_id, incident_date, incident_time, incident_type, description):
    """Create a new claim and return the claim reference ID"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Generate claim reference ID: CLM-YYYYMMDD-XXXX
    timestamp = datetime.now().strftime("%Y%m%d")
    cursor.execute("SELECT COUNT(*) FROM claims WHERE claim_reference_id LIKE ?", (f"CLM-{timestamp}-%",))
    count = cursor.fetchone()[0]
    claim_ref_id = f"CLM-{timestamp}-{count+1:04d}"
    
    cursor.execute('''
        INSERT INTO claims (claim_reference_id, user_id, policy_id, incident_date, incident_time, incident_type, description, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING')
    ''', (claim_ref_id, user_id, policy_id, incident_date, incident_time, incident_type, description))
    
    claim_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return claim_ref_id, claim_id

def add_claim_attachment(claim_id, file_type, file_name, file_path):
    """Add an attachment to a claim"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO claim_attachments (claim_id, file_type, file_name, file_path)
        VALUES (?, ?, ?, ?)
    ''', (claim_id, file_type, file_name, file_path))
    
    conn.commit()
    conn.close()

def get_user_claims(user_id):
    """Get all claims for a user with policy details"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT c.id, c.claim_reference_id, c.incident_date, c.incident_time, 
               c.incident_type, c.description, c.status, c.created_at,
               p.policy_number, p.policy_name
        FROM claims c
        JOIN policies p ON c.policy_id = p.id
        WHERE c.user_id = ?
        ORDER BY c.created_at DESC
    ''', (user_id,))
    
    claims = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return claims

def get_claim_attachments(claim_id):
    """Get all attachments for a claim"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id, file_type, file_name, file_path, uploaded_at
        FROM claim_attachments
        WHERE claim_id = ?
    ''', (claim_id,))
    
    attachments = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return attachments

# === Conversation Memory Operations ===

def save_conversation_message(session_id, role, content, user_id=None, summary=None):
    """Save a conversation message to persistent storage"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO conversation_memory (user_id, session_id, role, content, summary)
        VALUES (?, ?, ?, ?, ?)
    ''', (user_id, session_id, role, content, summary))
    
    conn.commit()
    conn.close()

def get_session_history(session_id, limit=20):
    """Get conversation history for a session"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT role, content, created_at
        FROM conversation_memory
        WHERE session_id = ?
        ORDER BY created_at DESC
        LIMIT ?
    ''', (session_id, limit))
    
    # Reverse to get chronological order
    messages = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return list(reversed(messages))

def get_user_context_summary(user_id, limit=5):
    """Get recent conversation summaries for a user (cross-session context)"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT DISTINCT session_id, 
               GROUP_CONCAT(content, ' ') as conversation_text,
               MAX(created_at) as last_active
        FROM conversation_memory
        WHERE user_id = ? AND role = 'user'
        GROUP BY session_id
        ORDER BY last_active DESC
        LIMIT ?
    ''', (user_id, limit))
    
    sessions = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return sessions

def clear_session_memory(session_id):
    """Clear all messages for a session"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('DELETE FROM conversation_memory WHERE session_id = ?', (session_id,))
    
    conn.commit()
    conn.close()

def get_previous_context_for_user(user_id, current_session_id, limit=3):
    """Get key topics from previous sessions for context recall"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Get distinct topics from previous sessions (not current)
    cursor.execute('''
        SELECT content
        FROM conversation_memory
        WHERE user_id = ? AND session_id != ? AND role = 'user'
        ORDER BY created_at DESC
        LIMIT ?
    ''', (user_id, current_session_id, limit))
    
    topics = [row['content'] for row in cursor.fetchall()]
    conn.close()
    return topics

if __name__ == "__main__":
    # Initialize database when run directly
    print("🔧 Initializing database...")
    init_db()
    insert_dummy_data()
    print("\n✅ Database setup complete!")
