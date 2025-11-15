import os
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, JSON, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import json

DATABASE_URL = os.environ.get('DATABASE_URL')

engine = None
SessionLocal = None
Base = declarative_base()

if DATABASE_URL:
    try:
        engine = create_engine(DATABASE_URL, echo=False)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    except Exception as e:
        print(f"Warning: Failed to initialize database: {e}")
        engine = None
        SessionLocal = None

class User(Base):
    __tablename__ = 'users'
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    last_login = Column(DateTime)

class AnalysisSession(Base):
    __tablename__ = 'analysis_sessions'
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=True, index=True)
    session_name = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    selected_year = Column(Integer)
    tdi_weight_rep = Column(Float, default=0.5)
    tdi_weight_comp = Column(Float, default=0.5)
    
    selected_constituencies = Column(JSON)
    
    analysis_results = Column(JSON)
    
    notes = Column(Text)

class SavedConfiguration(Base):
    __tablename__ = 'saved_configurations'
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=True, index=True)
    config_name = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    tdi_weight_rep = Column(Float, default=0.5)
    tdi_weight_comp = Column(Float, default=0.5)
    
    default_year = Column(Integer)
    
    config_data = Column(JSON)

class ScenarioModel(Base):
    __tablename__ = 'scenario_models'
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=True, index=True)
    scenario_name = Column(String(255), nullable=False)
    base_year = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    description = Column(Text)
    
    modified_data = Column(JSON)
    
    tdi_results = Column(JSON)

def is_database_available():
    """Check if database is properly initialized and available."""
    return engine is not None and SessionLocal is not None

def init_db():
    """Initialize database tables."""
    if engine is not None:
        try:
            Base.metadata.create_all(bind=engine)
            return True
        except Exception as e:
            print(f"Warning: Failed to create database tables: {e}")
            return False
    else:
        print("Warning: Database not available. Skipping table initialization.")
        return False

def get_db():
    """Get database session."""
    if SessionLocal is None:
        raise RuntimeError("Database is not available. Please configure DATABASE_URL.")
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_db_session():
    """Get a database session for direct use."""
    if SessionLocal is None:
        raise RuntimeError("Database is not available. Please configure DATABASE_URL.")
    return SessionLocal()

def hash_password(password: str) -> str:
    """Hash a password using bcrypt."""
    try:
        import bcrypt
        password_bytes = password.encode('utf-8')
        salt = bcrypt.gensalt()
        hashed = bcrypt.hashpw(password_bytes, salt)
        return hashed.decode('utf-8')
    except ImportError:
        raise RuntimeError("bcrypt library is required for password hashing. Install it with: pip install bcrypt")

def verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against its hash."""
    try:
        import bcrypt
        password_bytes = password.encode('utf-8')
        hash_bytes = password_hash.encode('utf-8')
        return bcrypt.checkpw(password_bytes, hash_bytes)
    except ImportError:
        raise RuntimeError("bcrypt library is required for password verification. Install it with: pip install bcrypt")

def create_user(username: str, password: str) -> User:
    """Create a new user with hashed password."""
    db = get_db_session()
    try:
        existing_user = db.query(User).filter(User.username == username).first()
        if existing_user:
            raise ValueError(f"Username '{username}' already exists")
        
        user = User(
            username=username,
            password_hash=hash_password(password),
            created_at=datetime.utcnow()
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    finally:
        db.close()

def authenticate_user(username: str, password: str):
    """Authenticate a user and return user object if successful."""
    db = get_db_session()
    try:
        user = db.query(User).filter(User.username == username).first()
        if not user:
            return None
        
        if verify_password(password, user.password_hash):
            user.last_login = datetime.utcnow()
            db.commit()
            return user
        return None
    finally:
        db.close()
