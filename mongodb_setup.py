from pymongo import MongoClient
import sys
import os
import time
import pandas as pd
import numpy as np
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

# Default CSV file path
CSV_FILE = "machine_data.csv"

def check_mongodb_connection(uri=None):
    """Check if MongoDB is available and create test database/collection"""
    # Use environment variable or default
    if uri is None:
        uri = os.environ.get("MONGODB_URI", "mongodb://localhost:27017/")
    
    try:
        print(f"Attempting to connect to MongoDB at {uri}...")
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        
        # Test the connection
        server_info = client.server_info()
        print(f"✅ Connected to MongoDB version {server_info.get('version')}")
        
        # Create and test database
        db = client["maintenance_db"]
        collection = db["machine_data"]
        
        # Insert test document
        test_id = collection.insert_one({"test": "connection", "timestamp": time.time()}).inserted_id
        print(f"✅ Successfully inserted test document with ID: {test_id}")
        
        # Clean up test document
        collection.delete_one({"_id": test_id})
        print("✅ Test document removed")
        
        # Print collection stats
        doc_count = collection.count_documents({})
        print(f"Current document count in machine_data collection: {doc_count}")
        
        return True
    except Exception as e:
        print(f"❌ MongoDB connection failed: {e}")
        return False

def setup_indexes():
    """Create indexes for better query performance"""
    try:
        # Use environment variable or default
        uri = os.environ.get("MONGODB_URI", "mongodb://localhost:27017/")
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        db = client["maintenance_db"]
        collection = db["machine_data"]
        
        # Create indexes
        print("Creating indexes for better performance...")
        collection.create_index("Type")
        collection.create_index("prediction")
        collection.create_index([("Rotational speed [rpm]", 1)])
        
        print("✅ Indexes created successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to create indexes: {e}")
        return False

def create_sample_csv():
    """Create a sample CSV file if it doesn't exist"""
    if not os.path.exists(CSV_FILE):
        print(f"CSV file {CSV_FILE} not found. Creating sample data...")
        
        # Generate 1000 random samples
        np.random.seed(42)  # For reproducibility
        data = {
            "Type": np.random.choice([0, 1, 2], size=1000),
            "Air temperature [K]": np.random.uniform(295, 304, size=1000),
            "Process temperature [K]": np.random.uniform(305, 313, size=1000),
            "Rotational speed [rpm]": np.random.uniform(1000, 2500, size=1000),
            "Torque [Nm]": np.random.uniform(3.5, 77, size=1000),
            "Tool wear [min]": np.random.uniform(0, 253, size=1000),
        }
        
        # Create more realistic data
        # Make failures more likely with high tool wear and torque
        prediction = []
        for i in range(1000):
            tool_wear = data["Tool wear [min]"][i]
            torque = data["Torque [Nm]"][i]
            
            # Higher chance of failure with higher tool wear and torque
            failure_prob = 0.05  # Base probability
            if tool_wear > 200:
                failure_prob += 0.3
            elif tool_wear > 150:
                failure_prob += 0.2
            elif tool_wear > 100:
                failure_prob += 0.1
                
            if torque > 70:
                failure_prob += 0.3
            elif torque > 60:
                failure_prob += 0.2
            elif torque > 50:
                failure_prob += 0.1
            
            prediction.append(1 if np.random.random() < failure_prob else 0)
        
        data["prediction"] = prediction
        
        # Create DataFrame and save to CSV
        df = pd.DataFrame(data)
        df.to_csv(CSV_FILE, index=False)
        
        print(f"✅ Created sample data CSV with 1000 records at {CSV_FILE}")
        return True
    else:
        print(f"✅ CSV file {CSV_FILE} already exists")
        return True

def load_csv_to_mongodb():
    """Load data from CSV file to MongoDB"""
    if not os.path.exists(CSV_FILE):
        create_sample_csv()
    
    try:
        # Use environment variable or default
        uri = os.environ.get("MONGODB_URI", "mongodb://localhost:27017/")
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        db = client["maintenance_db"]
        collection = db["machine_data"]
        
        # Clear existing data
        collection.delete_many({})
        
        # Load CSV data
        df = pd.read_csv(CSV_FILE)
        records = df.to_dict("records")
        
        # Insert all records
        if records:
            collection.insert_many(records)
            print(f"✅ Loaded {len(records)} records from CSV to MongoDB")
        else:
            print("⚠️ No records found in CSV file")
        
        return True
    except Exception as e:
        print(f"❌ Failed to load CSV data to MongoDB: {e}")
        return False

def main():
    # First ensure we have a CSV file
    create_sample_csv()
    
    # Check if MongoDB is installed and running
    if not check_mongodb_connection():
        print("\nTroubleshooting tips:")
        print("1. Make sure MongoDB is installed")
        print("2. Check if MongoDB service is running")
        print("3. Verify that MongoDB is listening on localhost:27017")
        print("\nAlternative options:")
        print("- Set MONGODB_URI environment variable to your MongoDB connection string")
        print("- The application will fallback to file-based storage if MongoDB is unavailable")
        print(f"- CSV data will still be available at {CSV_FILE}")
    else:
        # Setup indexes for better performance
        setup_indexes()
        
        # Load CSV data to MongoDB
        load_csv_to_mongodb()
        
        print("\n🎉 MongoDB is properly configured and data loaded from CSV!")
    
    print("\n🎉 Setup complete! CSV file created at", CSV_FILE)
    print("You can now run your FastAPI backend and Streamlit frontend.")

if __name__ == "__main__":
    main()