"""
MongoDB utilities for logging predictions and retrieving history.
"""

from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from datetime import datetime, timezone
import hashlib


class MongoDBClient:
    """
    MongoDB client for logging and querying deepfake detection predictions.
    """
    
    def __init__(self, connection_string=None, database_name=None):
        """
        Initialize MongoDB client.
        
        Args:
            connection_string: MongoDB URI for the new project connection.
            database_name: Database name for this project connection.
        """
        if connection_string is None:
            raise ValueError("MongoDB connection string required. Set MONGODB_NEW_URI in .env.")
        if not database_name:
            raise ValueError("MongoDB database name required. Set MONGODB_DATABASE in .env.")
        
        try:
            self.client = MongoClient(connection_string, serverSelectionTimeoutMS=5000)
            # Verify connection
            self.client.admin.command('ping')
            self.db = self.client[database_name]
            self.predictions = self.db['predictions']
            print(f"[OK] Connected to MongoDB database: {database_name}")
        except ConnectionFailure as e:
            print(f"[FAIL] MongoDB connection failed: {e}")
            raise
    
    def log_prediction(self, filename, label, confidence, heatmap_path=None, file_hash=None):
        """
        Log a prediction to MongoDB.
        
        Args:
            filename: str, original filename or image hash
            label: str, 'REAL' or 'FAKE'
            confidence: float in [0, 1]
            heatmap_path: Optional path to saved Grad-CAM heatmap
        
        Returns:
            Inserted document ID
        """
        document = {
            'filename': filename,
            'file_hash': file_hash or hashlib.md5(filename.encode()).hexdigest(),
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'predicted_label': label,
            'confidence_score': float(confidence),
            'heatmap_path': heatmap_path,
        }
        
        result = self.predictions.insert_one(document)
        return result.inserted_id
    
    def get_prediction_history(self, limit=50, skip=0):
        """
        Retrieve recent predictions.
        
        Args:
            limit: Number of records to return
            skip: Number of records to skip (for pagination)
        
        Returns:
            List of prediction documents
        """
        docs = list(self.predictions.find({}, {'_id': 1, 'filename': 1, 'file_hash': 1,
                              'timestamp': 1, 'predicted_label': 1,
                              'confidence_score': 1, 'heatmap_path': 1})
                .sort('timestamp', -1).skip(skip).limit(limit))
        
        # Convert ObjectId to string for JSON serialization
        for doc in docs:
            doc['_id'] = str(doc['_id'])
        
        return docs
    
    def get_stats(self):
        """
        Get summary statistics from prediction history.
        
        Returns:
            Dictionary with count, real/fake breakdown, avg confidence
        """
        total = self.predictions.count_documents({})
        real_count = self.predictions.count_documents({'predicted_label': 'REAL'})
        fake_count = self.predictions.count_documents({'predicted_label': 'FAKE'})
        
        # Average confidence per class
        pipeline = [
            {'$group': {
                '_id': '$predicted_label',
                'avg_confidence': {'$avg': '$confidence_score'}
            }}
        ]
        
        confidence_by_class = {doc['_id']: doc['avg_confidence'] for doc in self.predictions.aggregate(pipeline)}
        
        return {
            'total_predictions': total,
            'real_count': real_count,
            'fake_count': fake_count,
            'avg_confidence_by_class': confidence_by_class,
        }
    
    def close(self):
        """Close MongoDB connection."""
        self.client.close()
        print("[OK] MongoDB connection closed")


def get_mongo_client(env_dict=None):
    """
    Factory function to get MongoDB client with connection string from .env.
    
    Args:
        env_dict: Optional dict with 'MONGODB_NEW_URI' and 'MONGODB_DATABASE' keys
    
    Returns:
        MongoDBClient instance
    """
    if env_dict is None:
        from dotenv import dotenv_values
        env_dict = dotenv_values('.env')
    
    mongodb_uri = env_dict.get('MONGODB_NEW_URI')
    database_name = env_dict.get('MONGODB_DATABASE')
    return MongoDBClient(mongodb_uri, database_name)
