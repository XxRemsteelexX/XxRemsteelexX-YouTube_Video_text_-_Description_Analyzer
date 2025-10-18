"""
database module

this module handles storing and retrieving transcript data with postgresql and pgvector
"""

import os
from typing import List, Dict, Optional
from datetime import datetime
import psycopg2
from psycopg2.extras import Json, execute_values
import numpy as np
from sentence_transformers import SentenceTransformer


class DatabaseService:
    """
    service class for handling database operations
    """
    
    def __init__(self, connection_string: Optional[str] = None):
        """
        initialize the database service
        
        args:
            connection_string: postgresql connection string
        """
        self.connection_string = connection_string or os.getenv("DATABASE_URL")
        if not self.connection_string:
            raise ValueError("no database connection string provided")
            
        # initialize sentence transformer for embeddings
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # create tables if they don't exist
        self.init_db()
        
    def get_connection(self):
        """
        get a database connection
        
        returns:
            psycopg2 connection object
        """
        return psycopg2.connect(self.connection_string)
        
    def init_db(self):
        """
        initialize database tables
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # create videos table
                cur.execute("""
                    create table if not exists videos (
                        id text primary key,
                        title text,
                        duration integer,
                        uploader text,
                        upload_date text,
                        description text,
                        thumbnail text,
                        view_count integer,
                        like_count integer,
                        dislike_count integer,
                        channel text,
                        created_at timestamp default current_timestamp
                    )
                """)
                
                # create segments table
                cur.execute("""
                    create table if not exists segments (
                        id serial primary key,
                        video_id text references videos(id),
                        start_time float,
                        end_time float,
                        text text,
                        embedding vector(384),
                        created_at timestamp default current_timestamp
                    )
                """)
                
                # create summaries table
                cur.execute("""
                    create table if not exists summaries (
                        id serial primary key,
                        video_id text references videos(id),
                        summary_short text,
                        summary_long text,
                        created_at timestamp default current_timestamp
                    )
                """)
                
                # create artifacts table
                cur.execute("""
                    create table if not exists artifacts (
                        id serial primary key,
                        video_id text references videos(id),
                        artifact_type text,
                        content jsonb,
                        created_at timestamp default current_timestamp
                    )
                """)
                
                conn.commit()
                
    def insert_video(self, video_info: Dict) -> bool:
        """
        insert video information into the database
        
        args:
            video_info: dictionary containing video information
            
        returns:
            bool: true if successful, false otherwise
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        insert into videos (
                            id, title, duration, uploader, upload_date, description,
                            thumbnail, view_count, like_count, dislike_count, channel
                        ) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        on conflict (id) do update set
                            title = excluded.title,
                            duration = excluded.duration,
                            uploader = excluded.uploader,
                            upload_date = excluded.upload_date,
                            description = excluded.description,
                            thumbnail = excluded.thumbnail,
                            view_count = excluded.view_count,
                            like_count = excluded.like_count,
                            dislike_count = excluded.dislike_count,
                            channel = excluded.channel
                    """, (
                        video_info.get('id'),
                        video_info.get('title'),
                        video_info.get('duration'),
                        video_info.get('uploader'),
                        video_info.get('upload_date'),
                        video_info.get('description'),
                        video_info.get('thumbnail'),
                        video_info.get('view_count'),
                        video_info.get('like_count'),
                        video_info.get('dislike_count'),
                        video_info.get('channel')
                    ))
                    conn.commit()
                    return True
        except Exception as e:
            print(f"error inserting video: {e}")
            return False
            
    def insert_segment(self, video_id: str, segment: Dict) -> bool:
        """
        insert a transcript segment into the database
        
        args:
            video_id: id of the video
            segment: dictionary containing segment information
            
        returns:
            bool: true if successful, false otherwise
        """
        try:
            # generate embedding for the segment text
            embedding = self.embedding_model.encode(segment["text"])
            
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        insert into segments (video_id, start_time, end_time, text, embedding)
                        values (%s, %s, %s, %s, %s)
                    """, (
                        video_id,
                        segment["start"],
                        segment["end"],
                        segment["text"],
                        embedding.tolist()  # convert numpy array to list
                    ))
                    conn.commit()
                    return True
        except Exception as e:
            print(f"error inserting segment: {e}")
            return False
            
    def insert_summary(self, video_id: str, summary: Dict) -> bool:
        """
        insert a summary into the database
        
        args:
            video_id: id of the video
            summary: dictionary containing summary information
            
        returns:
            bool: true if successful, false otherwise
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        insert into summaries (video_id, summary_short, summary_long)
                        values (%s, %s, %s)
                    """, (
                        video_id,
                        summary.get("summary_short"),
                        summary.get("summary_long")
                    ))
                    conn.commit()
                    return True
        except Exception as e:
            print(f"error inserting summary: {e}")
            return False
            
    def insert_artifact(self, video_id: str, artifact_type: str, content: Dict) -> bool:
        """
        insert an artifact into the database
        
        args:
            video_id: id of the video
            artifact_type: type of artifact
            content: dictionary containing artifact content
            
        returns:
            bool: true if successful, false otherwise
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        insert into artifacts (video_id, artifact_type, content)
                        values (%s, %s, %s)
                    """, (
                        video_id,
                        artifact_type,
                        Json(content)
                    ))
                    conn.commit()
                    return True
        except Exception as e:
            print(f"error inserting artifact: {e}")
            return False
            
    def search_segments(self, query: str, video_id: Optional[str] = None, limit: int = 10) -> List[Dict]:
        """
        search for segments using semantic search
        
        args:
            query: search query
            video_id: optional video id to filter results
            limit: maximum number of results to return
            
        returns:
            list of matching segments
        """
        try:
            # generate embedding for the query
            query_embedding = self.embedding_model.encode(query)
            
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    if video_id:
                        cur.execute("""
                            select video_id, start_time, end_time, text
                            from segments
                            where video_id = %s
                            order by embedding <=> %s
                            limit %s
                        """, (video_id, query_embedding.tolist(), limit))
                    else:
                        cur.execute("""
                            select video_id, start_time, end_time, text
                            from segments
                            order by embedding <=> %s
                            limit %s
                        """, (query_embedding.tolist(), limit))
                        
                    results = []
                    for row in cur.fetchall():
                        results.append({
                            "video_id": row[0],
                            "start_time": row[1],
                            "end_time": row[2],
                            "text": row[3]
                        })
                        
                    return results
        except Exception as e:
            print(f"error searching segments: {e}")
            return []


# convenience functions
def init_db(connection_string: Optional[str] = None):
    """
    convenience function to initialize the database
    
    args:
        connection_string: postgresql connection string
    """
    service = DatabaseService(connection_string)
    service.init_db()


def insert_video(video_info: Dict, connection_string: Optional[str] = None) -> bool:
    """
    convenience function to insert video information
    
    args:
        video_info: dictionary containing video information
        connection_string: postgresql connection string
        
    returns:
        bool: true if successful, false otherwise
    """
    service = DatabaseService(connection_string)
    return service.insert_video(video_info)


def insert_segment(video_id: str, segment: Dict, connection_string: Optional[str] = None) -> bool:
    """
    convenience function to insert a transcript segment
    
    args:
        video_id: id of the video
        segment: dictionary containing segment information
        connection_string: postgresql connection string
        
    returns:
        bool: true if successful, false otherwise
    """
    service = DatabaseService(connection_string)
    return service.insert_segment(video_id, segment)


def insert_summary(video_id: str, summary: Dict, connection_string: Optional[str] = None) -> bool:
    """
    convenience function to insert a summary
    
    args:
        video_id: id of the video
        summary: dictionary containing summary information
        connection_string: postgresql connection string
        
    returns:
        bool: true if successful, false otherwise
    """
    service = DatabaseService(connection_string)
    return service.insert_summary(video_id, summary)


def insert_artifact(video_id: str, artifact_type: str, content: Dict, connection_string: Optional[str] = None) -> bool:
    """
    convenience function to insert an artifact
    
    args:
        video_id: id of the video
        artifact_type: type of artifact
        content: dictionary containing artifact content
        connection_string: postgresql connection string
        
    returns:
        bool: true if successful, false otherwise
    """
    service = DatabaseService(connection_string)
    return service.insert_artifact(video_id, artifact_type, content)


def search_segments(query: str, video_id: Optional[str] = None, limit: int = 10, connection_string: Optional[str] = None) -> List[Dict]:
    """
    convenience function to search for segments
    
    args:
        query: search query
        video_id: optional video id to filter results
        limit: maximum number of results to return
        connection_string: postgresql connection string
        
    returns:
        list of matching segments
    """
    service = DatabaseService(connection_string)
    return service.search_segments(query, video_id, limit)