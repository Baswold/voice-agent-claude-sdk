"""Conversation state management with persistent storage."""

import sqlite3
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, asdict
from contextlib import contextmanager


@dataclass
class ConversationMessage:
    """A single message in a conversation."""
    role: str  # "user" or "assistant"
    content: str
    tool_calls: Optional[List[Dict[str, Any]]] = None
    latency_ms: Optional[float] = None
    timestamp: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "role": self.role,
            "content": self.content,
            "tool_calls": json.dumps(self.tool_calls) if self.tool_calls else None,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp.isoformat() if self.timestamp else datetime.now().isoformat()
        }


@dataclass
class ConversationSession:
    """A conversation session."""
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    summary: Optional[str] = None
    message_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "summary": self.summary,
            "message_count": self.message_count
        }


class StateManager:
    """
    Manages conversation state with SQLite persistence.

    Features:
    - Persistent conversation storage
    - Session management
    - Message history
    - Full-text search
    - Conversation summarization
    """

    def __init__(self, db_path: str = "data/conversations.db"):
        """
        Initialize state manager.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(exist_ok=True, parents=True)

        # Initialize database
        self._init_database()

        # Current session
        self.current_session_id: Optional[str] = None

    def _init_database(self):
        """Create database tables if they don't exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Sessions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at TIMESTAMP NOT NULL,
                    updated_at TIMESTAMP NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT,
                    message_count INTEGER DEFAULT 0
                )
            """)

            # Messages table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TIMESTAMP NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls TEXT,
                    latency_ms REAL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                )
            """)

            # Indexes for performance
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, timestamp DESC)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_search
                ON messages(content)
            """)

            conn.commit()

    @contextmanager
    def _get_connection(self):
        """Get database connection context manager."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Return rows as dictionaries
        try:
            yield conn
        finally:
            conn.close()

    def create_session(self, title: Optional[str] = None) -> str:
        """
        Create a new conversation session.

        Args:
            title: Session title (auto-generated if None)

        Returns:
            Session ID
        """
        session_id = str(uuid.uuid4())
        now = datetime.now()

        if title is None:
            title = f"Conversation {now.strftime('%Y-%m-%d %H:%M')}"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO sessions (id, created_at, updated_at, title)
                VALUES (?, ?, ?, ?)
            """, (session_id, now, now, title))
            conn.commit()

        self.current_session_id = session_id
        return session_id

    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        Get session by ID.

        Args:
            session_id: Session ID

        Returns:
            ConversationSession or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM sessions WHERE id = ?
            """, (session_id,))

            row = cursor.fetchone()
            if row:
                return ConversationSession(
                    id=row["id"],
                    title=row["title"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                    summary=row["summary"],
                    message_count=row["message_count"]
                )
            return None

    def list_sessions(self, limit: int = 20) -> List[ConversationSession]:
        """
        List recent sessions.

        Args:
            limit: Maximum number of sessions to return

        Returns:
            List of sessions, most recent first
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM sessions
                ORDER BY updated_at DESC
                LIMIT ?
            """, (limit,))

            sessions = []
            for row in cursor.fetchall():
                sessions.append(ConversationSession(
                    id=row["id"],
                    title=row["title"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                    summary=row["summary"],
                    message_count=row["message_count"]
                ))

            return sessions

    def save_message(
        self,
        session_id: str,
        message: ConversationMessage
    ):
        """
        Save a message to a session.

        Args:
            session_id: Session ID
            message: Message to save
        """
        now = datetime.now()

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Insert message
            cursor.execute("""
                INSERT INTO messages (
                    session_id, timestamp, role, content, tool_calls, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                message.timestamp or now,
                message.role,
                message.content,
                json.dumps(message.tool_calls) if message.tool_calls else None,
                message.latency_ms
            ))

            # Update session
            cursor.execute("""
                UPDATE sessions
                SET updated_at = ?,
                    message_count = message_count + 1
                WHERE id = ?
            """, (now, session_id))

            conn.commit()

    def get_session_messages(
        self,
        session_id: str,
        limit: Optional[int] = None,
        offset: int = 0
    ) -> List[ConversationMessage]:
        """
        Get messages from a session.

        Args:
            session_id: Session ID
            limit: Maximum number of messages (None for all)
            offset: Number of messages to skip

        Returns:
            List of messages, chronological order
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            query = """
                SELECT * FROM messages
                WHERE session_id = ?
                ORDER BY timestamp ASC
            """

            if limit:
                query += f" LIMIT {limit} OFFSET {offset}"

            cursor.execute(query, (session_id,))

            messages = []
            for row in cursor.fetchall():
                messages.append(ConversationMessage(
                    role=row["role"],
                    content=row["content"],
                    tool_calls=json.loads(row["tool_calls"]) if row["tool_calls"] else None,
                    latency_ms=row["latency_ms"],
                    timestamp=datetime.fromisoformat(row["timestamp"])
                ))

            return messages

    def search_conversations(
        self,
        query: str,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Search conversations by content.

        Args:
            query: Search query
            limit: Maximum results

        Returns:
            List of matching messages with session info
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("""
                SELECT
                    m.*,
                    s.title as session_title,
                    s.created_at as session_created
                FROM messages m
                JOIN sessions s ON m.session_id = s.id
                WHERE m.content LIKE ?
                ORDER BY m.timestamp DESC
                LIMIT ?
            """, (f"%{query}%", limit))

            results = []
            for row in cursor.fetchall():
                results.append({
                    "message": ConversationMessage(
                        role=row["role"],
                        content=row["content"],
                        tool_calls=json.loads(row["tool_calls"]) if row["tool_calls"] else None,
                        latency_ms=row["latency_ms"],
                        timestamp=datetime.fromisoformat(row["timestamp"])
                    ),
                    "session_id": row["session_id"],
                    "session_title": row["session_title"],
                    "session_created": datetime.fromisoformat(row["session_created"])
                })

            return results

    def update_session_summary(
        self,
        session_id: str,
        summary: str
    ):
        """
        Update session summary.

        Args:
            session_id: Session ID
            summary: Summary text
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE sessions
                SET summary = ?, updated_at = ?
                WHERE id = ?
            """, (summary, datetime.now(), session_id))
            conn.commit()

    def delete_session(self, session_id: str):
        """
        Delete a session and all its messages.

        Args:
            session_id: Session ID
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Delete messages first (foreign key constraint)
            cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

            # Delete session
            cursor.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

            conn.commit()

    def get_recent_context(
        self,
        session_id: str,
        max_messages: int = 10
    ) -> List[ConversationMessage]:
        """
        Get recent conversation context for the current session.

        Args:
            session_id: Session ID
            max_messages: Maximum number of recent messages

        Returns:
            Recent messages in chronological order
        """
        messages = self.get_session_messages(session_id, limit=max_messages)
        return messages[-max_messages:] if len(messages) > max_messages else messages

    def export_session(self, session_id: str) -> Dict[str, Any]:
        """
        Export session to dictionary.

        Args:
            session_id: Session ID

        Returns:
            Complete session data
        """
        session = self.get_session(session_id)
        if not session:
            return {}

        messages = self.get_session_messages(session_id)

        return {
            "session": session.to_dict(),
            "messages": [msg.to_dict() for msg in messages]
        }

    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.

        Returns:
            Dictionary of stats
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("SELECT COUNT(*) as count FROM sessions")
            session_count = cursor.fetchone()["count"]

            cursor.execute("SELECT COUNT(*) as count FROM messages")
            message_count = cursor.fetchone()["count"]

            cursor.execute("""
                SELECT AVG(message_count) as avg FROM sessions
            """)
            avg_messages = cursor.fetchone()["avg"] or 0

            return {
                "total_sessions": session_count,
                "total_messages": message_count,
                "avg_messages_per_session": avg_messages,
                "database_size_mb": self.db_path.stat().st_size / (1024 * 1024) if self.db_path.exists() else 0
            }
