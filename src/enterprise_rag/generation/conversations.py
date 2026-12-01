"""Server-side conversation memory.

Why server-side instead of letting the browser send the history back each time?
  - Integrity: a client could forge "assistant" turns to steer the rewriter
    (a prompt-injection vector). Here only the server writes assistant turns.
  - Ownership: a conversation is bound to the user who created it. Another user
    (or a guessed id) gets "not found", never someone else's chat.
  - Bounded: old turns are trimmed and idle conversations expire.

The in-memory store is per-process. RedisConversationStore has the same interface so
several API replicas share conversations (set RAG_REDIS_URL).
"""

import json
import threading
import time
import uuid
from dataclasses import dataclass, field

from .rewrite import Turn


class ConversationNotFound(KeyError):
    pass


@dataclass
class Conversation:
    id: str
    owner: str
    turns: list[Turn] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


class InMemoryConversationStore:
    def __init__(self, max_turns: int = 20, ttl_s: float = 3600.0, clock=time.time):
        self.max_turns = max_turns
        self.ttl_s = ttl_s
        self.clock = clock
        self._data: dict[str, Conversation] = {}
        self._lock = threading.Lock()

    def create(self, owner: str) -> Conversation:
        conv = Conversation(id=uuid.uuid4().hex, owner=owner, updated_at=self.clock())
        with self._lock:
            self._evict_expired()
            self._data[conv.id] = conv
        return conv

    def get(self, conv_id: str, owner: str) -> Conversation:
        with self._lock:
            self._evict_expired()
            conv = self._data.get(conv_id)
            if conv is None or conv.owner != owner:   # same error either way: don't reveal existence
                raise ConversationNotFound(conv_id)
            return conv

    def history(self, conv_id: str, owner: str) -> list[Turn]:
        return list(self.get(conv_id, owner).turns)

    def append(self, conv_id: str, owner: str, user_text: str, assistant_text: str) -> None:
        with self._lock:
            conv = self._data.get(conv_id)
            if conv is None or conv.owner != owner:
                raise ConversationNotFound(conv_id)
            conv.turns += [Turn("user", user_text), Turn("assistant", assistant_text)]
            conv.turns = conv.turns[-self.max_turns:]
            conv.updated_at = self.clock()

    def delete(self, conv_id: str, owner: str) -> None:
        with self._lock:
            conv = self._data.get(conv_id)
            if conv is None or conv.owner != owner:
                raise ConversationNotFound(conv_id)
            del self._data[conv_id]

    def _evict_expired(self) -> None:
        now = self.clock()
        for cid in [c.id for c in self._data.values() if now - c.updated_at > self.ttl_s]:
            del self._data[cid]


class RedisConversationStore:
    """Same contract as InMemoryConversationStore, shared across replicas.

    Keys: conv:{id}:owner (string) and conv:{id}:turns (list of JSON turns). Both carry the
    idle TTL, refreshed on every append, so Redis does the expiry. The append is one MULTI
    transaction: push both turns, trim to max_turns, refresh TTLs.
    """

    def __init__(self, redis, max_turns: int = 20, ttl_s: float = 3600.0):
        self.r, self.max_turns, self.ttl = redis, max_turns, max(1, int(ttl_s))

    @staticmethod
    def _keys(conv_id: str) -> tuple[str, str]:
        return f"conv:{conv_id}:owner", f"conv:{conv_id}:turns"

    def _check_owner(self, conv_id: str, owner: str) -> None:
        stored = self.r.get(self._keys(conv_id)[0])
        if stored is None or stored.decode() != owner:   # same error either way
            raise ConversationNotFound(conv_id)

    def create(self, owner: str) -> Conversation:
        conv = Conversation(id=uuid.uuid4().hex, owner=owner)
        self.r.set(self._keys(conv.id)[0], owner, ex=self.ttl)
        return conv

    def get(self, conv_id: str, owner: str) -> Conversation:
        return Conversation(conv_id, owner, self.history(conv_id, owner))

    def history(self, conv_id: str, owner: str) -> list[Turn]:
        self._check_owner(conv_id, owner)
        return [Turn(**json.loads(t)) for t in self.r.lrange(self._keys(conv_id)[1], 0, -1)]

    def append(self, conv_id: str, owner: str, user_text: str, assistant_text: str) -> None:
        self._check_owner(conv_id, owner)
        owner_key, turns_key = self._keys(conv_id)
        pipe = self.r.pipeline(transaction=True)
        pipe.rpush(turns_key, json.dumps({"role": "user", "content": user_text}),
                   json.dumps({"role": "assistant", "content": assistant_text}))
        pipe.ltrim(turns_key, -self.max_turns, -1)
        pipe.expire(turns_key, self.ttl)
        pipe.expire(owner_key, self.ttl)
        pipe.execute()

    def delete(self, conv_id: str, owner: str) -> None:
        self._check_owner(conv_id, owner)
        self.r.delete(*self._keys(conv_id))
