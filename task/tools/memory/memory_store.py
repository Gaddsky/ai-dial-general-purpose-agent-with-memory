import os
os.environ['OMP_NUM_THREADS'] = '1'

import json
from datetime import datetime, UTC, timedelta
import numpy as np
import faiss
from aidial_client import AsyncDial
from sentence_transformers import SentenceTransformer

from task.tools.memory._models import Memory, MemoryData, MemoryCollection


class LongTermMemoryStore:
    """
    Manages long-term memory storage for users.

    Storage format: Single JSON file per user in DIAL bucket
    - File: {user_id}/long-memories.json
    - Caching: In-memory cache with conversation_id as key
    - Deduplication: O(n log n) using FAISS batch search
    """

    DEDUP_INTERVAL_HOURS = 24

    def __init__(self, endpoint: str):
        self._endpoint = endpoint
        self._model = SentenceTransformer(model_name_or_path="all-MiniLM-L6-v2")
        self._cache: dict[str, MemoryCollection] = {}
        faiss.omp_set_num_threads(1)

    async def _get_memory_file_path(self, dial_client: AsyncDial) -> str:
        """Get the path to the memory file in DIAL bucket."""
        app_home_path = await dial_client.my_appdata_home()
        return f"files/{app_home_path.as_posix()}/__long-memories/data.json"

    async def _load_memories(self, api_key: str) -> MemoryCollection:
        client = AsyncDial(api_key=api_key, api_version="2025-01-01-preview", base_url=self._endpoint)
        memory_file_path = await self._get_memory_file_path(client)
        cache = self._cache.get(memory_file_path)
        if cache:
            return cache
        try:
            file = await client.files.download(memory_file_path)
            content = file.get_content().decode("utf-8")
            data = json.loads(content)
            memory_collection = MemoryCollection.model_validate(data)
        except Exception:
            memory_collection = MemoryCollection()
        self._cache[memory_file_path] = memory_collection
        return memory_collection

    async def _save_memories(self, api_key: str, memories: MemoryCollection):
        """Save memories to DIAL bucket and update cache."""
        client = AsyncDial(api_key=api_key, api_version="2025-01-01-preview", base_url=self._endpoint)
        memory_file_path = await self._get_memory_file_path(client)
        memories.updated_at = datetime.now(UTC)
        memories_json = memories.model_dump_json()
        memories_bytes = memories_json.encode('utf-8')
        await client.files.upload(url=memory_file_path, file=memories_bytes)
        self._cache[memory_file_path] = memories

    async def add_memory(self, api_key: str, content: str, importance: float, category: str, topics: list[str]) -> str:
        """Add a new memory to storage."""
        memory_collection = await self._load_memories(api_key)
        embedding = self._model.encode([content])[0].tolist()
        memory = Memory(
            data=MemoryData(
                id=int(datetime.now(UTC).timestamp()),
                content=content,
                importance=importance,
                category=category,
                topics=topics
            ),
            embedding=embedding
        )
        memory_collection.memories.append(memory)
        await self._save_memories(api_key, memory_collection)
        return f"Content has benn successfully stored: {content}"

    async def search_memories(self, api_key: str, query: str, top_k: int = 5) -> list[MemoryData]:
        """
        Search memories using semantic similarity.

        Returns:
            List of MemoryData objects (without embeddings)
        """
        collection = await self._load_memories(api_key)
        if not collection.memories:
            return []
        if self._needs_deduplication(collection):
            collection = await self._deduplicate_and_save(api_key, collection)

        embeddings = np.array([m.embedding for m in collection.memories]).astype('float32')
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized_embeddings = embeddings / norms
        index = faiss.IndexFlatIP(normalized_embeddings.shape[1])
        index.add(normalized_embeddings)
        query_embedding = self._model.encode([query]).astype('float32')
        query_norm = np.linalg.norm(query_embedding, keepdims=True)
        normalized_query = query_embedding / query_norm
        k = min(top_k, len(collection.memories))
        similarities, indices = index.search(normalized_query, k)
        results = [collection.memories[i].data for i in indices[0]]
        return results

    def _needs_deduplication(self, collection: MemoryCollection) -> bool:
        """Check if deduplication is needed (>24 hours since last deduplication)."""
        try:
            if collection.last_deduplicated_at is None:
                return True
            time_since_dedup = datetime.now(UTC) - collection.last_deduplicated_at
            return time_since_dedup > timedelta(hours=self.DEDUP_INTERVAL_HOURS)
        except Exception as e:
            return False

    async def _deduplicate_and_save(self, api_key: str, collection: MemoryCollection) -> MemoryCollection:
        """
        Deduplicate memories synchronously and save the result.
        Returns the updated collection.
        """
        try:
            original_count = len(collection.memories)
            if original_count < 2:
                return collection
            deduplicated_memories = self._deduplicate_fast(collection.memories)
            collection.memories = deduplicated_memories
            collection.last_deduplicated_at = datetime.now(UTC)
            await self._save_memories(api_key, collection)
            removed_count = original_count - len(deduplicated_memories)
            print(f"Deduplication complete: {original_count} -> {len(deduplicated_memories)} (removed {removed_count})")
            return collection
        except Exception as e:
            print(f"Error during deduplication: {e}")
            return collection

    def _deduplicate_fast(self, memories: list[Memory]) -> list[Memory]:
        """
        Fast deduplication using FAISS batch search with cosine similarity.

        Strategy:
        - Find k nearest neighbors for each memory using cosine similarity
        - Mark duplicates based on similarity threshold (cosine similarity > 0.75)
        - Keep memory with higher importance
        """
        if len(memories) < 2:
            return memories
        embeddings = np.array([m.embedding for m in memories]).astype('float32')
        n = len(embeddings)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized_embeddings = embeddings / norms
        index = faiss.IndexFlatIP(normalized_embeddings.shape[1])
        index.add(normalized_embeddings)
        k = min(10, n)
        similarities, indices = index.search(normalized_embeddings, k)
        duplicates_to_remove = set()
        for i in range(n):
            if i in duplicates_to_remove:
                continue
            for j in range(1, k):
                neighbor_idx = indices[i][j]
                if neighbor_idx in duplicates_to_remove:
                    continue
                if similarities[i][j] > 0.75:
                    if memories[i].data.importance >= memories[
                        neighbor_idx].data.importance:
                        duplicates_to_remove.add(neighbor_idx)
                    else:
                        duplicates_to_remove.add(i)
                        break
        deduplicated = [m for i, m in enumerate(memories) if i not in duplicates_to_remove]
        return deduplicated

    async def delete_all_memories(self, api_key: str, ) -> str:
        """
        Delete all memories for the user.

        Removes the memory file from DIAL bucket and clears the cache
        for the current conversation.
        """
        try:
            dial_client = AsyncDial(base_url=self._endpoint, api_key=api_key)
            file_path = await self._get_memory_file_path(dial_client)
            try:
                await dial_client.files.delete(file_path)
            except Exception as e:
                print(f"Memory file not found or already deleted: {e}")
            if file_path in self._cache:
                del self._cache[file_path]
            return "Successfully deleted all long-term memories."
        except Exception as e:
            error_msg = f"Error deleting memories: {e}"
            return error_msg
