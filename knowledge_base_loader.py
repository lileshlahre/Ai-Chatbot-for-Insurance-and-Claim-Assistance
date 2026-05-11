"""
Knowledge Base Loader for LIC RAG System

Loads pre-chunked policy documents from rag_knowledge_base.json
with hierarchical metadata (category, plan name, document info).
"""

import json
import os
from typing import List, Dict, Any


class KnowledgeBaseLoader:
    """Loads and processes structured knowledge base JSON"""
    
    def __init__(self, json_path: str = "rag_knowledge_base.json"):
        self.json_path = json_path
        self.data = None
        
    def load(self) -> List[Dict[str, Any]]:
        """
        Load knowledge base from JSON and extract chunks with metadata.
        
        Returns:
            List of chunks with enriched metadata:
            {
                "text": "chunk content",
                "category": "Endowment Plans",
                "policy_name": "LIC's Amritbaal",
                "file_name": "document.pdf",
                "file_hash": "hash",
                "chunk_id": 1,
                "summary": "document summary"
            }
        """
        if not os.path.exists(self.json_path):
            raise FileNotFoundError(f"Knowledge base not found: {self.json_path}")
        
        print(f"📚 Loading knowledge base from {self.json_path}...")
        
        with open(self.json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        chunks = self._extract_chunks_with_metadata()
        
        print(f"✅ Loaded {len(chunks)} chunks from knowledge base")
        return chunks
    
    def _extract_chunks_with_metadata(self) -> List[Dict[str, Any]]:
        """Extract all chunks with hierarchical metadata"""
        chunks = []
        
        for category in self.data.get("categories", []):
            category_name = category.get("category_name", "Unknown")
            
            for plan in category.get("plans", []):
                policy_name = plan.get("plan_name", "Unknown")
                
                for document in plan.get("documents", []):
                    file_name = document.get("file_name", "")
                    file_hash = document.get("file_hash", "")
                    summary = document.get("summary", "")
                    
                    for chunk in document.get("chunks", []):
                        chunk_data = {
                            "text": chunk.get("text", ""),
                            "category": category_name,
                            "policy_name": policy_name,
                            "file_name": file_name,
                            "file_hash": file_hash,
                            "chunk_id": chunk.get("chunk_id", 0),
                            "summary": summary[:500]  # Truncate long summaries
                        }
                        chunks.append(chunk_data)
        
        return chunks
    
    def get_all_policy_names(self) -> List[str]:
        """Extract all unique policy names from knowledge base"""
        if not self.data:
            self.load()
        
        policy_names = set()
        for category in self.data.get("categories", []):
            for plan in category.get("plans", []):
                policy_name = plan.get("plan_name", "")
                if policy_name:
                    policy_names.add(policy_name)
        
        return sorted(list(policy_names))
    
    def get_categories(self) -> List[str]:
        """Extract all unique categories"""
        if not self.data:
            self.load()
        
        return [cat.get("category_name", "") for cat in self.data.get("categories", [])]
    
    def save_to_index(self, output_path: str = "index.json"):
        """
        Save loaded chunks to index.json format for backward compatibility.
        Enriches existing index format with metadata fields.
        """
        chunks = self.load()
        
        # Convert to index format
        index_data = []
        for chunk in chunks:
            index_entry = {
                "text": chunk["text"],
                "original_file": chunk["file_name"],
                "file_hash": chunk["file_hash"],
                "chunk_id": chunk["chunk_id"],
                # NEW: Metadata for adaptive routing
                "metadata": {
                    "category": chunk["category"],
                    "policy_name": chunk["policy_name"],
                    "summary": chunk["summary"]
                }
            }
            index_data.append(index_entry)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved {len(index_data)} chunks to {output_path}")
        return output_path


def main():
    """CLI tool to convert knowledge base to index format"""
    loader = KnowledgeBaseLoader()
    
    # Load and display statistics
    chunks = loader.load()
    policy_names = loader.get_all_policy_names()
    categories = loader.get_categories()
    
    print(f"\n📊 Knowledge Base Statistics:")
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Categories: {len(categories)}")
    print(f"  Policy names: {len(policy_names)}")
    
    print(f"\n📋 Categories:")
    for cat in categories:
        print(f"  - {cat}")
    
    print(f"\n🏷️ Policy Names (first 10):")
    for name in policy_names[:10]:
        print(f"  - {name}")
    
    # Save to index
    loader.save_to_index()
    
    print(f"\n✅ Knowledge base successfully loaded and converted!")


if __name__ == "__main__":
    main()
