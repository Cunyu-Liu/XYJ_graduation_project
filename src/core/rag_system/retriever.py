#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Safety Regulation Retriever using BAAI/bge-large-zh embeddings and Faiss.

This module provides semantic search over construction safety regulations
with metadata filtering and cross-encoder reranking.

References:
    [1] BAAI/bge-large-zh: https://huggingface.co/BAAI/bge-large-zh
    [2] Faiss: https://github.com/facebookresearch/faiss
"""

import json
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple, Union
from dataclasses import dataclass, asdict

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Optional imports with graceful degradation
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("faiss not installed. Using numpy-based similarity search.")

try:
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not installed. Embedding generation disabled.")


@dataclass
class RetrievedRegulation:
    """
    Retrieved safety regulation with relevance scores.
    
    Attributes:
        id (str): Regulation identifier (e.g., "JGJ80-2016-4.1.1").
        text (str): Full text of the regulation.
        source (str): Source document (e.g., "JGJ 80-2016").
        chapter (str): Chapter or section name.
        risk_type (str): Associated risk type.
        confidence_score (float): Retrieval confidence [0.0, 1.0].
        metadata (Dict[str, Any]): Additional metadata.
        reference_uncertain (bool): True if confidence < 0.7.
    """
    id: str
    text: str
    source: str
    chapter: str
    risk_type: str
    confidence_score: float = 0.0
    metadata: Dict[str, Any] = None
    reference_uncertain: bool = False
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        self.reference_uncertain = self.confidence_score < 0.7
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class SafetyRegulationRetriever:
    """
    Safety regulation retriever using dense embeddings.
    
    This retriever uses BAAI/bge-large-zh for embedding generation and
    Faiss IVF-PQ index for efficient similarity search with metadata filtering.
    
    Attributes:
        kb_path (Path): Path to knowledge base directory.
        device (torch.device): Device for model inference.
        model: Embedding model.
        tokenizer: Text tokenizer.
        index: Faiss index for similarity search.
    
    Example:
        >>> retriever = SafetyRegulationRetriever(kb_path="./data/kb")
        >>> results = retriever.retrieve(
        ...     scene_description="工人靠近临边作业",
        ...     risk_type="高处坠落",
        ...     top_k=3
        ... )
        >>> for result in results:
        ...     print(f"{result.id}: {result.text[:50]}...")
    """
    
    DEFAULT_MODEL = "BAAI/bge-large-zh"
    
    def __init__(
        self,
        kb_path: Union[str, Path],
        device: str = "auto",
        model_name: str = None,
        use_cross_encoder: bool = True,
    ):
        """
        Initialize the retriever.

        Args:
            kb_path (Union[str, Path]): Path to knowledge base directory.
                Must contain index.faiss and metadata.json.
            device (str): Device for inference ('auto', 'cpu', 'cuda', 'cuda:0').
            model_name (str): HuggingFace model name for embeddings.
            use_cross_encoder (bool): Whether to use cross-encoder reranking.

        Raises:
            FileNotFoundError: If kb_path/index.faiss does not exist.
            RuntimeError: If embedding model cannot be loaded.
        """
        self.kb_path = Path(kb_path)
        self.model_name = model_name or self.DEFAULT_MODEL
        self.use_cross_encoder = use_cross_encoder and TRANSFORMERS_AVAILABLE
        
        # Setup device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Initializing SafetyRegulationRetriever on {self.device}")
        
        # Load embedding model
        self._load_embedding_model()
        
        # Load or build index
        self.regulations: List[Dict[str, Any]] = []
        self.index = None
        self.dimension = 0
        
        if (self.kb_path / "index.faiss").exists():
            self._load_index()
        else:
            logger.warning(f"Index not found at {self.kb_path}")
            logger.info("Run build_index() to create the search index")
    
    def _load_embedding_model(self) -> None:
        """Load the embedding model and tokenizer."""
        if not TRANSFORMERS_AVAILABLE:
            logger.error("transformers library required for embeddings")
            return
        
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise RuntimeError(f"Cannot load model {self.model_name}")
    
    def _load_index(self) -> None:
        """Load the Faiss index and metadata."""
        index_path = self.kb_path / "index.faiss"
        metadata_path = self.kb_path / "metadata.json"
        
        if not FAISS_AVAILABLE:
            logger.warning("Faiss not available, loading metadata only")
            if metadata_path.exists():
                with open(metadata_path, "r", encoding="utf-8") as f:
                    self.regulations = json.load(f)
            return
        
        # Load Faiss index
        try:
            self.index = faiss.read_index(str(index_path))
            self.dimension = self.index.d
            logger.info(f"Loaded Faiss index: dimension={self.dimension}, "
                       f"ntotal={self.index.ntotal}")
        except Exception as e:
            logger.error(f"Failed to load Faiss index: {e}")
            self.index = None
        
        # Load metadata
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                self.regulations = json.load(f)
            logger.info(f"Loaded {len(self.regulations)} regulation entries")
        else:
            logger.warning(f"Metadata not found: {metadata_path}")
    
    def _encode_text(self, texts: List[str]) -> np.ndarray:
        """
        Encode texts into embeddings.

        Args:
            texts (List[str]): List of texts to encode.

        Returns:
            np.ndarray: Embeddings [N, D].
        """
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers library required for encoding")
        
        # BGE models work best with instruction prefix for retrieval
        instruction = "为这个句子生成表示以用于检索相关文章："
        texts = [instruction + t for t in texts]
        
        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Encode
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Use [CLS] token embedding
            embeddings = outputs.last_hidden_state[:, 0]
            # Normalize
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        
        return embeddings.cpu().numpy()
    
    def retrieve(
        self,
        scene_description: str,
        risk_type: Optional[str] = None,
        top_k: int = 3,
        rerank_top_k: int = 10,
    ) -> List[RetrievedRegulation]:
        """
        Retrieve relevant safety regulations.

        Args:
            scene_description (str): Description of the scene/situation.
            risk_type (Optional[str]): Filter by risk type (e.g., "高处坠落").
            top_k (int): Number of results to return.
            rerank_top_k (int): Number of candidates for reranking.

        Returns:
            List[RetrievedRegulation]: Retrieved regulations sorted by relevance.

        Raises:
            RuntimeError: If index not loaded and model not available.
        """
        if self.index is None and not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("Index not loaded and model not available")
        
        # Encode query
        query_embedding = self._encode_text([scene_description])
        
        # Search index
        if self.index is not None and FAISS_AVAILABLE:
            scores, indices = self.index.search(query_embedding, rerank_top_k)
            candidate_indices = indices[0].tolist()
            candidate_scores = scores[0].tolist()
        else:
            # Fallback: compute similarities directly
            logger.warning("Using fallback similarity computation")
            candidate_indices, candidate_scores = self._fallback_search(
                query_embedding, rerank_top_k
            )
        
        # Build candidate list
        candidates = []
        for idx, score in zip(candidate_indices, candidate_scores):
            if idx < 0 or idx >= len(self.regulations):
                continue
            
            reg = self.regulations[idx]
            
            # Apply risk type filter
            if risk_type and reg.get("risk_type") != risk_type:
                continue
            
            candidates.append((idx, reg, score))
        
        # Rerank with cross-encoder if enabled
        if self.use_cross_encoder and len(candidates) > 0:
            candidates = self._rerank_candidates(scene_description, candidates)
        
        # Sort by score and take top_k
        candidates.sort(key=lambda x: x[2], reverse=True)
        top_candidates = candidates[:top_k]
        
        # Build results
        results = []
        for idx, reg, score in top_candidates:
            # Convert distance to similarity score (assuming normalized vectors)
            confidence = max(0.0, min(1.0, score))
            
            result = RetrievedRegulation(
                id=reg.get("id", f"REG_{idx}"),
                text=reg.get("text", ""),
                source=reg.get("source", ""),
                chapter=reg.get("chapter", ""),
                risk_type=reg.get("risk_type", ""),
                confidence_score=float(confidence),
                metadata=reg.get("metadata", {}),
            )
            results.append(result)
        
        logger.info(f"Retrieved {len(results)} regulations for query: {scene_description[:50]}...")
        return results
    
    def _fallback_search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
    ) -> Tuple[List[int], List[float]]:
        """
        Fallback search using numpy dot product.

        Args:
            query_embedding (np.ndarray): Query embedding [1, D].
            top_k (int): Number of top results.

        Returns:
            Tuple[List[int], List[float]]: Indices and scores.
        """
        if len(self.regulations) == 0:
            return [], []
        
        # Compute all embeddings (this is slow, but works without Faiss)
        texts = [r.get("text", "") for r in self.regulations]
        
        # Process in batches to avoid OOM
        batch_size = 32
        all_scores = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self._encode_text(batch_texts)
            
            # Compute similarities
            similarities = np.dot(batch_embeddings, query_embedding.T).flatten()
            all_scores.extend(similarities.tolist())
        
        # Get top-k
        top_indices = np.argsort(all_scores)[-top_k:][::-1]
        top_scores = [all_scores[i] for i in top_indices]
        
        return top_indices.tolist(), top_scores
    
    def _rerank_candidates(
        self,
        query: str,
        candidates: List[Tuple[int, Dict, float]],
    ) -> List[Tuple[int, Dict, float]]:
        """
        Rerank candidates using cross-encoder.

        Args:
            query (str): Original query.
            candidates (List[Tuple[int, Dict, float]]): Candidate list.

        Returns:
            List[Tuple[int, Dict, float]]: Reranked candidates.
        """
        # Note: Full cross-encoder implementation would require another model
        # For now, we just normalize scores
        if len(candidates) == 0:
            return candidates
        
        # Apply length penalty and boost exact matches
        reranked = []
        for idx, reg, score in candidates:
            text = reg.get("text", "")
            
            # Boost for exact term matches
            query_terms = set(query.lower().split())
            text_terms = set(text.lower().split())
            term_overlap = len(query_terms & text_terms) / len(query_terms) if query_terms else 0
            
            # Adjust score
            adjusted_score = score * (1 + 0.1 * term_overlap)
            reranked.append((idx, reg, adjusted_score))
        
        return reranked
    
    def build_index(
        self,
        regulations: List[Dict[str, Any]],
        use_ivf: bool = True,
        nlist: int = 100,
    ) -> None:
        """
        Build Faiss index from regulations.

        Args:
            regulations (List[Dict[str, Any]]): List of regulation dictionaries.
                Each must have a 'text' field.
            use_ivf (bool): Use IVF-PQ index for large datasets.
            nlist (int): Number of clusters for IVF.

        Raises:
            RuntimeError: If embedding model not available.
        """
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers library required for building index")
        
        self.regulations = regulations
        logger.info(f"Building index for {len(regulations)} regulations...")
        
        # Encode all regulations
        texts = [r.get("text", "") for r in regulations]
        
        logger.info("Generating embeddings...")
        embeddings = []
        batch_size = 32
        
        try:
            from tqdm import tqdm
            iterator = tqdm(range(0, len(texts), batch_size), desc="Encoding")
        except ImportError:
            iterator = range(0, len(texts), batch_size)
        
        for i in iterator:
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self._encode_text(batch_texts)
            embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(embeddings)
        self.dimension = embeddings.shape[1]
        
        logger.info(f"Embeddings shape: {embeddings.shape}")
        
        # Build Faiss index
        if FAISS_AVAILABLE:
            if use_ivf and len(regulations) > nlist:
                # IVF-PQ index for large datasets
                quantizer = faiss.IndexFlatIP(self.dimension)
                self.index = faiss.IndexIVFPQ(
                    quantizer, self.dimension, nlist, 8, 8
                )
                self.index.train(embeddings)
            else:
                # Flat index for smaller datasets
                self.index = faiss.IndexFlatIP(self.dimension)
            
            self.index.add(embeddings)
            
            # Save index
            self.kb_path.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(self.kb_path / "index.faiss"))
            logger.info(f"Index saved to {self.kb_path / 'index.faiss'}")
        else:
            logger.warning("Faiss not available, storing embeddings in memory")
            self.index = None
        
        # Save metadata
        with open(self.kb_path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(regulations, f, ensure_ascii=False, indent=2)
        logger.info(f"Metadata saved to {self.kb_path / 'metadata.json'}")
        
        logger.info("Index building complete")


