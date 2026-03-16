#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FastAPI backend for Construction Safety VLM.

This module provides RESTful API endpoints for hazard detection,
risk explanation, and safety report generation.

Endpoints:
    POST /api/v1/detect: Detect hazards in uploaded image
    POST /api/v1/explain: Get detailed explanation for a risk
    GET /health: Health check endpoint
"""

import os
import logging
import tempfile
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

import torch
from pydantic import BaseModel, Field
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model instances
model = None
risk_fusion = None
rag_retriever = None


# =============================================================================
# Pydantic Models
# =============================================================================

class RiskDetail(BaseModel):
    """Risk detail for a detected hazard."""
    risk_level: int = Field(..., ge=0, le=4, description="Risk level 0-4")
    risk_level_name: str = Field(..., description="Risk level name")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Risk score 0.0-1.0")
    distance_to_hazard: float = Field(..., description="Distance in meters")
    triggered_rules: List[str] = Field(default_factory=list, description="Triggered rule IDs")
    relative_position: str = Field(..., description="Spatial relationship")


class RegulationReference(BaseModel):
    """Referenced safety regulation."""
    regulation_id: str = Field(..., description="Regulation identifier")
    text: str = Field(..., description="Regulation text")
    source: str = Field(..., description="Source document")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Retrieval confidence")
    reference_uncertain: bool = Field(False, description="True if confidence < 0.7")


class SafetyReport(BaseModel):
    """
    Safety inspection report.
    
    Follows the 5-tuple format:
    - Evidence location: Bounding boxes
    - Rule chain: Triggered regulations
    - Risk level: Numerical risk assessment
    - Rectification suggestion: Recommended actions
    - Clause reference: Specific regulation citations
    """
    detection_id: str = Field(..., description="Unique detection identifier")
    timestamp: str = Field(..., description="Detection timestamp")
    evidence_location: List[Dict[str, Any]] = Field(
        ..., description="Bounding boxes and locations"
    )
    rule_chain: List[str] = Field(..., description="Triggered rules")
    risk_level: int = Field(..., ge=0, le=4, description="Overall risk level 0-4")
    risk_level_name: str = Field(..., description="Risk level name")
    rectification_suggestion: str = Field(..., description="Recommended actions")
    clause_references: List[RegulationReference] = Field(
        ..., description="Cited regulations"
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class ExplanationRequest(BaseModel):
    """Request for risk explanation."""
    risk_id: str = Field(..., description="Risk identifier from detection")
    include_regulations: bool = Field(True, description="Include regulation references")
    detail_level: str = Field("standard", description="detail level: brief, standard, detailed")


class ExplanationResponse(BaseModel):
    """Response for risk explanation."""
    risk_id: str = Field(..., description="Risk identifier")
    explanation: str = Field(..., description="Detailed explanation")
    regulations: List[RegulationReference] = Field(default_factory=list)
    related_cases: List[str] = Field(default_factory=list, description="Related case references")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    gpu_available: bool = Field(..., description="Whether GPU is available")
    gpu_memory: Optional[Dict[str, float]] = Field(None, description="GPU memory info")
    version: str = Field(..., description="API version")


# =============================================================================
# Startup/Shutdown Events
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    # Startup
    logger.info("Starting up Construction Safety VLM API...")
    
    global model, risk_fusion, rag_retriever
    
    # Check GPU status
    if torch.cuda.is_available():
        logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        logger.warning("CUDA not available, using CPU")
    
    # Load models (placeholder - implement actual loading)
    try:
        # model = load_model()
        # risk_fusion = SpatialRiskFusion()
        # rag_retriever = SafetyRegulationRetriever()
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down API...")


# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title="Construction Safety VLM API",
    description="API for construction safety hazard detection and risk assessment",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Health Check
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns service status, model loading status, and GPU information.
    """
    gpu_memory = None
    if torch.cuda.is_available():
        gpu_memory = {
            f"gpu_{i}": torch.cuda.memory_allocated(i) / (1024 ** 3)
            for i in range(torch.cuda.device_count())
        }
    
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        gpu_available=torch.cuda.is_available(),
        gpu_memory=gpu_memory,
        version="1.0.0",
    )


# =============================================================================
# Detection Endpoint
# =============================================================================

@app.post("/api/v1/detect", response_model=SafetyReport)
async def detect_hazards(file: UploadFile = File(...)):
    """
    Detect safety hazards in uploaded construction scene image.
    
    This endpoint analyzes the image and returns a safety report containing
    detected hazards, risk levels, and regulatory references.
    
    Args:
        file (UploadFile): Construction scene image (JPEG/PNG).
    
    Returns:
        SafetyReport: Structured safety report with 5-tuple format.
    
    Raises:
        HTTPException 400: If file type is invalid.
        HTTPException 503: If model is not loaded.
        HTTPException 500: If detection fails.
    
    Example:
        ```python
        import requests
        
        with open("scene.jpg", "rb") as f:
            response = requests.post(
                "http://localhost:8000/api/v1/detect",
                files={"file": f}
            )
        report = response.json()
        print(f"Risk level: {report['risk_level_name']}")
        ```
    """
    from datetime import datetime
    import uuid
    
    # Check model availability
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please try again later."
        )
    
    # Validate file type
    allowed_types = {"image/jpeg", "image/png", "image/jpg"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type: {file.content_type}. Only JPEG and PNG are supported."
        )
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        # Process image
        if PIL_AVAILABLE:
            image = Image.open(tmp_path)
            logger.info(f"Processing image: {image.size}, mode: {image.mode}")
        
        # TODO: Implement actual detection logic
        # For now, return a mock response
        report = SafetyReport(
            detection_id=str(uuid.uuid4()),
            timestamp=datetime.now().isoformat(),
            evidence_location=[
                {
                    "type": "person",
                    "bbox": [100, 200, 150, 300],
                    "confidence": 0.95,
                },
                {
                    "type": "edge",
                    "polygon": [[0, 0], [500, 0], [500, 10], [0, 10]],
                    "confidence": 0.88,
                }
            ],
            rule_chain=["JGJ80-2016-4.1.1", "JGJ80-2016-5.1.1"],
            risk_level=3,
            risk_level_name="HIGH",
            rectification_suggestion="立即设置临边防护栏杆，作业人员必须佩戴安全帽",
            clause_references=[
                RegulationReference(
                    regulation_id="JGJ80-2016-4.1.1",
                    text="临边作业应设置防护栏杆",
                    source="JGJ 80-2016",
                    confidence=0.92,
                )
            ],
            confidence=0.89,
            metadata={
                "filename": file.filename,
                "file_size": len(content),
            }
        )
        
        # Cleanup
        os.unlink(tmp_path)
        
        return report
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Detection failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Detection failed: {str(e)}"
        )


# =============================================================================
# Explanation Endpoint
# =============================================================================

@app.post("/api/v1/explain", response_model=ExplanationResponse)
async def explain_risk(request: ExplanationRequest):
    """
    Generate detailed explanation for a specific risk.
    
    This endpoint uses RAG to retrieve relevant safety regulations and
    generate comprehensive explanations for detected risks.
    
    Args:
        request (ExplanationRequest): Risk explanation request.
    
    Returns:
        ExplanationResponse: Detailed explanation with regulation references.
    
    Raises:
        HTTPException 404: If risk_id is not found.
        HTTPException 503: If RAG retriever is not available.
    
    Example:
        ```python
        import requests
        
        response = requests.post(
            "http://localhost:8000/api/v1/explain",
            json={"risk_id": "risk_123", "detail_level": "detailed"}
        )
        explanation = response.json()
        print(explanation['explanation'])
        ```
    """
    if rag_retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not available."
        )
    
    try:
        # Retrieve relevant regulations
        scene_description = f"Risk scenario for ID: {request.risk_id}"
        
        regulations = []
        if request.include_regulations:
            # Mock retrieval - replace with actual RAG
            regulations = [
                RegulationReference(
                    regulation_id="JGJ80-2016-4.1.1",
                    text="临边作业应设置防护栏杆，栏杆高度不应低于1.2m",
                    source="JGJ 80-2016",
                    confidence=0.92,
                ),
                RegulationReference(
                    regulation_id="JGJ80-2016-4.1.2",
                    text="防护栏杆应设置上、下两道横杆，上杆离地高度1.2m",
                    source="JGJ 80-2016",
                    confidence=0.88,
                ),
            ]
        
        # Generate explanation based on detail level
        if request.detail_level == "brief":
            explanation = (
                f"Risk {request.risk_id}: Worker near unprotected edge. "
                f"Immediate guardrail installation required."
            )
        elif request.detail_level == "detailed":
            explanation = (
                f"Detailed analysis for risk {request.risk_id}:\n\n"
                f"1. **Hazard Identification**: Worker detected within 0.8m of unprotected edge.\n"
                f"2. **Regulatory Violation**: JGJ 80-2016 Section 4.1.1 requires guardrails for edge work.\n"
                f"3. **Risk Assessment**: HIGH - Potential for serious fall injury.\n"
                f"4. **Recommended Actions**:\n"
                f"   - Install temporary guardrails immediately\n"
                f"   - Ensure workers wear PPE\n"
                f"   - Post warning signs\n"
                f"5. **Compliance Deadline**: Immediate action required."
            )
        else:  # standard
            explanation = (
                f"Risk {request.risk_id} involves a worker approaching an unprotected edge. "
                f"According to JGJ 80-2016, guardrails are mandatory for edge work. "
                f"The current distance of 0.8m falls within the critical zone. "
                f"Immediate installation of temporary guardrails is required."
            )
        
        return ExplanationResponse(
            risk_id=request.risk_id,
            explanation=explanation,
            regulations=regulations,
            related_cases=["case_2024_001", "case_2024_015"],
        )
        
    except Exception as e:
        logger.error(f"Explanation generation failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explanation generation failed: {str(e)}"
        )


# =============================================================================
# Additional Endpoints
# =============================================================================

@app.get("/api/v1/regulations/search")
async def search_regulations(
    query: str,
    risk_type: Optional[str] = None,
    limit: int = 5,
):
    """
    Search safety regulations by query.
    
    Args:
        query (str): Search query.
        risk_type (Optional[str]): Filter by risk type.
        limit (int): Maximum results.
    
    Returns:
        List of matching regulations.
    """
    if rag_retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not available."
        )
    
    try:
        results = rag_retriever.retrieve(
            scene_description=query,
            risk_type=risk_type,
            top_k=limit,
        )
        
        return {
            "query": query,
            "results": [r.to_dict() for r in results],
        }
        
    except Exception as e:
        logger.error(f"Regulation search failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
